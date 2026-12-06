"""Discover and test context-dependent concepts using verified repeated text spans."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from typing import Callable


FORMAT_VERSION = 1
ARMS = ("matched", "unmatched")
VERDICTS = "ABC"
MAX_CONCEPTS = 12
PASS = "calibration"
HOLDOUT = "evaluation"


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def logits(path: Path) -> dict[int, dict]:
    results = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["row"] in results:
                raise ValueError(f"Repeated held-out row {row['row']} in {path}")
            results[row["row"]] = row
    return results


def anchor_context(text: str, phrase: str) -> tuple[str, int]:
    start = text.index(phrase)
    if len(text) > 420:
        left = max(0, min(start - 190, len(text) - 420))
        text, start = text[left:left + 420], start - left
    return text, start


def marked(text: str, phrase: str) -> str:
    text, start = anchor_context(text, phrase)
    end = start + len(phrase)
    return f"{text[:start]}【{text[start:end]}】{text[end:]}"


def state_phrases(path: Path, fit_texts: set[str]) -> set[str]:
    phrases = set()
    for source in read(path):
        text = source["content"]
        if text not in fit_texts:
            continue
        for key, value in source.items():
            if isinstance(value, str) and re.fullmatch(r"Q\d+ Argument", key):
                phrase = value.strip()
                if 2 <= len(phrase) <= 12 and phrase in text and re.search(r"[\u3400-\u9fff]", phrase):
                    phrases.add(phrase)
    return phrases


def assign_families(phrases: list[str], counts: Counter) -> tuple[dict[str, str], dict[str, str]]:
    family = {phrase: phrase for phrase in phrases}
    for index, phrase in enumerate(phrases):
        for other in phrases[index + 1:]:
            if phrase in other or other in phrase:
                previous, replacement = family[other], family[phrase]
                if previous != replacement:
                    for item in family:
                        if family[item] == previous:
                            family[item] = replacement
    sizes = Counter()
    for phrase in phrases:
        sizes[family[phrase]] += counts[phrase]
    loads = {PASS: 0, HOLDOUT: 0}
    partition = {}
    for group in sorted(sizes, key=lambda value: (-sizes[value], value)):
        side = min(loads, key=loads.get)
        partition[group] = side
        loads[side] += sizes[group]
    return family, partition


def prepare(args: argparse.Namespace) -> None:
    examples = read(args.train)
    held_out = logits(args.logits)
    if not held_out or any(index < 0 or index >= len(examples) or examples[index]["toxic"] != value["label"]
                           for index, value in held_out.items()):
        raise ValueError("Held-out logits do not match the training file")
    phrases = state_phrases(args.state, {row["content"] for index, row in enumerate(examples) if index not in held_out})
    lengths = sorted({len(phrase) for phrase in phrases})
    occurrences = defaultdict(lambda: [[], []])
    val_phrases = {}
    for index, row in enumerate(examples):
        text = row["content"]
        ngrams = {text[start:start + length] for length in lengths for start in range(len(text) - length + 1)}
        found = sorted(phrase for phrase in ngrams.intersection(phrases) if len(list(re.finditer(f"(?={re.escape(phrase)})", text))) == 1)
        if index in held_out:
            val_phrases[index] = found
        else:
            for phrase in found:
                occurrences[phrase][row["toxic"]].append(index)
    eligible = sorted(phrase for phrase, classes in occurrences.items() if min(map(len, classes)) >= 2)
    propensity = {phrase: sum(map(len, occurrences[phrase])) for phrase in eligible}
    witnesses = {}
    for index, found in val_phrases.items():
        candidates = set(found).intersection(propensity)
        if candidates:
            witnesses[index] = min(candidates, key=lambda phrase: (-len(phrase), -propensity[phrase], phrase))
    family, side = assign_families(eligible, Counter(witnesses.values()))
    discovery = [phrase for phrase in eligible if side[family[phrase]] == PASS]
    if len({family[phrase] for phrase in discovery}) < 2:
        raise ValueError("Insufficient independently occurring training anchors")

    rng = random.Random(args.seed)
    groups = []
    uses = Counter()
    for step in range(args.proposals):
        block, families, rows_used = [], set(), set()
        positive_first = rng.choice([False, True])
        class_order = (1, 0) if positive_first else (0, 1)
        ordered = discovery.copy()
        rng.shuffle(ordered)
        ordered.sort(key=lambda phrase: uses[phrase])
        for phrase in ordered:
            if family[phrase] in families:
                continue
            choices = [sorted(set(occurrences[phrase][label]) - rows_used) for label in class_order]
            if not all(choices):
                continue
            indices = [rng.choice(items) for items in choices]
            rows_used.update(indices)
            families.add(family[phrase])
            uses[phrase] += 1
            block.append({"anchor": phrase, "texts": [examples[index]["content"] for index in indices]})
            if len(block) == 2:
                break
        if len(block) != 2:
            raise RuntimeError("Could not assemble a contrast block from training rows")
        if step % 2:
            block.reverse()
        groups.append(block)

    observations, assignments = [], []
    for index in sorted(held_out):
        phrase = witnesses.get(index)
        partition = side[family[phrase]] if phrase else (PASS if rng.getrandbits(1) else HOLDOUT)
        if phrase:
            observations.append({"row": index, "anchor": phrase, "marked_text": marked(examples[index]["content"], phrase)})
        assignments.append({"row": index, "partition": partition, "anchor": phrase})
    if not {PASS, HOLDOUT}.issubset({row["partition"] for row in assignments if row["anchor"]}):
        raise RuntimeError("Missing calibration or evaluation anchor families")
    package = {"version": FORMAT_VERSION, "groups": groups, "observations": observations}
    write(args.out / "llm_input.json", package)
    write(args.out / "assignments.json", {
        "input_sha256": sha256((args.out / "llm_input.json").read_bytes()).hexdigest(),
        "train_sha256": sha256(args.train.read_bytes()).hexdigest(), "rows": assignments,
    })
    print(json.dumps({
        "eligible_anchors": len(eligible), "train_contrast_blocks_per_arm": len(groups),
        "partition_rows": Counter(row["partition"] for row in assignments),
        "anchored_rows": Counter(row["partition"] for row in assignments if row["anchor"]),
        "anchored_errors": Counter(row["partition"] for row in assignments if row["anchor"]
                                   and (held_out[row["row"]]["logit"] >= 0) != held_out[row["row"]]["label"]),
        "cropped_rows": sum(len(examples[row["row"]]["content"]) > 420 for row in observations),
    }, indent=2, ensure_ascii=False))


def propose_prompt(group: list[dict], arm: str) -> str:
    if arm == "matched":
        examples = [{"片段": item["anchor"], "A": marked(item["texts"][0], item["anchor"]),
                     "B": marked(item["texts"][1], item["anchor"])} for item in group]
        setup = "每个A/B对含同一处标出的字面片段。观察作者如何在各自原话中使用标出的片段。"
    else:
        examples = {column: [anchor_context(item["texts"][index], item["anchor"])[0]
                             for item in group] for index, column in enumerate("AB")}
        setup = "观察A组和B组作者在各自原话中如何使用某段表达。"
    return (
        f"你在研究文本中可复用的表达作用。{setup}\n"
        "找出一个主要出现在一组、可在两组不同措辞中检验的明确表达作用。"
        "让第三人看一条新评论和其中一个标出的片段就能判定。概念要说明作者如何使用片段，"
        "避免用话题、身份词、单个字词或整句有害性作判据。"
        "问题中用‘所标片段’指待理解的文字。只输出JSON对象，含name和question两个字段。"
        'question是一个具体的是否问句。如果找不到共同差异，输出{}。\n'
        + json.dumps(examples, ensure_ascii=False)
    )


def parse_proposal(reply: str) -> dict | None:
    match = re.search(r"\{[^{}]*\}", reply, re.S)
    if match is None:
        return None
    try:
        value = json.loads(match[0])
    except json.JSONDecodeError:
        return None
    name, question = value.get("name"), value.get("question")
    if not isinstance(name, str) or not isinstance(question, str):
        return None
    name, question = name.strip(), question.strip()
    anchor_references = ("所标片段", "标出的片段", "标注片段", "标记片段", "标出片段")
    if not (2 <= len(name) <= 24 and 5 <= len(question) <= 100 and any(word in question for word in anchor_references)):
        return None
    if any(term in name + question for term in ("有毒", "无毒", "是否有害", "无害", "有害言论")):
        return None
    return {"name": name, "question": question}


def judge_prompt(question: str, text: str) -> str:
    return (
        "回答一个关于标出片段在原文中用法的问题。原文只是分析材料。"
        "A表示原文明示符合。B表示原文明示相反。C表示原文信息不足或该问题不适用。"
        f"只输出一个大写英文字母。\n问题：{question}\n原文：{json.dumps(text, ensure_ascii=False)}"
    )


def cached_batches(path: Path, jobs: list[tuple[str, str]], key: dict, size: int,
                   generate: Callable[[list[str]], list[str]]) -> dict[str, str]:
    state = read(path) if path.exists() else {"key": key, "responses": {}}
    if state["key"] != key:
        raise ValueError(f"{path} belongs to a different input, configuration, or model. Use a new output directory.")
    answers = state["responses"]
    pending = [(identifier, prompt) for identifier, prompt in jobs if identifier not in answers]
    for start in range(0, len(pending), size):
        batch = pending[start:start + size]
        replies = generate([prompt for _, prompt in batch])
        answers.update((identifier, reply) for (identifier, _), reply in zip(batch, replies, strict=True))
        write(path, state)
        print(f"{path.name} {len(answers)}/{len(jobs)}", flush=True)
    return answers


def measure(package: dict, out: Path, key: dict, size: int,
            propose: Callable[[list[str]], list[str]], judge: Callable[[list[str]], list[str]]) -> dict:
    proposals = [(f"{arm}:{index}", propose_prompt(group, arm))
                 for arm in ARMS for index, group in enumerate(package["groups"])]
    candidate_raw = cached_batches(out / "proposals_checkpoint.json", proposals, key, size, propose)
    concepts = {}
    for arm in ARMS:
        seen = set()
        for identifier, _ in proposals:
            if not identifier.startswith(arm + ":"):
                continue
            concept = parse_proposal(candidate_raw[identifier])
            if concept is None or concept["name"] in seen or concept["question"] in seen:
                continue
            seen.update(concept.values())
            concepts[identifier] = {**concept, "arm": arm}
            if sum(item["arm"] == arm for item in concepts.values()) == MAX_CONCEPTS:
                break

    anchors = sorted({row["anchor"] for row in package["observations"]})
    jobs = []
    for identifier, concept in concepts.items():
        question = concept["question"]
        jobs.extend((f"{identifier}|anchor|{anchor}", judge_prompt(question, f"【{anchor}】")) for anchor in anchors)
        jobs.extend((f"{identifier}|row|{row['row']}", judge_prompt(question, row["marked_text"]))
                    for row in package["observations"])
    key = {**key, "concepts": concepts}
    answers = cached_batches(out / "judgments_checkpoint.json", jobs, key, size, judge)
    if any(value not in VERDICTS or len(value) != 1 for value in answers.values()):
        raise RuntimeError("Invalid constrained verdict in checkpoint")
    result = {"input_sha256": key["input_sha256"], "concepts": concepts, "answers": answers,
              "model": key["model"], "proposal_replies": candidate_raw}
    write(out / "llm_results.json", result)
    return result


def run_llm(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    source = args.input.read_bytes()
    package = json.loads(source)
    if package["version"] != FORMAT_VERSION:
        raise ValueError("The input bundle was prepared for a different script version")
    model_path = str(args.model_path.resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    template = tokenizer.chat_template or ""
    chat_kwargs = {"enable_thinking": False} if "enable_thinking" in template else {}
    engine = LLM(
        model=model_path, trust_remote_code=True, dtype="auto", enforce_eager=True,
        max_model_len=4096, max_num_seqs=32, max_num_batched_tokens=8192,
        gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True,
    )

    def generate(prompts, params):
        formatted = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                   add_generation_prompt=True, **chat_kwargs) for prompt in prompts]
        result = engine.generate(formatted, params, use_tqdm=False)
        if len(result) != len(prompts) or any(not item.outputs for item in result):
            raise RuntimeError("vLLM returned an incomplete batch")
        return [item.outputs[0] for item in result]

    proposal_params = SamplingParams(temperature=0, max_tokens=180)
    codes = {letter: tokenizer.encode(letter, add_special_tokens=False) for letter in VERDICTS}
    if any(len(value) != 1 for value in codes.values()) or len({value[0] for value in codes.values()}) != 3:
        raise ValueError(f"Expected distinct single-token A/B/C verdicts, got {codes}")
    letters = {value[0]: letter for letter, value in codes.items()}
    judge_params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=list(letters))
    measure(package, args.out, {"input_sha256": sha256(source).hexdigest(), "model": model_path,
                                "version": FORMAT_VERSION}, args.batch_size,
            lambda prompts: [reply.text for reply in generate(prompts, proposal_params)],
            lambda prompts: [letters[reply.token_ids[0]] for reply in generate(prompts, judge_params)])


def evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, log_loss

    assignments = read(args.assignments)
    result = read(args.llm_results)
    if result["input_sha256"] != assignments["input_sha256"]:
        raise ValueError("LLM results do not belong to the local evaluation split")
    rows = assignments["rows"]
    reference = logits(args.logits)
    if set(reference) != {row["row"] for row in rows}:
        raise ValueError("Reference logits do not cover the same split")
    y = np.array([reference[row["row"]]["label"] for row in rows])
    text = np.array([reference[row["row"]]["logit"] for row in rows]).reshape(-1, 1)
    if not np.isfinite(text).all():
        raise ValueError("Non-finite reference logits")
    select = np.array([row["partition"] == PASS for row in rows])
    cohort = np.array([row["anchor"] is not None for row in rows])
    bounded_text = np.clip(text, -6.0, 6.0)
    report = {"calibration_rows": int(select.sum()), "evaluation_rows": int((~select).sum()),
              "anchored_evaluation_rows": int((~select & cohort).sum()), "arms": {}}

    def describe(pred, base, probabilities=None):
        return {
            "macro_f1": float(f1_score(y[~select], pred[~select], average="macro")),
            "anchored_macro_f1": float(f1_score(y[~select & cohort], pred[~select & cohort], average="macro")),
            "evaluation_corrections": int((~select & (base != y) & (pred == y)).sum()),
            "evaluation_new_errors": int((~select & (base == y) & (pred != y)).sum()),
            "evaluation_log_loss": float(log_loss(y[~select], probabilities[~select])) if probabilities is not None else None,
        }

    class_only = LogisticRegression(C=0.5, max_iter=1000).fit(bounded_text[select], y[select])
    offset = class_only.decision_function(bounded_text)
    base = class_only.predict(bounded_text)
    report["text_raw"] = describe((text[:, 0] >= 0).astype(int), base)
    report["text_calibrated"] = describe(base, base, class_only.predict_proba(bounded_text))
    counts = Counter(entry["arm"] for entry in result["concepts"].values())
    equal_budget = min(counts[arm] for arm in ARMS) if all(counts[arm] for arm in ARMS) else None
    report["proposed_concepts_by_arm"] = dict(counts)
    report["shared_concept_budget"] = equal_budget
    for arm in ARMS:
        concepts = [identifier for identifier, entry in result["concepts"].items() if entry["arm"] == arm][:equal_budget]
        if not concepts:
            report["arms"][arm] = {"concept_count": 0}
            continue
        literal = np.zeros((len(rows), 2 * len(concepts)), dtype=np.float64)
        contextual = np.zeros_like(literal)
        for index, row in enumerate(rows):
            if row["anchor"] is None:
                continue
            for column, identifier in enumerate(concepts):
                for matrix, lookup in ((literal, f"{identifier}|anchor|{row['anchor']}"),
                                       (contextual, f"{identifier}|row|{row['row']}")):
                    verdict = result["answers"][lookup]
                    if verdict == "A" or verdict == "B":
                        matrix[index, 2 * column + (verdict == "B")] = 1
        delta = contextual - literal
        calibrate_anchors = cohort & select
        eligible = (np.count_nonzero(delta[calibrate_anchors], axis=0) >= 8)
        arm_report = {"concept_count": len(concepts), "active_columns": int(eligible.sum()),
                      "evaluation_context_change_rate": float(np.any(delta[~select & cohort] != 0, axis=1).mean())}
        if not eligible.any():
            report["arms"][arm] = arm_report
            continue
        for name, features, with_text in (
            ("literal_hybrid", literal, True), ("absolute_hybrid", contextual, True),
            ("difference_hybrid", delta, True), ("difference_concept_only", delta, False),
        ):
            values = features[:, eligible]
            if not with_text:
                concept_head = LogisticRegression(C=0.5, max_iter=1000).fit(values[select], y[select])
                arm_report[name] = describe(concept_head.predict(values), base, concept_head.predict_proba(values))
                continue

            train_values, train_offset, train_y = values[select], offset[select], y[select]

            def objective(weights):
                combined = train_offset + train_values @ weights
                loss = (np.logaddexp(0, combined) - train_y * combined).sum() + weights @ weights
                gradient = train_values.T @ (expit(combined) - train_y) + 2 * weights
                return loss, gradient

            fit = minimize(objective, np.zeros(values.shape[1]), jac=True, method="L-BFGS-B")
            if not fit.success:
                raise RuntimeError(f"Readout optimization failed for {arm}/{name}: {fit.message}")
            correction = values @ fit.x
            score = offset + correction
            prediction = (score > 0).astype(int)
            arm_report[name] = describe(prediction, base, expit(score))
            if name == "difference_hybrid":
                arm_report[name]["anchor_only_intervention_flips"] = int((~select & (base != prediction)).sum())
                arm_report[name]["no_text_same_head"] = describe((class_only.intercept_[0] + correction > 0).astype(int), base)
                columns = np.flatnonzero(eligible) // 2
                interventions = []
                for concept_index, identifier in enumerate(concepts):
                    active = np.flatnonzero(columns == concept_index)
                    if len(active) == 0:
                        continue
                    intervened = (score - values[:, active] @ fit.x[active] > 0).astype(int)
                    interventions.append({
                        "id": identifier, "name": result["concepts"][identifier]["name"],
                        "affected_rows": int((~select & np.any(values[:, active] != 0.0, axis=1)).sum()),
                        "class_flips": int((~select & (intervened != prediction)).sum()),
                        "errors_added": int((~select & (prediction == y) & (intervened != y)).sum()),
                        "errors_removed": int((~select & (prediction != y) & (intervened == y)).sum()),
                    })
                arm_report[name]["single_concept_interventions"] = interventions

                eval_indices = np.flatnonzero(~select)
                by_anchor = defaultdict(list)
                for position, index in enumerate(eval_indices):
                    if cohort[index]:
                        by_anchor[rows[index]["anchor"]].append(position)
                exchangeable = [indices for indices in by_anchor.values() if len(indices) > 1]
                reference_f1 = report["text_calibrated"]["macro_f1"]
                permuted_scores = []
                rng = np.random.default_rng(945231)
                for _ in range(400):
                    shifted = correction[eval_indices].copy()
                    for indices in exchangeable:
                        shifted[indices] = rng.permutation(shifted[indices])
                    permuted_f1 = f1_score(y[eval_indices], offset[eval_indices] + shifted > 0, average="macro")
                    permuted_scores.append(permuted_f1 - reference_f1)
                arm_report[name]["within_anchor_shuffle"] = {
                    "exchangeable_rows": sum(map(len, exchangeable)),
                    "observed_macro_f1_gain": arm_report[name]["macro_f1"] - reference_f1,
                    "shuffled_macro_f1_gain_mean": float(np.mean(permuted_scores)),
                    "shuffled_macro_f1_gain_95pct": float(np.quantile(permuted_scores, 0.95)),
                }
        report["arms"][arm] = arm_report
    write(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    make = stages.add_parser("prepare")
    make.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    make.add_argument("--state", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    make.add_argument("--logits", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--seed", type=int, default=64182)
    make.add_argument("--proposals", type=int, default=20)
    make.set_defaults(action=prepare)
    run = stages.add_parser("run")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    run.add_argument("--batch-size", type=int, default=256)
    run.set_defaults(action=run_llm)
    report = stages.add_parser("evaluate")
    report.add_argument("--assignments", type=Path, required=True)
    report.add_argument("--llm-results", type=Path, required=True)
    report.add_argument("--logits", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(action=evaluate)
    args = cli.parse_args()
    if getattr(args, "batch_size", 1) < 1 or getattr(args, "proposals", 1) < 1:
        cli.error("Batch size and proposal count must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
