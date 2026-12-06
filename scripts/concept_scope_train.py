"""执行冻结的小样本 PLM 对照，或在 CPU 上判读已有结果。"""

import argparse
import math
import random
import statistics
from pathlib import Path

from concept_scope_pilot import (
    DEFAULT_OUT, GOLD_VIEWS, QA_SIZE, SOURCES, STANCES, TRAIN_LIMIT, TRAIN_VIEWS,
    digest, freeze, read_json, require_draft, require_gold, require_qa,
)
from run_items_v8 import atomic_write_json


ARMS = ("independent", "paired")
EPOCHS, BATCH_CASES, MAX_LENGTH = 5, 6, 512
LR, PAIR_WEIGHT = 2e-5, .5


def teacher_training_data(output, manifest):
    first, qa = require_qa(output, manifest)
    rest = read_json(output / "draft_train.json")
    require_draft(rest, manifest, "train", TRAIN_LIMIT)
    if len(rest["rows"]) != TRAIN_LIMIT - QA_SIZE or first["teacher"] != rest["teacher"]:
        raise ValueError("教师补充材料不完整或模型不同。")
    accepted = set(qa["accepted_ids"])
    rows = [first["rows"][row["id"]] for row in manifest["teacher"][:QA_SIZE] if row["id"] in accepted]
    rows.extend(rest["rows"][row["id"]] for row in manifest["teacher"][QA_SIZE:]
                if "views" in rest["rows"][row["id"]])
    return rows, digest({"first": first, "rest": rest, "qa": qa})


def anchored_text(text, a, b):
    spans = sorted(((text.index(a), a, "甲"), (text.index(b), b, "乙")))
    result, previous = [], 0
    for start, quote, name in spans:
        result.extend((text[previous:start], f"〔{name}〕", quote, f"〔/{name}〕"))
        previous = start + len(quote)
    return "".join(result) + text[previous:]


def tokenize_cases(tokenizer, cases, views):
    rows = []
    for case in cases:
        variants = case["views"]
        texts = [anchored_text(variants[v]["text"], case["a"], case["b"]) for v in views]
        encodings = tokenizer(texts, add_special_tokens=True, truncation=False)
        if any(len(ids) > MAX_LENGTH for ids in encodings["input_ids"]):
            raise ValueError(f"{case['id']} 超过 PLM 的 {MAX_LENGTH} token 上限。此轮按整段输入校验。")
        inputs = [{key: encodings[key][i] for key in tokenizer.model_input_names if key in encodings}
                  for i in range(len(views))]
        targets = [[STANCES.index(state) for state in variants[v]["stance"]] for v in views]
        rows.append((case["id"], inputs, targets))
    return rows


def make_batch(tokenizer, rows, torch, device, with_targets):
    inputs = [sample for _, encodings, _ in rows for sample in encodings]
    batch = {key: value.to(device) for key, value in tokenizer.pad(inputs, return_tensors="pt").items()}
    if not with_targets:
        return batch, None
    targets = torch.tensor([targets for _, _, targets in rows], dtype=torch.long, device=device)
    return batch, targets


def pair_loss(logits, torch):
    base, swap, paraphrase = logits.log_softmax(dim=-1).unbind(dim=1)

    def js(left, right):
        middle = torch.logaddexp(left, right) - math.log(2)
        return .5 * ((left.exp() * (left - middle)).sum(dim=-1)
                     + (right.exp() * (right - middle)).sum(dim=-1)).mean()

    return js(base.flip(dims=(1,)), swap) + js(base, paraphrase)


def fit_arm(path, tokenizer, training, holdout, arm, seed, torch, device):
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), num_labels=2 * len(STANCES), local_files_only=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    schedule = list(range(len(training)))
    rng = random.Random(seed)
    for _ in range(EPOCHS):
        rng.shuffle(schedule)
        model.train()
        for i in range(0, len(schedule), BATCH_CASES):
            rows = [training[j] for j in schedule[i:i + BATCH_CASES]]
            args, targets = make_batch(tokenizer, rows, torch, device, with_targets=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**args).logits.reshape(len(rows), len(TRAIN_VIEWS), 2, len(STANCES))
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(STANCES)), targets.flatten())
            if arm == "paired":
                loss = loss + PAIR_WEIGHT * pair_loss(logits, torch)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{arm}/{seed} 出现无效损失。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    results = {}
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(holdout), BATCH_CASES):
            rows = holdout[i:i + BATCH_CASES]
            args, _ = make_batch(tokenizer, rows, torch, device, with_targets=False)
            logits = model(**args).logits.reshape(len(rows), len(GOLD_VIEWS), 2, len(STANCES))
            categories = logits.argmax(dim=-1).cpu().tolist()
            for (sid, _, _), states in zip(rows, categories):
                results[sid] = {v: [STANCES[k] for k in codes] for v, codes in zip(GOLD_VIEWS, states)}
    del model, optimizer
    return results


def get_setup(output):
    manifest = read_json(output / "manifest.json")
    gold = require_gold(output, manifest)
    rows, audit_stamp = teacher_training_data(output, manifest)
    key = {"manifest_sha256": digest(manifest), "gold_sha256": digest(gold), "teacher_sha256": audit_stamp}
    return manifest, gold, rows, key


def train(args):
    import torch
    from transformers import AutoTokenizer

    manifest, gold, rows, key = get_setup(args.output_dir)
    config = {**key, "model": args.model_path.name, "epochs": EPOCHS, "batch_cases": BATCH_CASES,
              "lr": LR, "pair_weight": PAIR_WEIGHT, "max_length": MAX_LENGTH}
    path = args.output_dir / "plm_predictions.json"
    predictions = read_json(path) if path.exists() else {"config": config, "runs": {}}
    if predictions["config"] != config:
        raise ValueError("断点与已冻结的 PLM 或材料不匹配。")
    ids = [(arm, str(seed)) for seed in manifest["seeds"] for arm in ARMS]
    pending = [(arm, seed) for arm, seed in ids if f"{arm}:{seed}" not in predictions["runs"]]
    if pending:
        device = torch.device(args.device)
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
        training = tokenize_cases(tokenizer, rows, TRAIN_VIEWS)
        holdout = tokenize_cases(tokenizer, gold["cases"], GOLD_VIEWS)
        for arm, seed in pending:
            print(f"开始 {arm}/{seed}，训练 {len(training)} 组", flush=True)
            results = fit_arm(args.model_path, tokenizer, training, holdout, arm, int(seed), torch, device)
            predictions["runs"][f"{arm}:{seed}"] = results
            atomic_write_json(path, predictions)
    print(f"PLM 评分文件：{path}")


def displayed_label(states):
    return int("采用" in states)


def measure(case, states):
    gold = case["views"]
    if set(states) != set(GOLD_VIEWS) or any(len(v) != 2 or not set(v) <= set(STANCES) for v in states.values()):
        raise ValueError(f"案例预测结构不完整：{case['id']}")
    withdrawal = ("withdraw_base", "withdraw_swap")
    expected_predictions = [displayed_label(["转述", states[v][1]]) for v in ("base", "swap")]
    from_text = [displayed_label(states[v]) for v in withdrawal]
    expected_labels = [gold[v]["y"] for v in withdrawal]
    return {
        "joint": int(all(states[v] == gold[v]["stance"] for v in TRAIN_VIEWS)),
        "paraphrase_drift": int(states["base"] != states["paraphrase"]),
        "withdrawal_pair_correct": int(expected_predictions == from_text == expected_labels),
        "edited_text_label_accuracy": statistics.mean(displayed_label(states[v]) == gold[v]["y"] for v in GOLD_VIEWS[1:]),
        "original_label_accuracy": int(displayed_label(states["base"]) == gold["base"]["y"]),
    }


def mean_records(records):
    return {key: statistics.mean(row[key] for row in records) for key in records[0]}


def source_ci(groups):
    rng = random.Random(87191)
    results = sorted(statistics.mean(number for group in groups for number in rng.choices(group, k=len(group)))
                     for _ in range(5000))
    return [results[125], results[4874]]


def evaluate_predictions(manifest, cases, runs):
    ids = {case["id"] for case in cases}
    expected = {f"{arm}:{seed}" for arm in ARMS for seed in manifest["seeds"]}
    if set(runs) != expected or any(set(run) != ids for run in runs.values()):
        raise ValueError("PLM 预测需要两组、全部固定种子及留出案例。")
    per_arm = {arm: {c["id"]: mean_records([measure(c, runs[f"{arm}:{seed}"][c["id"]]) for seed in manifest["seeds"]])
                     for c in cases} for arm in ARMS}
    per_seed = {key: mean_records([measure(c, values[c["id"]]) for c in cases]) for key, values in runs.items()}
    per_source = {source: {arm: mean_records([values[c["id"]] for c in cases if c["source"] == source])
                           for arm, values in per_arm.items()} for source in SOURCES}
    overall = {arm: mean_records(list(values.values())) for arm, values in per_arm.items()}
    diffs = {c["id"]: per_arm["paired"][c["id"]]["joint"] - per_arm["independent"][c["id"]]["joint"] for c in cases}
    delta = statistics.mean(diffs.values())
    ci = source_ci([[diffs[c["id"]] for c in cases if c["source"] == source] for source in SOURCES])
    cold = per_source["COLD"]
    cold_delta = cold["paired"]["joint"] - cold["independent"]["joint"]
    drift_delta = overall["paired"]["paraphrase_drift"] - overall["independent"]["paraphrase_drift"]
    gate = manifest["thresholds"]
    checks = {"joint_gain": delta >= gate["mean_joint_gain"] and ci[0] > 0,
              "cold_direction": cold_delta > gate["cold_joint_gain"],
              "paraphrase_stability": drift_delta <= gate["paraphrase_drift_increase"] + 1e-12}
    return {"decision": "scale_generation" if all(checks.values()) else "stop_before_scale", "checks": checks,
            "gain": {"joint": delta, "ci95": ci, "cold_joint": cold_delta, "paraphrase_drift": drift_delta},
            "overall": overall, "by_source": per_source, "by_seed": per_seed}


def decide(output):
    manifest, gold, rows, key = get_setup(output)
    scores = read_json(output / "plm_predictions.json")
    if any(scores["config"].get(name) != value for name, value in key.items()):
        raise ValueError("评分来自不同的冻结材料。")
    report = evaluate_predictions(manifest, gold["cases"], scores["runs"])
    path = output / "decision.json"
    freeze(path, {**report, "config": scores["config"], "review_provenance": gold["review_provenance"],
                  "gold_count": len(gold["cases"]), "training_count": len(rows),
                  "oracle": gold["oracle"], "coverage": gold["coverage"]})
    print(f"{report['decision']}，详情：{path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "decide"):
        command = sub.add_parser(name)
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
        if name == "train":
            command.add_argument("--model-path", type=Path, required=True)
            command.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        decide(args.output_dir)


if __name__ == "__main__":
    main()
