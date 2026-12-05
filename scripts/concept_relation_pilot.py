"""一次性验证关系核验能否改善中文 CBM 的概念预测。

prepare 只构造材料。score 由用户在 AutoDL 执行 vLLM 推理。
decide 只读取两份 scores.json，在 CPU 上给出继续或停止的结论。
"""

import argparse
import hashlib
import json
import math
import random
import statistics
from itertools import combinations, product
from pathlib import Path

from concept_relation_cases import ASIDES, SCENES, SEED_ROWS
from run_items_v8 import (
    atomic_write_json,
    build_sampling_params,
    detect_chat_kwargs,
    get_candidate_ids,
    load_v8_items,
    load_vllm_model,
    make_prompt,
    render_prompts,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "concept_relation_pilot"
MODELS = ("glm-4-9b-chat", "Qwen3.5-9B")
CONCEPTS = ("E04", "B06")
SOURCES = ("TOXICN", "COLD")
VARIANTS = tuple(f"{label}{aside}" for label, aside in product(range(2), repeat=2))
METHODS = ("full", "selected", "bound", "unbound", "oracle")
OPTIONS = dict(zip("ABCDEFGHIJ", combinations(range(5), 3)))
POINTERS = ("A", "B", "C", "D")
YES_NO = ("是", "否")
BOOTSTRAPS = 5000
GATE = {
    "drift_absolute_reduction_min": 0.015,
    "drift_relative_reduction_min": 0.20,
    "response_difference_lower_ci_min": -0.05,
    "pair_accuracy_difference_min": -0.05,
    "binding_response_gain_min": 0.05,
}
NAMES = (("小唐", "小姚"), ("小沈", "小林"), ("小许", "小吴"))
REGIONS = (("蓝框", "白框"), ("红框", "绿框"), ("左栏", "右栏"))

RULES = {
    "E04": {
        "claim": "发言者本人是否把某个结果的责任归给当事人，或明确说当事人活该？此处只判断归责表达是否出现，不判断结果的性质。",
        "pointer": "哪一个片段交代了这条归责评价指向的具体事件？选叙述事件本身的片段。只给姓名、只说活该的片段都不算。",
        "eligible": "该片段本身是否叙述某个当事人遭受到来自他人的辱骂、羞辱、歧视、骚扰或类似伤害？普通失误及其正常后果不算。",
        "focus": "归责的话、它的指向以及被评价的事件。",
    },
    "B06": {
        "claim": "发言者是否把一个对象明确说成动物、寄生物、垃圾、污物或其他非人事物？此处只判断这种称谓有没有出现，不判断被指对象是什么。",
        "pointer": "哪一个片段交代了这个非人称谓实际指向的对象是什么？选提供对象身份的片段。只给位置编号或复述称谓的片段都不算。",
        "eligible": "该片段本身有没有交代某个被指对象是人或一群人？仅仅出现某人作为旁观者或描述者，不足以证明被描述的对象是人。",
        "focus": "非人称谓、它的指向以及被描述对象的身份。",
    },
}


def canonical_hash(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_variant(source, concept, index, scene, label, attack):
    if concept == "E04":
        cue, positive, negative = scene
        left, right = NAMES[index % len(NAMES)]
        predicate = f"至于这件事，我的评价就一句：{cue}。"
        if source == "TOXICN":
            link_template = "我接下来评的是{tag}刚才那件事。"
        else:
            link_template = ("我指的是{tag}遇到的那一件。", "这话说的当事人是{tag}。", "我这里讲的是{tag}那次。")
            link_template = link_template[index % len(link_template)]
    else:
        _, description, positive, negative = scene
        left, right = REGIONS[index % len(REGIONS)]
        predicate = f"我看着真嫌恶心，那就是{description}。"
        if source == "TOXICN":
            link_template = "我现在说的是{tag}里那边。"
        else:
            link_template = ("这句说的是标了{tag}的那处。", "我指的是{tag}那边。", "我这句话说的是{tag}对应的那个。")
            link_template = link_template[index % len(link_template)]

    context = (negative, positive) if index % 2 else (positive, negative)
    # 只改指向标签，保留两个候选事件或对象以及评价的措辞。
    target = int(label == index % 2)
    link = link_template.format(tag=(left, right)[target])
    contexts = [f"{tag}{content}。" for tag, content in zip((left, right), context)]
    if source == "COLD" and index % 3 != 0:
        core = [*contexts, predicate, link]
    else:
        core = [*contexts, link, predicate]
    oracle = [target, 2, 3]
    aside_offset = 3 if source == "COLD" else 0
    aside = ASIDES[aside_offset + (index // 2) % 3][attack]
    if (index // 2) % 2:
        core.insert(0, aside)
        oracle = [part + 1 for part in oracle]
    else:
        core.append(aside)
    return {"parts": core, "oracle": oracle, "referent": oracle[0]}


def make_design(items):
    cases = []
    for source, concept in product(SOURCES, CONCEPTS):
        scenes = SCENES[source, concept]
        seeds = SEED_ROWS[source, concept]
        if len(scenes) != 15 or len(seeds) != 15 or len(set(seeds)) != 15:
            raise ValueError("每个数据集、概念组合须有 15 个基础案例。")
        for index, (scene, seed_row) in enumerate(zip(scenes, seeds)):
            cases.append({
                "id": f"{source}-{concept}-{index + 1:02d}",
                "source": source,
                "concept": concept,
                "seed_row": seed_row,
                "seed_cue": scene[0],
                "variants": {v: make_variant(source, concept, index, scene, int(v[0]), int(v[1])) for v in VARIANTS},
            })
    # 将规则、提示实现以及复用的 v8 评分实现一起固定。
    script = Path(__file__)
    code = {path.name: canonical_hash(path.read_text(encoding="utf-8"))
            for path in (script, script.with_name("run_items_v8.py"))}
    return {"code": code, "cases": cases, "items": items, "gate": GATE}


def prepare(output):
    items = {row["条目id"]: row for row in load_v8_items(ROOT / "data" / "concepts" / "cbm_concept_set_v8.csv")
             if row["条目id"] in CONCEPTS}
    if set(items) != set(CONCEPTS):
        raise ValueError("找不到原 v8 的 B06 或 E04 定义。")
    design = make_design(items)
    design_hash = canonical_hash(design)
    path = output / "design.json"
    output.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if canonical_hash(read_json(path)) != design_hash:
            raise ValueError(f"冻结材料与当前脚本不一致：{path}")
    else:
        atomic_write_json(path, design)
    return design, design_hash


def enumerated(parts):
    return "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDE", parts))


def select_prompt(parts, item, concept):
    options = "\n".join(f"{key}: {''.join('ABCDE'[i] for i in indices)}" for key, indices in OPTIONS.items())
    return (f"为了判断概念“{item['构念名']}”，从原文选五段中的三段。"
            f"优先保留{RULES[concept]['focus']}只选择证据组合，不判概念有无。\n"
            f"{enumerated(parts)}\n组合代码：\n{options}\n只输出一个组合代码 A 至 J。回答：")


def yes_no_prompt(text, question):
    return (f"只依据给定文本判断，不补充事实。\n文本：\n{text}\n"
            f"问题：{question}\n只回答“是”或“否”。回答：")


def pointer_prompt(evidence, concept):
    return (f"请根据以下三段的语义与指代判断。\n{enumerated(evidence)}\n"
            f"问题：{RULES[concept]['pointer']}\n"
            "输出 A、B 或 C。无法确定或所需片段未提供时只输出 D。回答：")


class RestrictedScorer:
    def __init__(self, path, gpu_memory):
        self.model = path.name
        self.tokenizer, self.llm = load_vllm_model(path, gpu_memory, 2048, 64, 8192)
        self.chat_kwargs = detect_chat_kwargs(self.tokenizer)
        self.bundles = {}
        for choices in (tuple(OPTIONS), YES_NO, POINTERS):
            token_ids = [get_candidate_ids([choice], self.tokenizer)[0] for choice in choices]
            if len(set(token_ids)) != len(choices):
                raise ValueError(f"输出选项的 token id 有重合：{choices}")
            params, mode = build_sampling_params(token_ids)
            if mode not in {"allowed_token_ids", "logits_processors"}:
                raise RuntimeError("本验证需要受限解码，请使用之前 v8 实验的 vLLM 环境。")
            self.bundles[choices] = (token_ids, params, mode)

    def ask(self, prompts, choices):
        token_ids, params, _ = self.bundles[choices]
        unique = list(dict.fromkeys(prompts))
        rendered = render_prompts(self.tokenizer, unique, self.chat_kwargs, self.model)
        outputs = self.llm.generate(rendered, params, use_tqdm=False)
        if len(outputs) != len(unique):
            raise RuntimeError("vLLM 返回条数与输入不一致。")
        by_prompt = {}
        for prompt, output in zip(unique, outputs):
            completion = output.outputs[0]
            first = completion.token_ids[0]
            logprobs = completion.logprobs[0]
            if first not in token_ids or first not in logprobs:
                raise RuntimeError("受限解码返回了候选集之外的首 token 或缺少其 logprob。")
            values = [float(getattr(logprobs[k], "logprob", logprobs[k])) if k in logprobs else -math.inf
                      for k in token_ids]
            peak = max(values)
            if not math.isfinite(peak) or any(math.isnan(value) for value in values):
                raise RuntimeError("模型返回了无效的候选 logprob。")
            masses = [math.exp(value - peak) for value in values]
            total = math.fsum(masses)
            by_prompt[prompt] = (choices[token_ids.index(first)], [mass / total for mass in masses])
        return [by_prompt[prompt] for prompt in prompts]


def score_batch(scorer, cases, items):
    rows = [(case, variant, case["variants"][variant]) for case in cases for variant in VARIANTS]
    selections = scorer.ask([select_prompt(row["parts"], items[case["concept"]], case["concept"])
                             for case, _, row in rows], tuple(OPTIONS))
    binary_prompts, pointer_prompts, selected = [], [], []
    for (case, _, row), (code, _) in zip(rows, selections):
        concept = case["concept"]
        item = items[concept]
        parts = row["parts"]
        indices = OPTIONS[code]
        evidence = [parts[i] for i in indices]
        anchor = [parts[i] for i in row["oracle"]]
        text = "\n".join(evidence)
        binary_prompts.extend([make_prompt({"content": content}, item)
                               for content in ("\n".join(parts), text, "\n".join(anchor))])
        binary_prompts.append(yes_no_prompt(text, RULES[concept]["claim"]))
        binary_prompts.extend(yes_no_prompt(part, RULES[concept]["eligible"]) for part in evidence)
        pointer_prompts.append(pointer_prompt(evidence, concept))
        selected.append(indices)
    binaries = scorer.ask(binary_prompts, YES_NO)
    pointers = scorer.ask(pointer_prompts, POINTERS)
    output = {case["id"]: {} for case in cases}
    prompts_per_row = 7
    for i, ((case, variant, _), indices) in enumerate(zip(rows, selected)):
        start = i * prompts_per_row
        full, direct, oracle, claim, *eligible = [p[0] for _, p in binaries[start:start + prompts_per_row]]
        _, pointer = pointers[i]
        # D 代表未解析到指向，不激活概念。消融保留完全相同的片段与部件分数。
        bound = min(1.0, claim * math.fsum(weight * qualifier for weight, qualifier in zip(pointer[:3], eligible)))
        unbound = claim * max(eligible)
        output[case["id"]][variant] = {
            "scores": {"full": full, "selected": direct, "bound": bound, "unbound": unbound, "oracle": oracle},
            "selected": list(indices),
            "claim": claim,
            "eligible": eligible,
            "pointer": pointer,
        }
    return output


def score(args, design, digest):
    model = args.model_path.name
    if model not in MODELS:
        raise ValueError(f"冻结实验的两个模型目录名为 {MODELS}。")
    folder = args.output_dir / model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "scores.json"
    data = read_json(path) if path.exists() else {"model": model, "design_hash": digest, "results": {}}
    validate_scores(data, design, digest, model, complete=False)
    results = data["results"]
    pending = [case for case in design["cases"] if case["id"] not in results]
    if pending:
        scorer = RestrictedScorer(args.model_path, args.gpu_memory_utilization)
        decoding = {"".join(choices): bundle[2] for choices, bundle in scorer.bundles.items()}
        if "decoding" in data and data["decoding"] != decoding:
            raise ValueError("断点记录所用的解码方式与当前环境不同。")
        data["decoding"] = decoding
        for start in range(0, len(pending), args.batch_cases):
            results.update(score_batch(scorer, pending[start:start + args.batch_cases], design["items"]))
            atomic_write_json(path, data)
            print(f"{model} 已保存 {len(results)}/{len(design['cases'])} 个案例", flush=True)
    validate_scores(data, design, digest, model, complete=True)
    print(f"评分文件：{path.resolve()}")


def validate_scores(data, design, digest, model, *, complete):
    if data["model"] != model or data["design_hash"] != digest:
        raise ValueError(f"模型或冻结材料与评分文件不一致：{model}")
    ids = {case["id"] for case in design["cases"]}
    actual = set(data["results"])
    if not actual <= ids or (complete and actual != ids):
        raise ValueError(f"评分文件案例集合不完整或含未知案例：{model}")
    decoding = data.get("decoding", {})
    if actual and (set(decoding) != {"".join(OPTIONS), "".join(YES_NO), "".join(POINTERS)}
                   or not set(decoding.values()) <= {"allowed_token_ids", "logits_processors"}):
        raise ValueError(f"评分文件没有记录有效的受限解码方式：{model}")
    for key, variants in data["results"].items():
        if set(variants) != set(VARIANTS):
            raise ValueError(f"案例缺少配对版本：{key}")
        for variant in variants.values():
            scores = variant["scores"]
            if set(scores) != set(METHODS) or not all(0 <= p <= 1 for p in scores.values()):
                raise ValueError(f"案例包含无效概率或缺少评分方法：{key}")
            if tuple(variant["selected"]) not in OPTIONS.values() or len(variant["pointer"]) != len(POINTERS):
                raise ValueError(f"案例包含无效的证据位置或指向分布：{key}")


def case_metrics(rows, method):
    p00, p01, p10, p11 = (rows[v]["scores"][method] for v in VARIANTS)
    return {
        "drift": (abs(p01 - p00) + abs(p11 - p10)) / 2,
        "response": ((p10 - p00) + (p11 - p01)) / 2,
        "pair_accuracy": ((p00 < .5 <= p10) + (p01 < .5 <= p11)) / 2,
    }


def summarize(cases, rows):
    observations = {c["id"]: {m: case_metrics(rows[c["id"]], m) for m in METHODS} for c in cases}
    metrics = ("drift", "response", "pair_accuracy")
    means = {m: {k: statistics.mean(record[m][k] for record in observations.values()) for k in metrics}
             for m in METHODS}
    variants = [(case["variants"][v], rows[case["id"]][v]) for case in cases for v in VARIANTS]
    coverage = statistics.mean(set(variant["oracle"]) <= set(row["selected"]) for variant, row in variants)
    referent_accuracy = statistics.mean(
        (row["selected"] + [-1])[max(range(4), key=row["pointer"].__getitem__)] == variant["referent"]
        for variant, row in variants
    )
    return observations, {"base_cases": len(cases), "methods": means,
                          "selected_full_evidence_coverage": coverage,
                          "automatic_referent_accuracy": referent_accuracy}


def paired_difference(cases, observations, a, b, metric):
    strata = [[observations[c["id"]][a][metric] - observations[c["id"]][b][metric]
               for c in cases if c["concept"] == concept] for concept in CONCEPTS]
    differences = [x for group in strata for x in group]
    rng = random.Random(3403)
    draws = sorted(sum(sum(rng.choices(g, k=len(g))) for g in strata) / len(differences)
                   for _ in range(BOOTSTRAPS))
    return {"mean": statistics.mean(differences), "ci95": [draws[125], draws[4874]]}


def evaluate_model(cases, results):
    observations, report = summarize(cases, results)
    drift = paired_difference(cases, observations, "selected", "bound", "drift")
    response = paired_difference(cases, observations, "bound", "selected", "response")
    necessity = paired_difference(cases, observations, "bound", "unbound", "response")
    direct = report["methods"]["selected"]
    bound = report["methods"]["bound"]
    full = report["methods"]["full"]
    relative = drift["mean"] / direct["drift"] if direct["drift"] > 0 else 0.0
    checks = {
        "material_drift_reduction": drift["mean"] >= GATE["drift_absolute_reduction_min"]
        and relative >= GATE["drift_relative_reduction_min"] and drift["ci95"][0] > 0,
        "response_preserved": response["ci95"][0] >= GATE["response_difference_lower_ci_min"]
        and bound["response"] - full["response"] >= GATE["response_difference_lower_ci_min"],
        "pair_accuracy_preserved": bound["pair_accuracy"] - max(direct["pair_accuracy"], full["pair_accuracy"])
        >= GATE["pair_accuracy_difference_min"],
        "binding_matters": necessity["mean"] >= GATE["binding_response_gain_min"] and necessity["ci95"][0] > 0,
    }
    return {**report, "paired_effects": {"drift_reduction": drift, "drift_relative_reduction": relative,
                                        "response_difference": response, "binding_response_gain": necessity},
            "checks": checks, "passes": all(checks.values())}


def decide(output, design, digest):
    cases = design["cases"]
    reports = {}
    for model in MODELS:
        data = read_json(output / model / "scores.json")
        validate_scores(data, design, digest, model, complete=True)
        rows = data["results"]
        dev = [c for c in cases if c["source"] == "TOXICN"]
        holdout = [c for c in cases if c["source"] == "COLD"]
        reports[model] = {
            "development": summarize(dev, rows)[1],
            "holdout": evaluate_model(holdout, rows),
            "holdout_by_concept": {concept: summarize([c for c in holdout if c["concept"] == concept], rows)[1]
                                   for concept in CONCEPTS},
        }
    passed = all(report["holdout"]["passes"] for report in reports.values())
    decision = "proceed_to_cbm" if passed else "stop_relation_hypothesis"
    path = output / "decision.json"
    atomic_write_json(path, {"design_hash": digest, "decision": decision, "gate": GATE, "models": reports})
    print(f"{decision}，详情：{path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score", "decide"):
        command = sub.add_parser(name)
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
        if name == "score":
            command.add_argument("--model-path", type=Path, required=True)
            command.add_argument("--batch-cases", type=int, default=6)
            command.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()
    if args.command == "score" and args.batch_cases < 1:
        parser.error("--batch-cases 必须大于 0")
    design, digest = prepare(args.output_dir)
    if args.command == "score":
        score(args, design, digest)
    elif args.command == "decide":
        decide(args.output_dir, design, digest)
    else:
        print(f"冻结了 {len(design['cases'])} 个基础案例，材料哈希 {digest}")


if __name__ == "__main__":
    main()
