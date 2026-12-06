"""冻结一轮概念定义先导实验。llm/plm 由用户执行；decide 只读分数。"""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from concept_definition_cases import DATA
from run_items_v8 import (
    atomic_write_json, build_sampling_params, detect_chat_kwargs, get_candidate_ids,
    get_probability_result, load_vllm_model, render_prompts,
)


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "concept_definition_pilot" / "roberta_wwm_ext"
SEEDS = (131, 223, 349)
ARMS = ("pointwise", "definition")
BASELINES = ("shared_head", "full_finetune")
PLM_NAMES = ("chinese-roberta-wwm-ext", "chinese-macbert-base")
EPOCHS, BATCH_CASES, ADAPTED_LAYERS = 8, 6, 4
MAX_LENGTH, MAX_SCALE_CHANGE, LR = 256, .5, .025
WARMUP_EPOCHS, WARMUP_LR, FINETUNE_LR = 20, .01, 2e-5
GATE = {"boundary_gain": .10, "max_control_loss": .05}


def digest(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def freeze(path, value):
    if path.exists():
        if digest(read_json(path)) != digest(value):
            raise ValueError(f"已冻结文件与当前内容不同：{path}")
    else:
        atomic_write_json(path, value)


def prepare(folder):
    families, train, test, seen_text = set(), [], [], set()
    for family in DATA:
        name, split, domain = (family[field] for field in ("id", "split", "domain"))
        if name in families or split not in {"train", "test"} or domain not in {"general", "toxicity"}:
            raise ValueError(f"家族 ID、划分或领域无效：{name}")
        families.add(name)
        if len(family["broad"]) != 2 or len(family["narrow"]) != 2:
            raise ValueError(f"每个定义应有原版和同义改写：{name}")
        hypotheses = [*family["broad"], *family["narrow"]]
        if len(set(hypotheses)) != 4 or any(not text.strip() for text in hypotheses):
            raise ValueError(f"定义应为四条非空、不同的陈述：{name}")
        examples = family["examples"]
        if sorted((b, n) for _, b, n in examples) != [(0, 0), (0, 0), (1, 0), (1, 0), (1, 1), (1, 1)]:
            raise ValueError(f"每个家族需要三类条件各两条：{name}")
        rows = train if split == "train" else test
        for i, (text, broad, narrow) in enumerate(examples):
            if not text.strip() or text in seen_text:
                raise ValueError(f"原文为空或重复：{name}/{i}")
            seen_text.add(text)
            rows.append({"id": f"{name}-{i+1:02d}", "family": name, "domain": domain,
                         "text": text, "definitions": hypotheses, "targets": [broad, broad, narrow, narrow]})
    if not train or not test or {r["domain"] for r in test} != {"general", "toxicity"}:
        raise ValueError("需要同时具有通用和有害言论家族的独立留出集。")
    folder.mkdir(parents=True, exist_ok=True)
    configuration = {"seeds": SEEDS, "epochs": EPOCHS, "batch_cases": BATCH_CASES,
                     "adapted_layers": ADAPTED_LAYERS, "max_length": MAX_LENGTH,
                     "max_scale_change": MAX_SCALE_CHANGE, "lr": LR, "gate": GATE,
                     "warmup_epochs": WARMUP_EPOCHS, "warmup_lr": WARMUP_LR, "finetune_lr": FINETUNE_LR,
                     "allowed_plms": PLM_NAMES}
    protocol = {"train": train, "test": test, "configuration": configuration,
                "implementation_sha256": digest(Path(__file__).read_text(encoding="utf-8"))}
    freeze(folder / "design.json", protocol)
    return protocol


def llm_prompt(text, definition):
    return ("判断原文是否支持下面的陈述。陈述的所有必要条件都须成立。原文不支持或明确否定时回答否。"
            f"\n原文：{text}\n陈述：{definition}\n只回答‘是’或‘否’。回答：")


def run_llm(args, protocol):
    path = args.output_dir / "llm_scores.json"
    meta = {"design_sha256": digest(protocol), "model": args.model_path.name}
    output = read_json(path) if path.exists() else {"meta": meta, "scores": {}}
    if output["meta"] != meta:
        raise ValueError("LLM 断点的模型或冻结材料不一致。")
    pending = [row for row in protocol["test"] if row["id"] not in output["scores"]]
    if pending:
        tokenizer, model = load_vllm_model(args.model_path, .85, 2048, 48, 8192)
        kwargs = detect_chat_kwargs(tokenizer)
        yes = get_candidate_ids(["是"], tokenizer)
        no = get_candidate_ids(["否"], tokenizer)
        if set(yes) & set(no):
            raise ValueError("是／否候选 token ID 重合。")
        params, mode = build_sampling_params(yes + no)
        if mode not in {"allowed_token_ids", "logits_processors"}:
            raise ValueError("本实验需要原 v8 使用的受限解码。")
        if output.get("decoding", mode) != mode:
            raise ValueError("LLM 断点的解码配置不一致。")
        output["decoding"] = mode
        for start in range(0, len(pending), 8):
            rows = pending[start:start+8]
            prompts = [llm_prompt(row["text"], d) for row in rows for d in row["definitions"]]
            rendered = render_prompts(tokenizer, prompts, kwargs, args.model_path.name)
            replies = model.generate(rendered, params, use_tqdm=False)
            if len(replies) != len(prompts):
                raise RuntimeError("本批 LLM 返回数量与请求不一致。")
            values = [get_probability_result(reply, tokenizer, yes, no) for reply in replies]
            if any(v["first_token"] not in {"是", "否"} or v["p_yes"] is None for v in values):
                raise ValueError("本批有无效的受限打分。")
            for i, row in enumerate(rows):
                output["scores"][row["id"]] = [v["p_yes"] for v in values[4*i:4*i+4]]
            atomic_write_json(path, output)
    validate_scores(output["scores"], protocol["test"])
    print(f"LLM 留出结果：{path}")


def encode(tokenizer, rows):
    cache = []
    for row in rows:
        encoded = tokenizer([row["text"]] * 4, row["definitions"], truncation=False)
        if any(len(ids) > MAX_LENGTH for ids in encoded["input_ids"]):
            raise ValueError(f"样本超过输入长度，不能截断诊断线索：{row['id']}")
        cache.append([{key: encoded[key][i] for key in tokenizer.model_input_names if key in encoded}
                      for i in range(4)])
    return cache


def cls_features(model, tokenizer, cache, indices, device):
    batch = tokenizer.pad([item for i in indices for item in cache[i]], return_tensors="pt")
    batch = {key: tensor.to(device) for key, tensor in batch.items()}
    return model(**batch).last_hidden_state[:, 0, :]


def logits_for(model, head, tokenizer, cache, indices, device):
    return head(cls_features(model, tokenizer, cache, indices, device)).reshape(-1, 4)


def install_scaling(model, torch, device):
    if model.config.model_type != "bert" or len(model.encoder.layer) < ADAPTED_LAYERS:
        raise ValueError("需要使用指定的 BERT 架构中文预训练底座。")
    layers = model.encoder.layer[-ADAPTED_LAYERS:]
    heads = model.config.num_attention_heads
    knobs = torch.nn.Parameter(torch.zeros((len(layers), heads), device=device))
    handles = []

    def head_hook(index):
        def apply(_module, args):
            joined = args[0]
            token = joined[:, 0:1, :].reshape(joined.shape[0], 1, heads, -1)
            scale = (1 + MAX_SCALE_CHANGE * knobs[index].tanh()).to(joined.dtype)
            first = (token * scale[None, None, :, None]).reshape(joined.shape[0], 1, joined.shape[-1])
            return (torch.cat((first, joined[:, 1:, :]), dim=1), *args[1:])
        return apply

    for index, layer in enumerate(layers):
        handles.append(layer.attention.output.dense.register_forward_pre_hook(head_hook(index)))
    return knobs, handles


def definition_loss(logits, target, torch):
    scores = logits.sigmoid()
    broad, narrow = scores[:, :2], scores[:, 2:]
    equivalent = ((broad[:, 0] - broad[:, 1]).square() + (narrow[:, 0] - narrow[:, 1]).square()).mean()
    inclusion = (narrow[:, None, :] - broad[:, :, None]).relu().mean()
    # 只在已知必要条件缺失的文本上要求宽窄拉开，不人为压低正例的置信度。
    boundary = (target[:, 0] - target[:, 2]).bool()
    separation = (.3 - (broad.mean(dim=1) - narrow.mean(dim=1)))[boundary].relu().sum() / boundary.sum().clamp_min(1)
    return equivalent + inclusion + separation


def batches(size, epochs, seed):
    rng = random.Random(seed)
    order = list(range(size))
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, size, BATCH_CASES):
            yield order[start:start+BATCH_CASES]


def warmup_head(features, targets, seed, torch, device):
    torch.manual_seed(seed)
    head = torch.nn.Linear(features.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=WARMUP_LR, weight_decay=0)
    for ix in batches(len(targets), WARMUP_EPOCHS, seed):
        optimizer.zero_grad(set_to_none=True)
        logit = head(features[ix]).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, targets[ix])
        loss.backward()
        optimizer.step()
    return head.requires_grad_(False).eval()


def train_arm(model, head, tokenizer, train_cache, targets, arm, seed, torch, device):
    knobs, handles = install_scaling(model, torch, device)
    try:
        optimizer = torch.optim.AdamW([knobs], lr=LR, weight_decay=0)
        for ix in batches(len(targets), EPOCHS, seed):
            target = targets[ix]
            optimizer.zero_grad(set_to_none=True)
            logit = logits_for(model, head, tokenizer, train_cache, ix, device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
            if arm == "definition":
                loss = loss + definition_loss(logit, target, torch)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{arm}/{seed} 出现无效损失。")
            loss.backward()
            optimizer.step()
        return knobs, handles
    except BaseException:
        for handle in handles:
            handle.remove()
        raise


def full_finetune(model, head, tokenizer, train_cache, targets, seed, torch, device):
    model = deepcopy(model).requires_grad_(True)
    head = deepcopy(head).requires_grad_(True)
    torch.manual_seed(seed)
    model.train()
    parameters = [*model.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=FINETUNE_LR)
    for ix in batches(len(targets), EPOCHS, seed):
        optimizer.zero_grad(set_to_none=True)
        logit = logits_for(model, head, tokenizer, train_cache, ix, device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, targets[ix])
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"full_finetune/{seed} 出现无效损失。")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    return model.eval(), head.eval()


def score_plm(model, head, tokenizer, cache, rows, torch, device):
    scores = {}
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH_CASES):
            ix = range(start, min(start + BATCH_CASES, len(rows)))
            values = logits_for(model, head, tokenizer, cache, ix, device).sigmoid().cpu().tolist()
            scores.update({rows[i]["id"]: p for i, p in zip(ix, values)})
    validate_scores(scores, rows)
    return scores


def run_plm(args, protocol):
    if args.model_path.name not in PLM_NAMES:
        raise ValueError(f"本轮只允许以下 PLM 目录名：{', '.join(PLM_NAMES)}")
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = args.output_dir / "plm_scores.json"
    meta = {"design_sha256": digest(protocol), "model": args.model_path.name}
    output = read_json(path) if path.exists() else {"meta": meta, "runs": {}}
    if output["meta"] != meta:
        raise ValueError("PLM 断点的模型或冻结材料不一致。")
    arms = BASELINES + ARMS
    keys = [f"{arm}:{seed}" for seed in SEEDS for arm in arms]
    pending = set(keys) - output["runs"].keys()
    if pending:
        device = torch.device(args.device)
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
        model = AutoModel.from_pretrained(str(args.model_path), add_pooling_layer=False, local_files_only=True).to(device)
        model.requires_grad_(False)
        model.eval()
        train_cache, test_cache = [encode(tokenizer, protocol[split]) for split in ("train", "test")]
        targets = torch.tensor([row["targets"] for row in protocol["train"]], dtype=torch.float32, device=device)
        with torch.no_grad():
            features = torch.cat([cls_features(model, tokenizer, train_cache,
                                  range(i, min(i + BATCH_CASES, len(train_cache))), device)
                                  for i in range(0, len(train_cache), BATCH_CASES)]).reshape(len(train_cache), 4, -1)
        for seed in SEEDS:
            if not any(f"{arm}:{seed}" in pending for arm in arms):
                continue
            head = warmup_head(features, targets, seed, torch, device)
            for arm in arms:
                key = f"{arm}:{seed}"
                if key not in pending:
                    continue
                handles = []
                scoring_model, scoring_head = model, head
                if arm == "full_finetune":
                    scoring_model, scoring_head = full_finetune(model, head, tokenizer, train_cache, targets, seed, torch, device)
                elif arm in ARMS:
                    knobs, handles = train_arm(model, head, tokenizer, train_cache, targets, arm, seed, torch, device)
                    output["trainable_parameters"] = knobs.numel()
                try:
                    output["runs"][key] = score_plm(scoring_model, scoring_head, tokenizer, test_cache, protocol["test"], torch, device)
                    atomic_write_json(path, output)
                    print(f"已保存 {key}", flush=True)
                finally:
                    for handle in handles:
                        handle.remove()
                    del scoring_model, scoring_head
    for key in keys:
        validate_scores(output["runs"][key], protocol["test"])
    print(f"PLM 留出结果：{path}")


def validate_scores(scores, rows):
    if (set(scores) != {row["id"] for row in rows}
            or any(len(v) != 4 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in v) for v in scores.values())):
        raise ValueError("预测的留出案例或概念分数不完整。")


def measure(row, scores):
    hard = [int(p >= .5) for p in scores]
    return {"joint_correct": int(hard == row["targets"]),
            "equivalence_disagreement": ((hard[0] != hard[1]) + (hard[2] != hard[3])) / 2,
            "broad_minus_narrow": (sum(scores[:2]) - sum(scores[2:])) / 2}


def arm_records(rows, runs):
    by_row = {}
    for row in rows:
        per_run = [measure(row, run[row["id"]]) for run in runs]
        by_row[row["id"]] = {k: statistics.mean(r[k] for r in per_run) for k in per_run[0]}
    return by_row


def metrics(rows, records):
    return {metric: statistics.mean(records[r["id"]][metric] for r in rows)
            for metric in records[rows[0]["id"]]}


def paired_ci(rows, diffs):
    families = sorted({r["family"] for r in rows})
    grouped = [statistics.mean(diffs[r["id"]] for r in rows if r["family"] == f) for f in families]
    rng = random.Random(1734)
    values = sorted(statistics.mean(rng.choices(grouped, k=len(grouped))) for _ in range(5000))
    return [values[125], values[4874]]


def project_definitions(scores):
    projected = {}
    for sid, values in scores.items():
        broad = statistics.mean(values[:2])
        narrow = statistics.mean(values[2:])
        if narrow > broad:
            broad = narrow = (broad + narrow) / 2
        projected[sid] = [broad, broad, narrow, narrow]
    return projected


def evaluate(protocol, llm, plm):
    rows = protocol["test"]
    point, combined = ARMS
    methods = {"llm": [llm], **{arm: [plm[f"{arm}:{seed}"] for seed in SEEDS] for arm in BASELINES + ARMS}}
    for scores in (score for runs in methods.values() for score in runs):
        validate_scores(scores, rows)
    projection = "pointwise_with_projection"
    methods[projection] = [project_definitions(run) for run in methods[point]]
    records = {arm: arm_records(rows, values) for arm, values in methods.items()}
    by_truth = {name: [r for r in rows if (r["targets"][0], r["targets"][2]) == truth]
                for name, truth in (("positive", (1, 1)), ("boundary", (1, 0)), ("negative", (0, 0)))}
    boundary = by_truth["boundary"]
    truth_summary = {group: {arm: metrics(sub, rec) for arm, rec in records.items()} for group, sub in by_truth.items()}
    effect = {}
    baselines = BASELINES + (point, projection)
    for baseline in baselines:
        diffs = {r["id"]: records[combined][r["id"]]["joint_correct"] - records[baseline][r["id"]]["joint_correct"]
                 for r in boundary}
        effect[baseline] = {"mean": statistics.mean(diffs.values()), "family_bootstrap_95": paired_ci(boundary, diffs)}
    controls = all(truth_summary[group][combined]["joint_correct"] >= max(truth_summary[group][arm]["joint_correct"]
                   for arm in baselines) - GATE["max_control_loss"] for group in ("positive", "negative"))
    subsets = {domain: {arm: metrics([r for r in boundary if r["domain"] == domain], rec)
                      for arm, rec in records.items()} for domain in ("general", "toxicity")}
    passes = {"boundary_gain": all(v["mean"] >= GATE["boundary_gain"] and v["family_bootstrap_95"][0] > 0
                                   for v in effect.values()),
              "both_domains_improve": all(by_arm[combined]["joint_correct"] > by_arm[point]["joint_correct"]
                                          for by_arm in subsets.values()),
              "controls_preserved": controls}
    return {"decision": "continue_to_natural_text" if all(passes.values()) else "stop_before_scale",
            "checks": passes, "test_families": len({r["family"] for r in rows}), "test_originals": len(rows),
            "metrics_by_truth": truth_summary, "boundary_by_domain": subsets, "boundary_gain": effect}


def decide(output, protocol):
    llm = read_json(output / "llm_scores.json")
    plm = read_json(output / "plm_scores.json")
    if any(result["meta"]["design_sha256"] != digest(protocol) for result in (llm, plm)):
        raise ValueError("两份模型输出必须来自当前冻结材料。")
    report = evaluate(protocol, llm["scores"], plm["runs"])
    freeze(output / "decision.json", {**report, "llm": llm["meta"], "plm": plm["meta"],
                                      "trainable_parameters": plm["trainable_parameters"], "gate": GATE})
    print(f"{report['decision']}：{output / 'decision.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "llm", "plm", "decide"):
        command = sub.add_parser(name)
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
        if name in ("llm", "plm"):
            command.add_argument("--model-path", type=Path, required=True)
        if name == "plm":
            command.add_argument("--device", default="cuda")
    args = parser.parse_args()
    protocol = prepare(args.output_dir)
    if args.command == "llm":
        run_llm(args, protocol)
    elif args.command == "plm":
        run_plm(args, protocol)
    elif args.command == "decide":
        decide(args.output_dir, protocol)
    else:
        print(f"冻结 {len(protocol['train'])} 条训练文本、{len(protocol['test'])} 条留出文本。")


if __name__ == "__main__":
    main()
