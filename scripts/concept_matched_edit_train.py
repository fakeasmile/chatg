"""Run the local RoBERTa experiment, or summarize already generated results."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import statistics

from concept_matched_edit_data import (
    ARMS, CONCEPTS, DEFINITIONS, FOCAL, OUT, PLM_NAME, PROTOCOL, ROOT, SOURCES,
    atomic_write_json, digest, expand_group, freeze, label_rows, read_json, validate_states,
)


def batches(rows, size, rng=None):
    order = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), size):
        yield [rows[i] for i in order[start:start + size]]


def compute_device(torch, requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定 CUDA，但当前 PyTorch 环境无法使用 CUDA；可显式选择 --device cpu。")
    return torch.device(requested)


def new_encoder(model_path, width, torch, device):
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True, add_pooling_layer=False)
    if encoder.config.model_type != "bert":
        raise ValueError("此实验仅支持指定的 BERT 架构 RoBERTa 底座。")
    return encoder.to(device), torch.nn.Linear(encoder.config.hidden_size, width).to(device)


def token_batch(tokenizer, texts, device, truncate=True):
    encoded = tokenizer(texts, padding=True, truncation=truncate, max_length=PROTOCOL["length"],
                        return_tensors="pt")
    if encoded["input_ids"].shape[1] > PROTOCOL["length"]:
        raise ValueError("编辑组超过 PLM 长度，不能截断编辑线索。")
    return {key: tensor.to(device) for key, tensor in encoded.items()}


def forward_logits(encoder, head, inputs):
    return head(encoder(**inputs).last_hidden_state[:, 0])


def weak_loss(logits, rows, weights, torch, device):
    states = torch.tensor([[v if v is not None else -1 for v in r["states"]] for r in rows],
                          dtype=logits.dtype, device=device)
    mask = states >= 0
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, states.clamp_min(0), pos_weight=weights, reduction="none")
    return (bce * mask).sum() / mask.sum().clamp_min(1)


def weak_weights(rows, torch, device):
    counts = [Counter(r["states"][i] for r in rows) for i in range(len(CONCEPTS))]
    return torch.tensor([max(0.4, min(5., (c[0] + 1) / (c[1] + 1))) for c in counts], device=device)


def edit_loss(logits, groups, arm, torch, device):
    cols = torch.tensor([CONCEPTS.index(g["concept"]) for g in groups], device=device)
    chosen = logits.reshape(len(groups), 4, len(CONCEPTS)).gather(
        2, cols[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    states = torch.tensor([g["states"] for g in groups], dtype=chosen.dtype, device=device)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(chosen, states)
    if arm == "augmentation":
        return loss
    before, after, ctrl_before, ctrl_after = chosen.sigmoid().unbind(dim=1)
    direction = states[:, 1] - states[:, 0]
    effective, control = after - before, ctrl_after - ctrl_before
    if arm == "edit_only":
        return loss + (PROTOCOL["margin"] - direction * effective).relu().mean()
    return loss + (PROTOCOL["margin"] - direction * (effective - control)).relu().mean() + control.abs().mean()


def fit_concepts(encoder, head, tokenizer, weak, groups, arm, seed, epochs, torch, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    encoder.train()
    head.train()
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=PROTOCOL["learning_rate"])
    weights = weak_weights(weak, torch, device)
    for epoch in range(1, epochs + 1):
        order = list(groups)
        rng.shuffle(order)
        size = PROTOCOL["batch"]
        steps = (len(weak) + size - 1) // size
        # 每个 epoch 在弱标签训练中均匀插入编辑组，每组恰好使用一次。
        for step, rows in enumerate(batches(weak, size, rng)):
            chunk = order[step * len(order) // steps:(step + 1) * len(order) // steps]
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(encoder, head, token_batch(tokenizer, [r["text"] for r in rows], device))
            loss = weak_loss(logits, rows, weights, torch, device)
            if chunk and arm != "pointwise":
                inputs = token_batch(tokenizer, [t for group in chunk for t in group["texts"]], device, truncate=False)
                loss = loss + edit_loss(forward_logits(encoder, head, inputs), chunk, arm, torch, device)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{arm}/{seed} 损失无效。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        print(f"{arm}/{seed} epoch {epoch}/{epochs}", flush=True)
    encoder.eval()
    head.eval()


def probabilities(encoder, head, tokenizer, texts, torch, device, truncate=True):
    with torch.inference_mode():
        return [p for batch in batches(texts, PROTOCOL["eval_batch"])
                for p in forward_logits(encoder, head, token_batch(tokenizer, batch, device, truncate)).sigmoid().cpu().tolist()]


def cue_spans(encoder, head, tokenizer, row, concept, torch, device):
    encoded = tokenizer(row["text"], return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    ids = encoded.pop("input_ids").to(device)
    embeds = encoder.get_input_embeddings()(ids).detach().requires_grad_(True)
    inputs = {k: v.to(device) for k, v in encoded.items()}
    logit = forward_logits(encoder, head, {**inputs, "inputs_embeds": embeds})[0, concept]
    gradient, = torch.autograd.grad(logit, embeds)
    importance = (gradient * embeds).norm(dim=-1)[0].detach().cpu().tolist()
    spans = []
    for i in sorted(range(len(offsets)), key=importance.__getitem__, reverse=True):
        if offsets[i][0] == offsets[i][1]:
            continue
        nearby = [(a, b) for a, b in offsets[max(0, i - 1):i + 2] if a < b]
        phrase = row["text"][nearby[0][0]:nearby[-1][1]].strip()
        if phrase and len(phrase) <= 36 and phrase not in spans:
            spans.append(phrase)
        if len(spans) == 4:
            break
    return spans


def save_warmup(path, encoder, head):
    from safetensors.torch import save_file

    tmp = path.with_suffix(".tmp")
    state = {f"{prefix}.{k}": v.detach().cpu().contiguous() for prefix, model in
             (("encoder", encoder), ("head", head)) for k, v in model.state_dict().items()}
    save_file(state, str(tmp))
    tmp.replace(path)


def load_warmup(path, encoder, head):
    from safetensors.torch import load_file

    state = load_file(str(path))
    for prefix, model in (("encoder.", encoder), ("head.", head)):
        model.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})


def mining_groups(weak, scores):
    used = set()
    rows = list(zip(weak, scores, strict=True))
    chosen = []
    half = PROTOCOL["mine_per_source_concept"] // 2
    for source in SOURCES:
        for col, concept in enumerate(FOCAL):
            pool = sorted(((row, p[col]) for row, p in rows if row["source"] == source),
                          key=lambda pair: abs(pair[1] - (pair[0]["states"][col]
                                                         if pair[0]["states"][col] is not None else 0.5)),
                          reverse=True)
            preferred = [r for state in (0, 1) for r in
                         [r for r, _ in pool if r["states"][col] == state and r["id"] not in used][:half]]
            reserved = {r["id"] for r in preferred}
            spare = [r for r, _ in pool if r["id"] not in reserved | used]
            selected = (preferred + spare)[:2 * half]
            used.update(r["id"] for r in selected)
            chosen.extend((concept, col, r, index % 2) for index, r in enumerate(selected))
    return chosen


def local_data(out):
    local = read_json(out / "manifest_local.json")
    if local["protocol"] != PROTOCOL:
        raise ValueError("本地冻结参数与训练参数不一致")
    return local


def basis(out, local, model_path):
    return {"manifest": digest(local), "labels": digest(read_json(out / "label_output.json")),
            "model": model_path.name}


def mine(args, tokenizer, torch, device):
    out = args.output_dir
    local = local_data(out)
    weak = label_rows(out, local)
    meta = basis(out, local, args.model_path)
    request_path = out / "edit_input.json"
    warm_path = out / "warmup.safetensors"
    meta_path = out / "warmup_meta.json"
    freeze(meta_path, meta)
    if warm_path.exists() and request_path.exists():
        if read_json(request_path)["training"] != digest(meta):
            raise ValueError("编辑输入与现有 PLM 初训不一致")
        print(f"候选已存在：{request_path}")
        return
    seed = PROTOCOL["seeds"][0]
    torch.manual_seed(seed)
    encoder, head = new_encoder(args.model_path, len(CONCEPTS), torch, device)
    if warm_path.exists():
        load_warmup(warm_path, encoder, head)
    else:
        fit_concepts(encoder, head, tokenizer, weak, [], "pointwise", seed,
                     PROTOCOL["warm_epochs"], torch, device)
        save_warmup(warm_path, encoder, head)
    encoder.eval()
    head.eval()
    scores = probabilities(encoder, head, tokenizer, [r["text"] for r in weak], torch, device)
    rows = []
    for concept, col, row, preferred_control in mining_groups(weak, scores):
        rows.append({"id": f"{row['id']}-{concept}", "original_id": row["id"], "text": row["text"],
                     "source": row["source"], "concept": concept, "preferred_control": preferred_control,
                     "cues": cue_spans(encoder, head, tokenizer, row, col, torch, device)})
    freeze(request_path, {"training": digest(meta), "concepts": DEFINITIONS, "rows": rows})
    print(f"本地 PLM 选出 {len(rows)} 条候选：{request_path}")


def diagnostics_inputs(local):
    challenge = read_json(ROOT / "scripts" / "concept_matched_edit_holdout.json")
    composition = Counter((row["concept"], row["target_before_state"], row["control_state"]) for row in challenge)
    if len({r["id"] for r in challenge}) != 36 or composition != Counter(
            {(concept, a, b): 3 for concept in FOCAL for a in (0, 1) for b in (0, 1)}):
        raise ValueError("独立编辑留出集的固定构成不正确。")
    challenge_rows = []
    for row in challenge:
        texts, states = expand_group(row)
        challenge_rows.append({**row, "texts": texts, "states": states})
    natural = []
    extra_by_source = {"TOXICN": 11, "COLD": 24}
    for source in SOURCES:
        lookup = {r["id"]: r for r in local["sets"][source]["test"]}
        selection = read_json(ROOT / "scripts" / f"concept_matched_edit_natural_{source.lower()}.json")
        strata = {"balanced": 32, "enriched": 16, "exclusion_enriched": extra_by_source[source]}
        if (Counter(r["stratum"] for r in selection) != strata
                or len({r["id"] for r in selection}) != sum(strata.values())):
            raise ValueError(f"{source} 的自然留出原文须与冻结分层和样本数一致。")
        for row in selection:
            if row["id"] not in lookup or row["text"] != lookup[row["id"]]["text"]:
                raise ValueError(f"自然文本未与官方测试原文匹配：{row['id']}")
            validate_states(row["states"], FOCAL)
            natural.append({**row, "source": source})
    return challenge_rows, natural


def fitted_threshold(y, p):
    from sklearn.metrics import precision_recall_curve

    prec, rec, thresholds = precision_recall_curve(y, p)
    f1 = [2 * a * b / (a + b) if a + b else 0. for a, b in zip(prec[:-1], rec[:-1])]
    best = max(range(len(thresholds)), key=lambda i: (f1[i], -abs(float(thresholds[i]) - .5)))
    return float(thresholds[best])


def predictions_metrics(y, p, threshold):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    predicted = [int(v >= threshold) for v in p]
    return {"n": len(y), "threshold": threshold, "f1": float(f1_score(y, predicted, zero_division=0)),
            "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y, predicted))}


def task_from_concepts(encoder, head, tokenizer, local, seed, torch, device):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    views = {}
    for source, splits in local["sets"].items():
        views[source] = {}
        for split, rows in splits.items():
            scores = np.asarray(probabilities(encoder, head, tokenizer, [r["text"] for r in rows], torch, device))
            views[source][split] = ((scores >= .5).astype(np.int8), [r["y"] for r in rows])
    results = {}
    for source, splits in views.items():
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=1., max_iter=1000, random_state=seed)
        clf.fit(*splits["train"])
        x_dev, y_dev = splits["dev"]
        threshold = fitted_threshold(y_dev, clf.predict_proba(x_dev)[:, 1])
        results[source] = {"weights": dict(zip(CONCEPTS, clf.coef_[0].tolist(), strict=True)),
                           "test": {}}
        for evaluation_source, evaluation_splits in views.items():
            x_test, y_test = evaluation_splits["test"]
            values = clf.predict_proba(x_test)[:, 1]
            results[source]["test"][evaluation_source] = predictions_metrics(y_test, values, threshold)
    return results


def blackbox(model_path, tokenizer, splits, seed, torch, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    encoder, head = new_encoder(model_path, 1, torch, device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=PROTOCOL["learning_rate"])
    best = None
    for epoch in range(1, PROTOCOL["blackbox_epochs"] + 1):
        encoder.train()
        head.train()
        for rows in batches(splits["train"], PROTOCOL["batch"], rng):
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(encoder, head, token_batch(tokenizer, [r["text"] for r in rows], device)).squeeze(-1)
            labels = torch.tensor([r["y"] for r in rows], dtype=logits.dtype, device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("黑盒训练损失无效。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
        encoder.eval()
        head.eval()
        y_dev = [r["y"] for r in splits["dev"]]
        p_dev = [p[0] for p in probabilities(encoder, head, tokenizer, [r["text"] for r in splits["dev"]], torch, device)]
        threshold = fitted_threshold(y_dev, p_dev)
        dev_f1 = predictions_metrics(y_dev, p_dev, threshold)["f1"]
        print(f"blackbox/{seed} epoch {epoch}: dev F1 {dev_f1:.4f}", flush=True)
        if best is None or dev_f1 > best["dev_f1"]:
            best = {"dev_f1": dev_f1, "epoch": epoch, "threshold": threshold,
                    "state": [{k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
                              for module in (encoder, head)]}
    for module, state in zip((encoder, head), best.pop("state"), strict=True):
        module.load_state_dict(state)
    y_test = [r["y"] for r in splits["test"]]
    p_test = [p[0] for p in probabilities(encoder, head, tokenizer, [r["text"] for r in splits["test"]], torch, device)]
    return {**best, "test": predictions_metrics(y_test, p_test, best["threshold"])}


def train(args, tokenizer, torch, device):
    out = args.output_dir
    local = local_data(out)
    weak = label_rows(out, local)
    sealed = read_json(out / "sealed_groups.json")
    if not sealed["trainable"]:
        raise ValueError("独立复核后的编辑组低于冻结的各概念覆盖要求，查看 seal_summary.json。")
    if sealed["edit_sha256"] != digest(read_json(out / "edit_output.json")):
        raise ValueError("编辑生成文件在冻结后变化。")
    warm = basis(out, local, args.model_path)
    if read_json(out / "warmup_meta.json") != warm or read_json(out / "edit_input.json")["training"] != digest(warm):
        raise ValueError("当前训练未使用对应的本地初训。")
    # 所有实验臂用同一份经独立复核的自然原文标签。
    weak_by_id = {r["id"]: r for r in weak}
    for group in sealed["groups"]:
        row = weak_by_id[group["original_id"]]
        if row["text"] != group["texts"][0]:
            raise ValueError(f"复核原文与初训来源不一致：{group['id']}")
        row["states"][CONCEPTS.index(group["concept"])] = group["states"][0]
    challenge, natural = diagnostics_inputs(local)
    meta = {"sealed": digest(sealed), "warmup": warm, "challenge": digest(challenge), "natural": digest(natural),
            "implementation": digest(Path(__file__).read_text(encoding="utf-8"))}
    path = out / "plm_results.json"
    results = read_json(path) if path.exists() else {"meta": meta, "runs": {}, "blackbox": {}}
    if results["meta"] != meta:
        raise ValueError("结果断点与数据、模型或训练代码不匹配。")
    for seed in PROTOCOL["seeds"]:
        for arm in ARMS:
            key = f"{arm}:{seed}"
            if key in results["runs"]:
                continue
            encoder, head = new_encoder(args.model_path, len(CONCEPTS), torch, device)
            load_warmup(out / "warmup.safetensors", encoder, head)
            fit_concepts(encoder, head, tokenizer, weak, sealed["groups"], arm, seed, PROTOCOL["fit_epochs"], torch, device)
            scored = probabilities(encoder, head, tokenizer, [t for r in challenge for t in r["texts"]],
                                   torch, device, truncate=False)
            natural_scores = probabilities(encoder, head, tokenizer, [r["text"] for r in natural], torch, device)
            results["runs"][key] = {
                "challenge": {row["id"]: [p[CONCEPTS.index(row["concept"])] for p in scored[4*i:4*i+4]]
                              for i, row in enumerate(challenge)},
                "natural": {row["id"]: p[:len(FOCAL)] for row, p in zip(natural, natural_scores, strict=True)},
                "task": task_from_concepts(encoder, head, tokenizer, local, seed, torch, device),
            }
            atomic_write_json(path, results)
            del encoder, head
            gc.collect()
    for source in SOURCES:
        if source not in results["blackbox"]:
            print(f"黑盒基线：{source}", flush=True)
            results["blackbox"][source] = blackbox(args.model_path, tokenizer, local["sets"][source],
                                                   PROTOCOL["seeds"][0], torch, device)
            atomic_write_json(path, results)
    print(f"评估数据：{path}")


def matched_metrics(states, probs):
    b, a, cb, ca = probs
    directed = (states[1] - states[0]) * (a - b)
    drift = abs(ca - cb)
    hard = tuple(int(p >= .5) for p in probs)
    return {"joint": float(hard == tuple(states)), "directed_delta": directed, "control_drift": drift,
            "response": float(directed >= PROTOCOL["margin"] and drift <= PROTOCOL["control_tolerance"])}


def means(rows):
    rows = list(rows)
    return {k: statistics.mean(r[k] for r in rows) for k in rows[0]}


def natural_metrics(natural, runs):
    results = {}
    for source in SOURCES:
        one_source = [r for r in natural if r["source"] == source]
        results[source] = {}
        for col, concept in enumerate(FOCAL):
            positives = [r["id"] for r in one_source if r["states"][concept] == 1]
            negatives = [r["id"] for r in one_source if r["states"][concept] == 0]
            tpr = statistics.mean(run["natural"][i][col] >= .5 for run in runs for i in positives) if positives else None
            tnr = statistics.mean(run["natural"][i][col] < .5 for run in runs for i in negatives) if negatives else None
            results[source][concept] = {"positive": len(positives), "negative": len(negatives), "sensitivity": tpr,
                                        "specificity": tnr, "balanced_accuracy": (tpr + tnr) / 2
                                        if min(len(positives), len(negatives)) >= 5 else None}
    return results


def paired_interval(challenge, scores):
    rng = random.Random(PROTOCOL["seed"])
    strata = [[scores[r["id"]] for r in challenge if r["concept"] == c] for c in FOCAL]
    values = sorted(statistics.mean(v for group in strata for v in rng.choices(group, k=len(group)))
                    for _ in range(3000))
    return [values[74], values[2924]]


def decide(out):
    local = local_data(out)
    sealed = read_json(out / "sealed_groups.json")
    challenge, natural = diagnostics_inputs(local)
    data = read_json(out / "plm_results.json")
    expected = {f"{arm}:{s}" for arm in ARMS for s in PROTOCOL["seeds"]}
    if set(data["runs"]) != expected or set(data["blackbox"]) != set(SOURCES):
        raise ValueError("评价需要 4 个实验臂的全部预注册种子，以及两个来源的黑盒基线")
    if (data["meta"]["sealed"] != digest(sealed) or data["meta"]["challenge"] != digest(challenge)
            or data["meta"]["natural"] != digest(natural) or data["meta"]["warmup"]["manifest"] != digest(local)):
        raise ValueError("评分文件与冻结材料不一致")
    all_arms, by_id = {}, {}
    for arm in ARMS:
        runs = [data["runs"][f"{arm}:{seed}"] for seed in PROTOCOL["seeds"]]
        by_id[arm] = {r["id"]: means(matched_metrics(r["states"], run["challenge"][r["id"]]) for run in runs)
                      for r in challenge}
        all_arms[arm] = {"challenge": means(by_id[arm].values()),
                         "by_concept": {c: means(by_id[arm][r["id"]] for r in challenge if r["concept"] == c)
                                        for c in FOCAL},
                         "natural": natural_metrics(natural, runs),
                         "task": {s: {t: means({k: v for k, v in run["task"][s]["test"][t].items()
                                                if k in ("f1", "macro_f1", "accuracy")} for run in runs)
                                      for t in SOURCES} for s in SOURCES}}
    gains = {}
    for baseline in ("augmentation", "edit_only"):
        delta = {i: r["joint"] - by_id[baseline][i]["joint"] for i, r in by_id["matched"].items()}
        gains[baseline] = {"delta": statistics.mean(delta.values()), "ci95": paired_interval(challenge, delta)}
    natural_changes = {}
    for source in SOURCES:
        before = all_arms["augmentation"]["natural"][source]
        after = all_arms["matched"]["natural"][source]
        changes = [after[c]["balanced_accuracy"] - before[c]["balanced_accuracy"] for c in FOCAL
                   if before[c]["balanced_accuracy"] is not None]
        natural_changes[source] = statistics.mean(changes) if changes else None
    checks = {"challenge": all(g["delta"] >= PROTOCOL["min_gain"] and g["ci95"][0] > 0 for g in gains.values()),
              "natural": all(x is not None and x >= -PROTOCOL["max_natural_drop"] for x in natural_changes.values())}
    report = {"decision": "advance_mechanism" if all(checks.values()) else "stop_this_formulation", "checks": checks,
              "source_results": all_arms, "paired_gain": gains, "natural_change": natural_changes,
              "blackbox": data["blackbox"], "train_edits": len(sealed["groups"])}
    atomic_write_json(out / "decision.json", report)
    print(json.dumps({"decision": report["decision"], "paired_gain": gains,
                      "natural_change": natural_changes}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("mine", "train", "decide"):
        command = sub.add_parser(name)
        command.add_argument("--output-dir", type=Path, default=OUT)
        if name != "decide":
            command.add_argument("--model-path", type=Path, required=True)
            command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "decide":
        decide(args.output_dir)
        return
    if args.model_path.name != PLM_NAME:
        parser.error(f"本地 PLM 目录必须是 {PLM_NAME}")
    import torch
    from transformers import AutoTokenizer

    device = compute_device(torch, args.device)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("梯度线索需要具有 offset mapping 的 fast tokenizer。")
    if args.command == "mine":
        mine(args, tokenizer, torch, device)
    else:
        train(args, tokenizer, torch, device)


if __name__ == "__main__":
    main()
