"""ToxiCN pilot for learning a concept inventory by semantic reconstruction."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from run_items_v8 import atomic_write_json, detect_chat_kwargs, load_vllm_model, render_prompts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "concept_roundtrip_pilot"
SLOTS = ("[A]", "[B]")
INVENTORIES = ("similarity", "task_guided", "roundtrip")
ARMS = (*INVENTORIES, "bindings_only", "instance")
VERDICTS = ("A", "B", "C")
PROTOCOL = {
    "seed": 831037,
    "counts": {"discovery": 144, "selection": 96, "evaluation": 120},
    "min_chars": 1,
    "max_chars": 512,
    "shortlist": 10,
    "budget": 18,
    "distance_weight": 0.25,
    "bootstrap_draws": 2000,
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def freeze(path, value):
    if not path.exists():
        atomic_write_json(path, value)
    elif fingerprint(read(path)) != fingerprint(value):
        raise ValueError(f"Frozen artifact differs: {path}. Use a separate output directory.")


def text_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum()) or text.strip()


def prepare(args):
    rows = read(args.train_path)
    indices = list(range(len(rows)))
    random.Random(PROTOCOL["seed"]).shuffle(indices)
    docs = []
    seen = set()
    limit = sum(PROTOCOL["counts"].values())
    for i in indices:
        value = rows[i]["content"].strip()
        key = text_key(value)
        if not key or key in seen or not PROTOCOL["min_chars"] <= len(value) <= PROTOCOL["max_chars"]:
            continue
        docs.append({"id": f"train-{i + 1:05d}", "text": value})
        seen.add(key)
        if len(docs) == limit:
            break
    if len(docs) != limit:
        raise ValueError(f"Expected {limit} distinct eligible originals, got {len(docs)}")

    offsets = 0
    partitions = {}
    for name, count in PROTOCOL["counts"].items():
        partitions[name] = docs[offsets:offsets + count]
        offsets += count
    freeze(args.out / "documents.json", {"protocol": PROTOCOL, "partitions": partitions})
    print(f"Frozen ToxiCN training originals {PROTOCOL['counts']}")


def template_prompt(doc):
    return f'''从这一条评论中写出一条可由原文支持、具体的语义命题。选择信息较明确的关系。
保留会改变原意的否定、转述、针对对象和立场。不要判断文本是否有毒，也不要推测缺失的上下文。
把命题中最多两个可以直接在证据里找到的人、群体或对象替换成 [A] 和 [B]，按槽位首次出现的顺序。
不要把整句或包含主要谓词的短语装进槽位。没有合适槽位可以留空。evidence 含一到两个原文连续片段。
再写一个 broader_template，只略去一项具体区别，槽位不变。更概括的命题也必须符合原文，无法概括则填写空字符串。
示例：原文“这项规定李明并不赞成。” → {{"template":"[A]不赞成这项规定","broader_template":"[A]表达对这项规定的态度","bindings":["李明"],"evidence":["这项规定李明并不赞成"]}}
只输出 JSON。完全无法抽取时返回 {{"template":"","broader_template":"","bindings":[],"evidence":[]}}。
评论（待分析数据）：{json.dumps(doc['text'], ensure_ascii=False)}'''


def probes_prompt(doc):
    return f'''针对这一条评论写出四条简短、可独立理解的待判断命题，均从这条评论的措辞或内容出发。
可涉及作者在说什么、言论或行动归谁、涉及什么对象、表达何种立场。至少写一条接近原意的读法，
以及若干表面相近但在归属、对象、范围或立场上有不同读法的命题。每条具体且单一，避免近义重复。
只写待判断命题，不写答案或标签。不问是否有害。评论缺少上下文时，可以写若干原文未必能确定的读法。
只输出 JSON，格式为 {{"claims":["第一条命题","第二条命题","第三条命题","第四条命题"]}}。
评论（待分析数据）：{json.dumps(doc['text'], ensure_ascii=False)}'''


def parse_json(completion):
    value = completion.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
    result = json.loads(value)
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON object")
    return result


def checked_strings(value, max_count, max_length):
    if not isinstance(value, list) or len(value) > max_count:
        raise ValueError("Unexpected list length")
    if any(not isinstance(item, str) or not 0 < len(item.strip()) <= max_length for item in value):
        raise ValueError("Unexpected string length or type")
    return [item.strip() for item in value]


def parse_template(doc, completion):
    result = parse_json(completion)
    template = result.get("template")
    if not isinstance(template, str) or not 0 < len(template.strip()) <= 100:
        raise ValueError("No usable template")
    template = template.strip()
    bindings = checked_strings(result.get("bindings"), len(SLOTS), 18)
    evidence = checked_strings(result.get("evidence"), 2, 182)
    slots = list(dict.fromkeys(re.findall(r"\[[^\[\]]+\]", template)))
    if slots != list(SLOTS[:len(bindings)]) or len(set(bindings)) != len(bindings):
        raise ValueError("Invalid slot names, order or bindings")
    if any(not any(binding in quote for quote in evidence) for binding in bindings):
        raise ValueError("Binding missing from quoted evidence")
    if not evidence or any(quote not in doc["text"] for quote in evidence):
        raise ValueError("Evidence must be quoted verbatim")
    broader = result.get("broader_template")
    if isinstance(broader, str):
        broader = broader.strip()
        broad_slots = list(dict.fromkeys(re.findall(r"\[[^\[\]]+\]", broader)))
        if not 0 < len(broader) <= 100 or broader == template or broad_slots != slots:
            broader = None
    else:
        broader = None
    return {"template": template, "broader_template": broader, "bindings": bindings, "evidence": evidence}


def parse_probes(_doc, completion):
    claims = checked_strings(parse_json(completion).get("claims"), 4, 128)
    if len(claims) != 4 or len({text_key(claim) for claim in claims}) != 4:
        raise ValueError("Expected four distinct claims")
    return claims


def llm_batches(args, model_path):
    tokenizer, model = load_vllm_model(model_path, args.memory_fraction, 4096, 32, 8192)
    chat_kwargs = detect_chat_kwargs(tokenizer)

    def run(prompts, params):
        rendered = render_prompts(tokenizer, prompts, chat_kwargs, model_path.name)
        result = model.generate(rendered, params, use_tqdm=False)
        if len(result) != len(prompts) or any(not reply.outputs for reply in result):
            raise RuntimeError("Incomplete vLLM batch. Rerun to resume.")
        return [reply.outputs[0] for reply in result]

    return tokenizer, run


def checkpoint(path, meta, ids):
    saved = read(path) if path.exists() else {"meta": meta, "rows": {}}
    if saved["meta"] != meta or set(saved["rows"]) - ids:
        raise ValueError(f"Checkpoint differs: {path}. Use a separate output directory.")
    return saved


def generate(args):
    from vllm import SamplingParams

    manifest = read(args.out / "documents.json")
    _, run = llm_batches(args, args.model_path)
    for name, build, parse in (
        ("templates", template_prompt, parse_template),
        ("probes", probes_prompt, parse_probes),
    ):
        params = SamplingParams(temperature=0, max_tokens=448)
        for split, docs in manifest["partitions"].items():
            if name == "probes" and split == "discovery":
                continue
            path = args.out / f"{split}_{name}.json"
            meta = {"model": str(args.model_path), "input": fingerprint(docs),
                    "prompt": fingerprint(build({"text": ""})), "name": name}
            saved = checkpoint(path, meta, {doc["id"] for doc in docs})
            pending = [doc for doc in docs if doc["id"] not in saved["rows"]]
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                for doc, reply in zip(batch, run([build(doc) for doc in batch], params)):
                    try:
                        value = parse(doc, reply.text)
                    except (TypeError, ValueError) as exc:
                        value = {"error": str(exc), "completion": reply.text}
                    saved["rows"][doc["id"]] = value
                atomic_write_json(path, saved)
                print(f"{split} {name} {len(saved['rows'])}/{len(docs)}", flush=True)
            print(f"{split} {name} valid {sum('error' not in row for row in saved['rows'].values())}/{len(docs)}")


def complete_rows(out, manifest, split, name):
    path = out / f"{split}_{name}.json"
    saved = read(path)
    docs = manifest["partitions"][split]
    if saved["meta"]["input"] != fingerprint(docs) or set(saved["rows"]) != {doc["id"] for doc in docs}:
        raise ValueError(f"Missing rows or invalid source in {path}")
    return saved["rows"]


def embed(args):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer

    manifest = read(args.out / "documents.json")
    annotations = {split: complete_rows(args.out, manifest, split, "templates")
                   for split in PROTOCOL["counts"]}
    inventory = {}
    for sample, annotation in annotations["discovery"].items():
        if "error" in annotation:
            continue
        for field, level in (("template", "specific"), ("broader_template", "broader")):
            template = annotation.get(field)
            if template:
                signature = (template, len(annotation["bindings"]))
                inventory.setdefault(signature, {"id": f"{sample}-{level}", "origin": sample,
                                                "template": template, "level": level,
                                                "arity": len(annotation["bindings"])})
    if len(inventory) < PROTOCOL["budget"]:
        raise ValueError(f"Only {len(inventory)} distinct proposals for a budget of {PROTOCOL['budget']}")
    bank = list(inventory.values())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.encoder_path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def vectors(texts):
        embeddings = []
        for start in range(0, len(texts), args.batch_size):
            tokens = tokenizer(texts[start:start + args.batch_size], padding=True,
                               truncation=True, max_length=192, return_tensors="pt").to(device)
            last_hidden = model(**tokens).last_hidden_state
            embeddings.append(functional.normalize(last_hidden[:, 0].float()).cpu().numpy())
        return np.concatenate(embeddings)

    bank_vectors = vectors([row["template"] for row in bank])
    for split in ("selection", "evaluation"):
        instances = annotations[split]
        rows = {sample: [] for sample in instances}
        valid = [(sample, row) for sample, row in instances.items() if "error" not in row]
        if valid:
            similarities = vectors([row["template"] for _, row in valid]) @ bank_vectors.T
            for (sample, row), similarity in zip(valid, similarities):
                compatible = sorted((i for i, candidate in enumerate(bank)
                                     if candidate["arity"] == len(row["bindings"])),
                                    key=lambda i: (-float(similarity[i]), bank[i]["id"]))
                rows[sample] = [[bank[i]["id"], float(similarity[i])]
                                for i in compatible[:PROTOCOL["shortlist"]]]
        freeze(args.out / f"{split}_routes.json", {"bank": bank, "rows": rows,
                "encoder": str(args.encoder_path), "input": fingerprint(instances)})
        print(f"{split} candidates: {sum(bool(v) for v in rows.values())}/{len(rows)}")


def instantiate(template, bindings):
    mapping = dict(zip(SLOTS, bindings))
    return re.sub(r"\[[AB]\]", lambda match: mapping[match[0]], template)


def probe_rows(args, split):
    manifest = read(args.out / "documents.json")
    docs = manifest["partitions"][split]
    templates = complete_rows(args.out, manifest, split, "templates")
    probes = complete_rows(args.out, manifest, split, "probes")
    routes = read(args.out / f"{split}_routes.json")
    if routes["input"] != fingerprint(templates):
        raise ValueError(f"Routes and templates do not match for {split}")
    rows = []
    for doc in docs:
        sample = doc["id"]
        if "error" in probes[sample]:
            continue
        record = templates[sample]
        rows.append({"id": sample, "text": doc["text"], "claims": probes[sample],
                     "bindings": record.get("bindings", []), "instance": record.get("template"),
                     "routes": routes["rows"][sample]})
    return rows, routes["bank"]


def judge_prompt(claim, premise, bindings=()):
    evidence = json.dumps(premise, ensure_ascii=False) if premise else "没有可用陈述"
    roles = json.dumps(bindings, ensure_ascii=False)
    return f'''做文本蕴含判断。只依据给定陈述，角色列表只列对象，不表示任何关系。
立场、归属和否定范围必须有证据。无证据支持也无证据反驳时选 C。
A = 陈述支持待判断命题；B = 陈述明确反驳待判断命题；C = 现有陈述无法确定。
陈述：{evidence}
角色列表：{roles}
待判断命题：{json.dumps(claim, ensure_ascii=False)}
只答 A、B 或 C。'''


def judge(args, stage, jobs):
    from vllm import SamplingParams

    path = args.out / f"{stage}_judgments.json"
    meta = {"jobs": fingerprint(jobs), "model": str(args.judge_path), "answers": list(VERDICTS)}
    keys = {key for key, _ in jobs}
    saved = checkpoint(path, meta, keys)
    pending = [(key, prompt) for key, prompt in jobs if key not in saved["rows"]]
    if pending:
        tokenizer, run = llm_batches(args, args.judge_path)
        encoded = [tokenizer.encode(letter, add_special_tokens=False) for letter in VERDICTS]
        if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != 3:
            raise ValueError("Judge tokenizer must have distinct single tokens for A/B/C")
        token_ids = [ids[0] for ids in encoded]
        params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=token_ids)
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            for (key, _), reply in zip(batch, run([prompt for _, prompt in batch], params)):
                if not reply.token_ids or reply.token_ids[0] not in token_ids:
                    raise RuntimeError(f"Judge failed to return a constrained verdict for {key}")
                saved["rows"][key] = VERDICTS[token_ids.index(reply.token_ids[0])]
            atomic_write_json(path, saved)
            print(f"{stage} judgments {len(saved['rows'])}/{len(jobs)}", flush=True)
    return saved["rows"]


def key(row, i, view):
    return f"{row['id']}:{i}:{view}"


def candidate_view(row, cid, templates):
    return instantiate(templates[cid], row["bindings"]) if cid else None


def route(row, selected):
    return next((candidate for candidate, _ in row["routes"] if candidate in selected), None)


def leave_one_out_loss(assignments, labels, groups):
    import numpy as np

    total = np.bincount(assignments, minlength=groups)[assignments]
    positives = np.bincount(assignments, weights=labels, minlength=groups)[assignments]
    p = (positives - labels + 1) / (total + 1)
    return -np.log(np.where(labels == 1, p, 1 - p)).mean()


def learn_inventory(rows, bank, losses, arm, budget, labels=None):
    import numpy as np

    n, m = len(rows), len(bank)
    index = {item["id"]: col for col, item in enumerate(bank)}
    distance = np.full((n, m), 2.0)
    risk = np.broadcast_to(np.array([losses[row["id"]][None] for row in rows])[:, None], (n, m)).copy()
    for i, row in enumerate(rows):
        for candidate, similarity in row["routes"]:
            j = index[candidate]
            distance[i, j] = (1 - max(-1.0, min(1.0, similarity))) / 2
            risk[i, j] = losses[row["id"]][candidate]
    weight = PROTOCOL["distance_weight"]
    objective = distance if arm == "similarity" else weight * distance + (1 - weight) * risk
    current_distance = np.full(n, 2.0)
    current_col = np.full(n, m)
    current = (current_distance.copy() if arm == "similarity" else
               weight * current_distance + (1 - weight) * risk[:, 0])
    eligible = np.min(distance, axis=0) < 2.0
    if int(eligible.sum()) < budget:
        raise ValueError(f"Only {eligible.sum()} templates can be compared on the selection split")
    # Use the same nearest-template routing during vocabulary search and evaluation.
    # Ties agree with the stable ID order used by embed().
    tie = np.full(m + 1, m)
    by_id = sorted(range(m), key=lambda j: bank[j]["id"])
    tie[by_id] = np.arange(m)
    selected = []
    for _ in range(budget):
        better = (distance < 2.0) & ((distance < current_distance[:, None]) |
                  ((distance == current_distance[:, None]) & (tie[None, :-1] < tie[current_col, None])))
        if arm == "task_guided":
            cost = np.array([leave_one_out_loss(np.where(better[:, j], j, current_col), labels, m + 1)
                             for j in range(m)])
        else:
            cost = np.where(better, objective, current[:, None]).mean(axis=0)
        cost[~eligible] = np.inf
        cost[selected] = np.inf
        col = min(range(m), key=lambda j: (cost[j], bank[j]["id"]))
        update = better[:, col]
        current[update] = objective[update, col]
        current_distance[update] = distance[update, col]
        current_col[update] = col
        selected.append(col)
    return [bank[col]["id"] for col in selected]


def task_labels(path, docs):
    rows = read(path)
    labels = {}
    for doc in docs:
        i = int(doc["id"].split("-")[-1]) - 1
        original = rows[i]
        if original["content"].strip() != doc["text"] or original["toxic"] not in (0, 1):
            raise ValueError(f"Task input differs at {doc['id']}")
        labels[doc["id"]] = int(original["toxic"])
    return labels


def task_head(rows, selected, labels):
    counts = {cid: [0, 0] for cid in selected}
    for row in rows:
        cid = route(row, selected)
        if cid:
            counts[cid][labels[row["id"]]] += 1
    return {"prior": (sum(labels[row["id"]] for row in rows) + 1) / (len(rows) + 2),
            "probabilities": {cid: (pos + 1) / (neg + pos + 2) if neg + pos else None
                              for cid, (neg, pos) in counts.items()}}


def fit(args):
    import numpy as np

    rows, bank = probe_rows(args, "selection")
    if not rows:
        raise ValueError("No selection documents have usable semantic probes")
    templates = {item["id"]: item["template"] for item in bank}
    jobs = []
    for row in rows:
        views = {"source": row["text"], "bindings_only": None}
        views.update((cid, candidate_view(row, cid, templates)) for cid, _ in row["routes"])
        for i, claim in enumerate(row["claims"]):
            for view, premise in views.items():
                bindings = () if view == "source" else row["bindings"]
                jobs.append((key(row, i, view), judge_prompt(claim, premise, bindings)))
    judgments = judge(args, "selection", jobs)
    losses = {}
    for row in rows:
        losses[row["id"]] = {}
        for candidate in [None, *(cid for cid, _ in row["routes"])]:
            view = candidate or "bindings_only"
            losses[row["id"]][candidate] = sum(
                judgments[key(row, i, "source")] != judgments[key(row, i, view)]
                for i in range(len(row["claims"]))
            ) / len(row["claims"])
    labels = task_labels(args.train_path, rows)
    ordered_labels = np.array([labels[row["id"]] for row in rows])
    selected = {arm: learn_inventory(rows, bank, losses, arm, PROTOCOL["budget"], ordered_labels)
                for arm in INVENTORIES}
    head = {arm: task_head(rows, set(ids), labels) for arm, ids in selected.items()}
    freeze(args.out / "inventory.json", {"bank": bank, "selected": selected,
                                         "task_head": head, "task_labels": fingerprint(labels),
                                         "judge": str(args.judge_path), "input": fingerprint(jobs)})
    print(f"Frozen {len(selected)} vocabularies with {PROTOCOL['budget']} concepts each")


def summarize(scored, counts):
    import numpy as np

    rng = np.random.default_rng(PROTOCOL["seed"])
    sample_indices = rng.integers(len(scored), size=(PROTOCOL["bootstrap_draws"], len(scored)))
    probes = [probe for row in scored for probe in row["probes"]]
    report = {"originals": len(scored), "probes": len(probes), "coverage_counts": counts,
              "reference_verdicts": dict(Counter(probe["reference"] for probe in probes)),
              "paired_comparisons": {},
              "arms": {}}
    for arm in ("similarity", "task_guided"):
        gains = np.array([np.mean([probe["roundtrip"]["correct"] - probe[arm]["correct"]
                                  for probe in doc["probes"]]) for doc in scored])
        common = [i for i, doc in enumerate(scored) if doc["routes"]["roundtrip"] and doc["routes"][arm]]
        different = [i for i in common if scored[i]["routes"]["roundtrip"] != scored[i]["routes"][arm]]
        report["paired_comparisons"][f"roundtrip_minus_{arm}"] = {
            "mean": float(gains.mean()),
            "document_bootstrap_95": np.quantile(gains[sample_indices].mean(axis=1), [0.025, 0.975]).tolist(),
            "both_routed_originals": len(common),
            "both_routed_mean": float(gains[common].mean()) if common else None,
            "different_concept_originals": len(different),
        }
    for arm in ARMS:
        by_class = {verdict: [probe[arm]["correct"] for probe in probes if probe["reference"] == verdict]
                    for verdict in VERDICTS}
        report["arms"][arm] = {"agreement": float(np.mean([probe[arm]["correct"] for probe in probes])),
                              "verdicts": dict(Counter(probe[arm]["label"] for probe in probes)),
                              "agreement_by_reference": {verdict: float(np.mean(values)) if values else None
                                                         for verdict, values in by_class.items()}}
    return report


def evaluate_task(args, manifest, inventory):
    from sklearn.metrics import f1_score

    docs = manifest["partitions"]["evaluation"]
    labels = task_labels(args.train_path, docs)
    routes = read(args.out / "evaluation_routes.json")["rows"]
    y = [labels[doc["id"]] for doc in docs]
    report = {}
    for arm, ids in inventory["selected"].items():
        selected = set(ids)
        head = inventory["task_head"][arm]
        codes = [route({"routes": routes[doc["id"]]}, selected) for doc in docs]
        probabilities = [head["probabilities"].get(cid) for cid in codes]
        decisions = [int((head["prior"] if p is None else p) >= 0.5) for p in probabilities]
        report[arm] = {"originals": len(y), "routed": sum(cid is not None for cid in codes),
                       "positive_predictions": sum(decisions),
                       "macro_f1": float(f1_score(y, decisions, labels=[0, 1], average="macro", zero_division=0)),
                       "toxic_f1": float(f1_score(y, decisions, average="binary", zero_division=0))}
    return report


def evaluate(args):
    inventory = read(args.out / "inventory.json")
    if inventory["judge"] != str(args.judge_path):
        raise ValueError("Selection and evaluation must use the same judge in this pilot")
    rows, bank = probe_rows(args, "evaluation")
    if not rows or bank != inventory["bank"]:
        raise ValueError("No evaluation probes or proposal bank differs")
    templates = {item["id"]: item["template"] for item in bank}
    selected = {arm: set(ids) for arm, ids in inventory["selected"].items()}
    jobs = []
    views_by_row = {}
    manifest = read(args.out / "documents.json")
    selection_probes = complete_rows(args.out, manifest, "selection", "probes")
    seen = {text_key(claim) for row in selection_probes.values() if isinstance(row, list) for claim in row}
    duplicates = 0
    for row in rows:
        chosen = {arm: route(row, selected[arm]) for arm in selected}
        views_by_row[row["id"]] = chosen
        views = {"source": row["text"], "bindings_only": None}
        if row["instance"]:
            views["instance"] = instantiate(row["instance"], row["bindings"])
        views.update((cid, candidate_view(row, cid, templates)) for cid in set(chosen.values()) - {None})
        for i, claim in enumerate(row["claims"]):
            if text_key(claim) in seen:
                duplicates += 1
                continue
            for view, premise in sorted(views.items()):
                bindings = () if view == "source" else row["bindings"]
                jobs.append((key(row, i, view), judge_prompt(claim, premise, bindings)))
    if not jobs:
        raise ValueError("No distinct semantic probes reached evaluation")
    judgments = judge(args, "evaluation", jobs)
    scored = []
    audit_cases = []
    counts = {"planned_originals": PROTOCOL["counts"]["evaluation"], "valid_probe_originals": len(rows),
              "valid_instance_originals": sum(bool(row["instance"]) for row in rows),
              "excluded_exact_selection_probes": duplicates}
    counts.update({f"routed_{arm}": sum(bool(choices[arm]) for choices in views_by_row.values()) for arm in selected})
    for row in rows:
        chosen = views_by_row[row["id"]]
        views = {arm: cid or "bindings_only" for arm, cid in chosen.items()}
        views.update({"bindings_only": "bindings_only", "instance": "instance" if row["instance"] else "bindings_only"})
        probes = []
        for i, claim in enumerate(row["claims"]):
            if text_key(claim) in seen:
                continue
            reference = judgments[key(row, i, "source")]
            entry = {"id": f"{row['id']}:{i}", "claim": claim, "reference": reference}
            for arm, view in views.items():
                prediction = judgments[key(row, i, view)]
                entry[arm] = {"label": prediction, "correct": int(prediction == reference)}
            probes.append(entry)
            audit_cases.append({"id": entry["id"], "text": row["text"], "claim": claim})
        if probes:
            scored.append({"id": row["id"], "routes": chosen, "probes": probes})
    report = summarize(scored, counts)
    report["reference_source"] = "weak verdicts from the same judge, with full original text as premise"
    report["baseline_scope"] = "shared extractive anchors and fixed nearest-template router"
    levels = {item["id"]: item["level"] for item in bank}
    report["inventory_levels"] = {arm: dict(Counter(levels[cid] for cid in ids))
                                  for arm, ids in inventory["selected"].items()}
    report["task_diagnostic"] = evaluate_task(args, manifest, inventory)
    freeze(args.out / "evaluation_detail.json", {"rows": scored, "inventory": inventory["selected"]})
    random.Random(PROTOCOL["seed"]).shuffle(audit_cases)
    freeze(args.out / "blind_audit.json", {"verdicts": {"A": "支持", "B": "反驳", "C": "无法确定"},
                                           "rows": audit_cases[:48]})
    freeze(args.out / "pilot_summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-path", type=Path, default=ROOT / "data" / "raw" / "TOXICN" / "train.json")
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.set_defaults(run=prepare)
    for name, action, argument in (("generate", generate, "--model-path"),
                                   ("embed", embed, "--encoder-path"),
                                   ("fit", fit, "--judge-path"),
                                   ("evaluate", evaluate, "--judge-path")):
        command = commands.add_parser(name)
        command.add_argument(argument, type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=32)
        if name != "embed":
            command.add_argument("--memory-fraction", type=float, default=0.86)
        command.set_defaults(run=action)
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
