"""Prepare the evidence-reader JSONL inputs and score returned AutoDL logits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from toxicn_context_concepts import read, write
from toxicn_encoder_baseline import state_arguments
from toxicn_evidence_bottleneck import calibrate_readout
from toxicn_joint_evidence import assess_readout, ground_thresholds
from toxicn_llm_evidence_reader import (
    DATA_DIR, DEFAULT_SCOPE, MODEL_NAME, QUERIES_FILE, REPO_ROOT, RESULTS_DIR, TRAIN_FILE, VERSION, read_jsonl, render,
)
from toxicn_role_bottleneck import annotated_pairs
from toxicn_role_diagnostics import fixed_study, paired_report


ARGUMENTS = 8
TARGETS = 4


def write_jsonl(path, rows):
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return sha256(path.read_bytes()).hexdigest()


def local_digests(args):
    return {name: sha256(getattr(args, name).read_bytes()).hexdigest()
            for name in ("train", "state_train", "assignments", "offsets")}


def prepare(args):
    examples, rows, parts, labels, offset, truth, _ = fixed_study(args.train, args.state_train, args.assignments, args.offsets)
    candidates = read(args.candidates)
    digests = local_digests(args)
    if candidates["train_sha256"] != digests["train"] or [item["row"] for item in candidates["rows"]] != rows:
        raise ValueError("PLM candidates do not match the training data and frozen partition")
    cal = np.array([parts[row] == "calibration" for row in rows])
    weights = calibrate_readout(truth[cal], offset[cal], labels[cal])
    active = (offset + weights.clip(max=0).sum() <= 0) & (offset + weights.clip(min=0).sum() > 0)
    held = set(rows)
    held_texts = {examples[row]["content"] for row in rows}
    fit_texts = {item["content"] for row, item in enumerate(examples) if row not in held} - held_texts
    training = []
    conflicting = 0
    observed = annotated_pairs(args.state_train, fit_texts)
    for text, pairs in sorted(observed.items()):
        grouped = defaultdict(set)
        for argument, target, state in pairs:
            grouped[(argument, target)].add(state)
        for (argument, target), states in sorted(grouped.items()):
            if len(states) != 1:
                conflicting += 1
                continue
            training.append({"text": text, "arg": argument, "target": target if target[0] >= -1 else None,
                             "state": next(iter(states))})

    queries, query_ids = [], {}

    def register(row, view, arg=None, target=None, *, required=False):
        key = row, view, tuple(arg) if arg is not None else None, tuple(target) if target is not None else None
        if key not in query_ids:
            query_ids[key] = len(queries)
            queries.append({"id": len(queries), "row": row, "view": view, "arg": arg, "target": target, "required": required})
        query = query_ids[key]
        if required:
            queries[query]["required"] = True
        return query

    gold_rows = read(args.gold_scores)
    known = annotated_pairs(args.state_train, held_texts)
    for item in gold_rows:
        if item["row"] not in held:
            raise ValueError("A gold query is outside the frozen holdout")
        text = examples[item["row"]]["content"]
        triples = set(known.get(text, []))
        for pair in item["pairs"]:
            argument, target, label = pair["arg"], pair["target"], pair["label"]
            if (tuple(argument), tuple(target), label) not in triples:
                raise ValueError("A gold query does not match a real annotation")
            pair["queries"] = {"context": register(item["row"], "context", required=True),
                               "argument": register(item["row"], "argument", argument, required=True),
                               "bound": register(item["row"], "bound", argument, target, required=True)}

    candidate_rows = []
    for item, reachable in zip(candidates["rows"], active, strict=True):
        row = item["row"]
        ordered = sorted(item["candidates"], key=lambda candidate: (-candidate["validity"], candidate["arg"]))[:ARGUMENTS]
        for candidate in ordered:
            argument = candidate["arg"]
            candidate["argument_query"] = register(row, "argument", argument, required=bool(reachable))
            candidate["targets"] = candidate["targets"][:TARGETS]
            for target in candidate["targets"]:
                target["bound_query"] = register(row, "bound", argument, target["target"], required=bool(reachable))
        candidate_rows.append({"row": row, "reachable": bool(reachable), "candidates": ordered})

    selected = [{"id": item["id"], "text": examples[item["row"]]["content"], "view": item["view"],
                 "arg": item["arg"], "target": item["target"]}
                for item in queries if args.scope == "all" or item["required"]]
    train_max = max(len(render(item["text"], item["arg"], item["target"],
                               "bound" if item["target"] is not None else "argument").encode("utf-8")) for item in training)
    predict_max = max(len(render(item["text"], item["arg"], item["target"], item["view"]).encode("utf-8")) for item in selected)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    input_digests = {"train": write_jsonl(args.data_dir / TRAIN_FILE, training),
                     "queries": write_jsonl(args.data_dir / QUERIES_FILE, selected)}
    report = {"version": VERSION, "model": MODEL_NAME, "scope": args.scope,
              "input_sha256": input_digests, "local_source_sha256": digests,
              "calibration_reachable_documents": int((active & cal).sum()),
              "evaluation_reachable_documents": int((active & ~cal).sum()),
              "train_pairs": len(training), "explicit_role_train_pairs": sum(item["target"] is not None and item["target"][0] >= 0
                                                                              for item in training),
              "conflicting_pairs_excluded": conflicting, "queries": len(selected),
              "max_prompt_utf8_bytes": max(train_max, predict_max),
              "role_candidates_per_argument": TARGETS, "argument_candidates_per_document": ARGUMENTS}
    write(args.results_dir / "pilot_design.json", report)
    write(args.data_dir / "local_manifest.json", {**report, "gold": gold_rows, "candidates": candidate_rows})
    print(f"Prepared {len(training)} training pairs and {len(selected)} queries in {args.data_dir}", flush=True)


def calibrated_score(pairs, parts, key):
    selected = [(row, item) for row, item in pairs if parts[row] == "calibration"]
    ids = [row for row, _ in selected]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    values = [[item[key]] for _, item in selected]
    targets = [item["label"] for _, item in selected]
    fit = LogisticRegression(C=0.5, max_iter=1000).fit(values, targets, sample_weight=1 / counts[inverse])
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def score(args):
    queries, query_digest = read_jsonl(args.data_dir / QUERIES_FILE)
    train_digest = sha256((args.data_dir / TRAIN_FILE).read_bytes()).hexdigest()
    manifest = read(args.data_dir / "local_manifest.json")
    result = read(args.result)
    if (result.get("version") != VERSION or manifest["version"] != VERSION or result["training"]["model"] != MODEL_NAME
            or result["training"]["train_sha256"] != train_digest or result["queries_sha256"] != query_digest
            or manifest["input_sha256"] != {"train": train_digest, "queries": query_digest}
            or manifest["local_source_sha256"] != local_digests(args)):
        raise ValueError("The returned logits, JSONL files, local manifest, and study inputs do not match")
    scope = result["scope"]
    if scope != manifest["scope"] or scope not in {"reachable", "all"}:
        raise ValueError("Returned evaluation scope does not match the prepared queries")
    expected = [item["id"] for item in queries]
    if ([item["id"] for item in result["predictions"]] != expected
            or not all(isfinite(item["logit"]) for item in result["predictions"])):
        raise ValueError("Returned query IDs or reader logits are incomplete or invalid")
    prediction = {item["id"]: item["logit"] for item in result["predictions"]}
    examples, rows, parts, labels, offset, truth, repairs = fixed_study(args.train, args.state_train, args.assignments, args.offsets)
    if [item["row"] for item in manifest["candidates"]] != rows:
        raise ValueError("The local query manifest uses a different holdout")
    original_pairs, remote_pairs, context_control = [], [], []
    for item in manifest["gold"]:
        for pair in item["pairs"]:
            views = {name: prediction[identifier] for name, identifier in pair["queries"].items()}
            original_pairs.append((item["row"], pair))
            remote_pairs.append((item["row"], {"label": pair["label"], "argument_logit": views["argument"],
                                              "bound_logit": views["bound"]}))
            context_control.append((item["row"], {"label": pair["label"], "argument_logit": views["context"],
                                                 "bound_logit": views["argument"]}))
    semantic = {"plm_argument_vs_bound": paired_report(original_pairs, parts, repairs),
                "llm_argument_vs_bound": paired_report(remote_pairs, parts, repairs),
                "llm_context_vs_argument": paired_report(context_control, parts, repairs)}
    cal = np.array([parts[row] == "calibration" for row in rows])
    weights = calibrate_readout(truth[cal], offset[cal], labels[cal])
    texts = [examples[row]["content"] for row in rows]
    annotations = state_arguments(args.state_train, set(texts))
    performance = {}
    for mode, pairs, key in (("plm_bound", original_pairs, "bound_logit"),
                             ("llm_argument_only", remote_pairs, "argument_logit"),
                             ("llm_bound", remote_pairs, "bound_logit")):
        slope, shift = calibrated_score(pairs, parts, key)
        items = deepcopy(manifest["candidates"])
        for item in items:
            if scope == "reachable" and not item["reachable"]:
                item["candidates"] = []
            for candidate in item["candidates"]:
                for target in candidate["targets"]:
                    logit = target["state_logit"]
                    if mode == "llm_argument_only":
                        logit = prediction[candidate["argument_query"]]
                    elif mode == "llm_bound":
                        logit = prediction[target["bound_query"]]
                    target["state_logit"] = slope * logit + shift
        cutoffs = ground_thresholds(items, cal, truth, texts, annotations)
        performance[mode] = {"grounded_cutoffs": cutoffs.tolist(), **assess_readout(
            items, cal, labels, offset, repairs, cutoffs, weights, TARGETS, concept_only=scope == "all")}
    write(args.output, {"model": MODEL_NAME, "trial_scope": scope, "semantic_ground_truth_pairs": semantic,
                        "shared_concept_weights": weights.tolist(), "heldout_performance": performance})
    print(f"Saved matched semantic comparison and fixed-offset evaluation to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data/raw/TOXICN/train.json")
    parser.add_argument("--state-train", type=Path, default=REPO_ROOT / "data/raw/STATE-ToxiCN/train.json")
    parser.add_argument("--assignments", type=Path, default=REPO_ROOT / "results/toxicn_context_concepts/assignments.json")
    parser.add_argument("--offsets", type=Path, default=REPO_ROOT / "results/toxicn_decision_grounding/text_ensemble.jsonl")
    modes = parser.add_subparsers(dest="mode", required=True)
    pack = modes.add_parser("prepare")
    pack.add_argument("--candidates", type=Path, required=True)
    pack.add_argument("--gold-scores", type=Path, required=True)
    pack.add_argument("--data-dir", type=Path, default=DATA_DIR)
    pack.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    pack.add_argument("--scope", choices=("reachable", "all"), default=DEFAULT_SCOPE)
    pack.set_defaults(run=prepare)
    analyze = modes.add_parser("score")
    analyze.add_argument("--data-dir", type=Path, default=DATA_DIR)
    analyze.add_argument("--result", type=Path, default=RESULTS_DIR / f"semantic_logits_{DEFAULT_SCOPE}.json")
    analyze.add_argument("--output", type=Path, default=RESULTS_DIR / "evaluation.json")
    analyze.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
