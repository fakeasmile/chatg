"""Build per-concept training weights from out-of-fold text scores and verified evidence."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from toxicn_context_concepts import PASS, logits, read, write
from toxicn_encoder_baseline import read_examples, select_fold, state_arguments
from toxicn_evidence_bottleneck import calibrate_readout


def make_weights(args: argparse.Namespace) -> None:
    examples, source_hash = read_examples(args.train)
    manifest = read(args.inner / "inner_manifest.json")
    if manifest["train_sha256"] != source_hash:
        raise ValueError("Outer training source does not match the nested-fold manifest")
    labels = np.array([row["toxic"] for row in examples])
    fit_ids, _ = select_fold(labels, manifest["outer_fold"], manifest["outer_split_seed"])
    if fit_ids.tolist() != manifest["original_row_ids"]:
        raise ValueError("Nested data must contain exactly the outer training rows, in order")
    nested, nested_hash = read_examples(args.inner / "inner" / "train.json")
    if nested_hash != manifest["inner_train_sha256"] or nested != [examples[index] for index in fit_ids]:
        raise ValueError("Inner training examples differ from the frozen manifest")
    y = labels[fit_ids]
    oof_scores = np.empty(len(fit_ids), dtype=float)
    predicted = set()
    for directory in args.fit_runs:
        summary = read(directory / "summary.json")
        if summary["train_sha256"] != nested_hash or summary["n_splits"] != len(args.fit_runs):
            raise ValueError("Out-of-fold predictions came from an incompatible training run")
        _, expected = select_fold(y, summary["fold"], summary["split_seed"], summary["n_splits"])
        reported = logits(directory / "validation_predictions.jsonl")
        if set(expected) != set(reported) or predicted.intersection(reported):
            raise ValueError("Out-of-fold prediction coverage is incorrect or repeated")
        for index, row in reported.items():
            if row["label"] != y[index] or not np.isfinite(row["logit"]):
                raise ValueError(f"Invalid out-of-fold prediction at row {index}")
            oof_scores[index] = row["logit"]
        predicted.update(reported)
    if len(predicted) != len(fit_ids):
        raise ValueError("Every outer training row must have a held-out inner prediction")

    texts = [examples[index]["content"] for index in fit_ids]
    annotations = state_arguments(args.state_train, set(texts))
    truth = np.array([[int({sign} in annotations.get(text, {}).values()) for sign in range(2)] for text in texts])
    annotated = truth.any(axis=1)
    text_scores = oof_scores[:, None]
    offset = LogisticRegression(C=0.5, max_iter=1000).fit(text_scores, y).decision_function(text_scores)
    weights = calibrate_readout(truth, offset, y)
    oracle = offset + truth @ weights
    flipped = oracle[:, None] + (1 - 2 * truth) * weights
    # A state error is decisive when it turns the annotated-state prediction from correct to wrong.
    decisive = annotated[:, None] & ((oracle > 0) == y)[:, None] & ((flipped > 0) != y[:, None])
    evidence_weights = 1.0 + 2.0 * decisive
    output = {
        "train_sha256": source_hash, "fold": manifest["outer_fold"], "split_seed": manifest["outer_split_seed"],
        "state_source_sha256": sha256(args.state_train.read_bytes()).hexdigest(),
        "inner_runs": [str(directory) for directory in args.fit_runs], "annotated_rows": int(annotated.sum()),
        "decisive_states": decisive.sum(axis=0).tolist(), "oracle_readout": weights.tolist(),
        "weights_by_row": {str(fit_ids[i]): evidence_weights[i].tolist() for i in np.flatnonzero(annotated)},
    }
    write(args.output, output)
    print(f"Wrote weights for {annotated.sum()} annotated training rows, with decisive state counts {output['decisive_states']}")


def make_ensemble(args: argparse.Namespace) -> None:
    assignments = read(args.assignments)["rows"]
    ids = [row["row"] for row in assignments]
    sources = [logits(path) for path in args.logits]
    if any(set(source) != set(ids) for source in sources):
        raise ValueError("All score files must cover the entire outer holdout")
    y = np.array([sources[0][index]["label"] for index in ids])
    if any(not np.array_equal(y, [source[index]["label"] for index in ids]) for source in sources[1:]):
        raise ValueError("Labels disagree between score files")
    scores = np.array([[source[row]["logit"] for source in sources] for row in ids])
    if not np.isfinite(scores).all():
        raise ValueError("Text scores must be finite")
    mask = np.array([row["partition"] == PASS for row in assignments])
    model = LogisticRegression(C=0.5, max_iter=1000).fit(scores[mask], y[mask])
    combined = model.decision_function(scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        import json

        for index, label, value in zip(ids, y, combined, strict=True):
            handle.write(json.dumps({"row": index, "label": int(label), "logit": float(value)}) + "\n")
    write(args.output.with_suffix(".json"), {
        "input_scores": [str(path) for path in args.logits], "assignments": str(args.assignments),
        "scale": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "calibration_rows": int(mask.sum()),
    })
    print(f"Wrote fixed ensemble logits to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    weights = stages.add_parser("weights")
    weights.add_argument("--train", default=Path("data/raw/TOXICN/train.json"), type=Path)
    weights.add_argument("--state-train", default=Path("data/raw/STATE-ToxiCN/train.json"), type=Path)
    weights.add_argument("--inner", type=Path, required=True)
    weights.add_argument("--fit-runs", type=Path, nargs="+", required=True)
    weights.add_argument("--output", type=Path, required=True)
    weights.set_defaults(action=make_weights)
    ensemble = stages.add_parser("ensemble")
    ensemble.add_argument("--assignments", type=Path, default=Path("results/toxicn_context_concepts/assignments.json"))
    ensemble.add_argument("--logits", type=Path, nargs="+", required=True)
    ensemble.add_argument("--output", type=Path, required=True)
    ensemble.set_defaults(action=make_ensemble)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
