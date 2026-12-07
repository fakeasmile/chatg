"""Compare role readers on the same annotated arguments and fixed ToxiCN offset."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from toxicn_context_concepts import logits, read, write
from toxicn_encoder_baseline import read_examples, state_arguments
from toxicn_evidence_bottleneck import calibrate_readout
from toxicn_role_bottleneck import annotated_pairs


def fixed_study(train, state_train, assignments, offsets):
    examples, digest = read_examples(train)
    split = read(assignments)
    if split["train_sha256"] != digest:
        raise ValueError("Partition does not match the ToxiCN training file")
    reference = logits(offsets)
    rows = [item["row"] for item in split["rows"]]
    parts = {item["row"]: item["partition"] for item in split["rows"]}
    if set(rows) != set(reference) or len(rows) != len(parts):
        raise ValueError("Offsets and partition must describe the same rows exactly once")
    labels = np.array([examples[row]["toxic"] for row in rows])
    if not np.array_equal(labels, [reference[row]["label"] for row in rows]):
        raise ValueError("Offsets do not match training labels")
    score = np.array([reference[row]["logit"] for row in rows])
    cal = np.array([parts[row] == "calibration" for row in rows])
    annotation = state_arguments(state_train, {examples[row]["content"] for row in rows})
    truth = np.array([[any(kinds == {state} for kinds in annotation.get(examples[row]["content"], {}).values())
                       for state in (0, 1)] for row in rows], dtype=float)
    weights = calibrate_readout(truth[cal], score[cal], labels[cal])
    base = score > 0
    human_prediction = score + truth @ weights > 0
    repairs = {row: int(labels[i]) for i, row in enumerate(rows)
               if not cal[i] and base[i] != labels[i] and human_prediction[i] == labels[i]}
    return examples, rows, parts, labels, score, truth, repairs


def paired_report(pairs, parts, repairs):
    row_ids = np.array([row for row, _ in pairs])
    labels = np.array([item["label"] for _, item in pairs])
    cal = np.array([parts[row] == "calibration" for row in row_ids])
    arg = np.array([item["argument_logit"] for _, item in pairs])
    bound = np.array([item["bound_logit"] for _, item in pairs])
    if not (np.isfinite(arg).all() and np.isfinite(bound).all()):
        raise ValueError("Non-finite role scores")
    modes = {"argument": arg[:, None], "bound": bound[:, None], "incremental_binding": np.column_stack((arg, bound - arg))}
    unique_cal, cal_groups, cal_counts = np.unique(row_ids[cal], return_inverse=True, return_counts=True)
    cal_weights = 1.0 / cal_counts[cal_groups]
    unique_eval, eval_groups, eval_counts = np.unique(row_ids[~cal], return_inverse=True, return_counts=True)
    readable_repairs = {int(row) for row in unique_eval if row in repairs
                        and np.any(labels[row_ids == row] == repairs[row])}
    models, differences, decided = {}, {}, {}
    for name, values in modes.items():
        fit = LogisticRegression(C=0.5, max_iter=1000).fit(values[cal], labels[cal], sample_weight=cal_weights)
        scored = fit.decision_function(values[~cal])
        expected = labels[~cal]
        loss = np.logaddexp(0.0, scored) - expected * scored
        doc_loss = np.bincount(eval_groups, weights=loss) / eval_counts
        predictions = scored > 0
        models[name] = {
            "macro_f1": float(f1_score(expected, predictions, average="macro")),
            "auroc": float(roc_auc_score(expected, scored)),
            "mean_document_log_loss": float(doc_loss.mean()),
            "correct_repair_documents_with_matching_gold_state": sum(
                bool(np.any((expected[row_ids[~cal] == row] == repairs[row])
                            & (predictions[row_ids[~cal] == row] == repairs[row]))) for row in readable_repairs
            ),
            "coefficients": fit.coef_[0].tolist(), "intercept": float(fit.intercept_[0]),
        }
        differences[name] = doc_loss
        decided[name] = predictions
    baseline = differences["argument"]
    rng = np.random.default_rng(20261207)
    bootstrap = rng.integers(len(baseline), size=(5000, len(baseline)))
    for name, d in differences.items():
        delta = d - baseline
        models[name]["paired_log_loss_delta_from_argument"] = float(delta.mean())
        models[name]["paired_document_bootstrap_95_ci"] = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
        models[name]["changed_pair_predictions"] = int((decided[name] != decided["argument"]).sum())
    return {"calibration_pairs": int(cal.sum()), "calibration_documents": len(unique_cal),
            "evaluation_pairs": int((~cal).sum()), "evaluation_documents": len(unique_eval),
            "manual_concept_repairs": len(repairs), "readable_repair_documents": len(readable_repairs), "models": models}


def observed_binding(groups):
    doc_counts = defaultdict(int)
    for pairs in groups.values():
        by_argument = defaultdict(lambda: defaultdict(set))
        for argument, target, state in pairs:
            if target[0] >= 0:
                by_argument[argument][target].add(state)
        has_multiple = has_opposite = has_conflict = False
        for targets in by_argument.values():
            has_multiple |= len(targets) > 1
            has_opposite |= {0} in targets.values() and {1} in targets.values()
            has_conflict |= {0, 1} in targets.values()
        doc_counts["documents"] += 1
        doc_counts["documents_with_exact_target"] += bool(by_argument)
        doc_counts["same_argument_distinct_exact_targets"] += has_multiple
        doc_counts["same_argument_opposite_states_by_target"] += has_opposite
        doc_counts["same_exact_pair_conflicting_annotation"] += has_conflict
    return dict(doc_counts)


def macro_f1_from_confusion(tn, fp, fn, tp):
    return tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)


def repair_budget(labels, score, target=0.84):
    positive = score > 0
    tn, fp = np.bincount(positive[labels == 0].astype(int), minlength=2).tolist()
    fn, tp = np.bincount(positive[labels == 1].astype(int), minlength=2).tolist()
    needed = {}
    for harms in (0, 2, 5, 10):
        outcomes = []
        for false_alarms in range(harms + 1):
            missed = harms - false_alarms
            if false_alarms > tn or missed > tp:
                continue
            for corrected_fp in range(fp + 1):
                for corrected_fn in range(fn + 1):
                    result = macro_f1_from_confusion(tn + corrected_fp - false_alarms, fp - corrected_fp + false_alarms,
                                                     fn - corrected_fn + missed, tp + corrected_fn - missed)
                    if result >= target:
                        outcomes.append(corrected_fp + corrected_fn)
                        break  # Correcting an additional missed positive increases both class F1 scores.
        needed[str(harms)] = min(outcomes, default=None)
    return {"comparison_target": target, "baseline_macro_f1": macro_f1_from_confusion(tn, fp, fn, tp),
            "baseline_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "minimum_hypothetical_repairs_by_number_of_new_errors": needed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    parser.add_argument("--state-train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    parser.add_argument("--assignments", type=Path, default=Path("results/toxicn_context_concepts/assignments.json"))
    parser.add_argument("--offsets", type=Path, default=Path("results/toxicn_decision_grounding/text_ensemble.jsonl"))
    parser.add_argument("--gold-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples, rows, parts, labels, score, _, repairs = fixed_study(args.train, args.state_train, args.assignments, args.offsets)
    source = read(args.gold_scores)
    pairs = [(item["row"], pair) for item in source for pair in item["pairs"]]
    report = paired_report(pairs, parts, repairs)
    texts = {examples[row]["content"] for row in rows if parts[row] == "evaluation"}
    report["observed_evaluation_bindings"] = observed_binding(annotated_pairs(args.state_train, texts))
    evaluation = np.array([parts[row] == "evaluation" for row in rows])
    report["evaluation_repair_budget"] = repair_budget(labels[evaluation], score[evaluation])
    write(args.output, report)
    print(f"Saved calibrated matched-argument comparison to {args.output}")


if __name__ == "__main__":
    main()
