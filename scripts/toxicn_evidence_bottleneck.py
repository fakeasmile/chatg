"""Measure discrete evidence concepts against existing STATE annotations on ToxiCN."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss
import torch
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from toxicn_context_concepts import HOLDOUT, PASS, logits, read, write
from toxicn_encoder_baseline import read_examples, select_fold, state_arguments


STATE_NAMES = ("non_hateful_argument", "hateful_argument")


@torch.inference_mode()
def propose_spans(args, texts: list[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "model", local_files_only=True)
    is_span_model = (args.checkpoint / "witness_head.safetensors").is_file()
    if is_span_model:
        from toxicn_witness_model import candidate_spans, decode_spans

        encoder = AutoModel.from_pretrained(args.checkpoint / "model", local_files_only=True, use_safetensors=True)
        weights = args.checkpoint / "witness_head.safetensors"
        channels = 3 * len(STATE_NAMES)
    else:
        classifier = AutoModelForSequenceClassification.from_pretrained(
            args.checkpoint / "model", local_files_only=True, use_safetensors=True,
        )
        encoder = classifier.base_model
        weights = args.checkpoint / "argument_head.safetensors"
        channels = 3
    encoder = encoder.to(device).eval()
    head = nn.Linear(encoder.config.hidden_size, channels).to(device).eval()
    head.load_state_dict(load_file(weights))

    best = np.full((len(texts), len(STATE_NAMES)), -100.0)
    spans = np.full((len(texts), len(STATE_NAMES), 2), -1, dtype=int)
    for start in range(0, len(texts), args.batch_size):
        batch = tokenizer(texts[start:start + args.batch_size], truncation=True, max_length=max_length,
                          padding=True, return_offsets_mapping=True, return_tensors="pt")
        positions = batch.pop("offset_mapping")
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = encoder(**{name: tensor.to(device) for name, tensor in batch.items()})
            logits = head(output.last_hidden_state)
        if is_span_model:
            candidate_scores, intervals, valid = candidate_spans(logits, positions.to(device))
            confidence, selected_spans = decode_spans(candidate_scores, intervals, valid, args.confidence)
            stop = start + len(positions)
            best[start:stop] = confidence.cpu().numpy()
            spans[start:stop] = selected_spans.cpu().numpy()
            continue
        scores = logits.float().log_softmax(dim=-1).cpu().numpy()
        positions = positions.numpy()
        for local, (offsets, values) in enumerate(zip(positions, scores, strict=True)):
            mask = offsets[:, 1] > offsets[:, 0]
            offsets, values = offsets[mask], values[mask, 1:]
            if not len(values):
                continue
            cumulative = np.vstack((np.zeros(len(STATE_NAMES)), np.cumsum(values, axis=0)))
            lengths = [length for length in (2, 4, 8, 16, 32) if length <= len(values)] or [1]
            for length in lengths:
                candidates = (cumulative[length:] - cumulative[:-length]) / length
                for state, index in enumerate(candidates.argmax(axis=0)):
                    row = start + local
                    score = candidates[index, state]
                    if score > best[row, state]:
                        best[row, state] = score
                        spans[row, state] = [offsets[index, 0], offsets[index + length - 1, 1]]
        if start == 0 or (start // args.batch_size + 1) % 20 == 0:
            print(f"Scored {min(start + args.batch_size, len(texts))}/{len(texts)} evidence examples", flush=True)
    return best, spans


def char_iou(span: np.ndarray, gold: list[tuple[int, int]]) -> float:
    left, right = span
    if left < 0 or right <= left:
        return 0.0
    metrics = []
    for a, b in gold:
        overlap = max(0, min(right, b) - max(left, a))
        metrics.append(overlap / (right - left + b - a - overlap))
    return max(metrics, default=0.0)


def pick_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    # Choose the highest cutoff when more than one cutoff attains the same F1.
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    endpoint = np.flatnonzero(np.r_[ordered[1:] < ordered[:-1], True])
    count = np.cumsum(labels[order])[endpoint]
    f1 = 2 * count / (endpoint + 1 + labels.sum())
    return float(ordered[endpoint[int(np.argmax(f1))]])


def calibrate_readout(features: np.ndarray, offset: np.ndarray, labels: np.ndarray) -> np.ndarray:
    def objective(weight):
        score = offset + features @ weight
        loss = (np.logaddexp(0, score) - labels * score).sum() + weight @ weight
        gradient = features.T @ (expit(score) - labels) + 2 * weight
        return loss, gradient

    fit = minimize(objective, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(f"Evidence readout optimization failed: {fit.message}")
    return fit.x


def intervention_ceiling(offset: np.ndarray, weights: np.ndarray, y: np.ndarray) -> dict:
    lower = offset + np.minimum(weights, 0).sum()
    upper = offset + np.maximum(weights, 0).sum()
    current = offset > 0
    correctable = (current != y) & np.where(y == 1, upper > 0, lower <= 0)
    best = np.where(correctable, y, current)
    return {
        "unchangeable_predictions": int(((lower > 0) | (upper <= 0)).sum()),
        "correctable_errors": int(correctable.sum()),
        "optimistic_macro_f1": float(f1_score(y, best, average="macro")),
    }


def evaluate(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    annotations, source_hash = read_examples(args.train)
    checkpoint = read(args.checkpoint / "summary.json")
    manifest = read(args.assignments)
    if source_hash != checkpoint["train_sha256"] or source_hash != manifest["train_sha256"]:
        raise ValueError("The evidence checkpoint and assignments must use the same ToxiCN source")
    rows = manifest["rows"]
    row_ids = [row["row"] for row in rows]
    reference = logits(args.logits)
    labels = np.array([row["toxic"] for row in annotations])
    _, expected = select_fold(labels, checkpoint["fold"], checkpoint["split_seed"])
    if set(row_ids) != set(expected) or set(row_ids) != set(reference) or len(row_ids) != len(expected):
        raise ValueError("The reference model, evidence model, and assignments must use the same held-out fold")
    targets = labels[row_ids]
    if not np.array_equal(targets, [reference[row]["label"] for row in row_ids]):
        raise ValueError("The saved reference labels do not match the dataset")
    text_logits = np.array([reference[row]["logit"] for row in row_ids])
    calibration = np.array([row["partition"] == PASS for row in rows])
    evaluation = np.array([row["partition"] == HOLDOUT for row in rows])
    texts = [annotations[row]["content"] for row in row_ids]

    # Grounder inference uses raw comments only. Annotation spans are consulted after decoding.
    if args.reuse_witnesses is None:
        score, spans = propose_spans(args, texts, checkpoint["max_length"])
    else:
        previous = read(args.reuse_witnesses)
        prior_run = read(args.reuse_witnesses.with_name(args.reuse_witnesses.stem.removesuffix("_witnesses") + ".json"))
        if ([row["row"] for row in previous] != row_ids or Path(prior_run["checkpoint"]).resolve() != args.checkpoint.resolve()
                or prior_run.get("confidence", "joint") != args.confidence):
            raise ValueError("Saved evidence must use the same checkpoint, representation, and rows")
        score = np.array([row["state_scores"] for row in previous])
        spans = np.array([row["predicted_intervals"] for row in previous])
    typed = state_arguments(args.state_train, set(texts))
    covered = np.array([text in typed for text in texts])
    gold = [[interval for interval, kinds in typed.get(text, {}).items() if kinds == {state}]
            for text in texts for state in range(len(STATE_NAMES))]
    state_truth = np.array([bool(item) for item in gold]).reshape(len(rows), len(STATE_NAMES))
    ious = np.array([char_iou(span, expected) for span, expected in zip(spans.reshape(-1, 2), gold, strict=True)])
    ious = ious.reshape(state_truth.shape)
    sel = calibration & covered
    val = evaluation & covered
    grounded_truth = ious >= 0.30
    if not state_truth[sel].any(axis=0).all() or not grounded_truth[sel].any(axis=0).all():
        raise ValueError("The evidence calibration set must include positives for both states")

    state_cutoffs = [pick_threshold(score[sel, k], state_truth[sel, k]) for k in range(len(STATE_NAMES))]
    ground_cutoffs = [pick_threshold(score[sel, k], grounded_truth[sel, k]) for k in range(len(STATE_NAMES))]
    predicted_states = score >= state_cutoffs
    predicted_grounded = score >= ground_cutoffs
    report = {
        "checkpoint": str(args.checkpoint), "text_scores": str(args.logits), "held_out_rows": int(evaluation.sum()),
        "annotated_evaluation_rows": int(val.sum()), "state_thresholds": state_cutoffs,
        "joint_span_thresholds": ground_cutoffs, "confidence": args.confidence, "concept_assessment": {}, "task": {},
    }
    for column, state in enumerate(STATE_NAMES):
        y = state_truth[val, column]
        emitted = predicted_states[val, column]
        strict = predicted_grounded[val, column]
        grounded = grounded_truth[val, column]
        report["concept_assessment"][state] = {
            "prevalence": float(y.mean()),
            "state_ap": float(average_precision_score(y, score[val, column])),
            "state_f1": float(f1_score(y, emitted, zero_division=0)),
            "state_emissions": int(emitted.sum()),
            "state_and_location_matches": int((emitted & grounded).sum()),
            "joint_threshold_emissions": int(strict.sum()),
            "joint_threshold_matches": int((strict & grounded).sum()),
            "mean_iou_given_true_state": float(ious[val, column][y].mean()),
        }

    if args.fixed_offset:
        offset = text_logits
    else:
        text = np.clip(text_logits, -6, 6)[:, None]
        calibrator = LogisticRegression(C=0.5, max_iter=1000).fit(text[calibration], targets[calibration])
        offset = calibrator.decision_function(text)
    report["input_logits_are_calibrated"] = args.fixed_offset
    baseline = offset > 0

    def describe(score, weights=None):
        prediction = score > 0
        return {
            "macro_f1": float(f1_score(targets[evaluation], prediction[evaluation], average="macro")),
            "macro_f1_annotated_rows": float(f1_score(targets[val], prediction[val], average="macro")),
            "log_loss": float(log_loss(targets[evaluation], expit(score[evaluation]))),
            "corrections": int((evaluation & (baseline != targets) & (prediction == targets)).sum()),
            "new_errors": int((evaluation & (baseline == targets) & (prediction != targets)).sum()),
            "weights": weights.tolist() if weights is not None else None,
        }

    report["task"]["fixed_text"] = describe(offset)
    report["task"]["raw_text"] = describe(text_logits)
    for name, values in (("predicted_states", predicted_states), ("grounded_states", predicted_grounded),
                         ("annotator_states", state_truth), ("annotation_coverage", covered[:, None])):
        values = values.astype(float)
        weight = calibrate_readout(values[calibration], offset[calibration], targets[calibration])
        correction = values @ weight
        hybrid = offset + correction
        report["task"][name] = describe(hybrid, weight)
        if name in {"predicted_states", "grounded_states"}:
            concept_model = LogisticRegression(C=0.5, max_iter=1000).fit(values[calibration], targets[calibration])
            report["task"][name]["concept_only_macro_f1"] = float(f1_score(
                targets[evaluation], concept_model.predict(values[evaluation]), average="macro"))
            report["task"][name]["all_interventions_ceiling"] = intervention_ceiling(
                offset[evaluation], weight, targets[evaluation],
            )
            report["task"][name]["concept_removal_flips"] = {
                state: int((evaluation & ((hybrid > 0) != (hybrid - values[:, k] * weight[k] > 0))).sum())
                for k, state in enumerate(STATE_NAMES)
            }
    report["evaluation_state_combinations"] = dict(Counter(
        f"label={label}/non_hate={int(bit[0])}/hate={int(bit[1])}"
        for label, bit in zip(targets[val], state_truth[val], strict=True)
    ))
    write(args.output, report)
    write(args.output.with_name(args.output.stem + "_witnesses.json"), [
        {"row": row_id, "partition": rows[i]["partition"], "state_scores": score[i].tolist(),
         "predicted_intervals": spans[i].tolist(), "observed_annotations": bool(covered[i]),
         "concept_states": predicted_states[i].tolist(), "joint_states": predicted_grounded[i].tolist(),
         "gold_span_iou": ious[i].tolist()}
        for i, row_id in enumerate(row_ids)
    ])
    print(f"Saved {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=Path("data/raw/TOXICN/train.json"), type=Path)
    parser.add_argument("--state-train", default=Path("data/raw/STATE-ToxiCN/train.json"), type=Path)
    parser.add_argument("--assignments", default=Path("results/toxicn_context_concepts/assignments.json"), type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-witnesses", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--confidence", choices=["joint", "presence"], default="joint")
    parser.add_argument("--fixed-offset", action="store_true", help="Use externally calibrated text log odds as-is")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("threads and batch-size must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
