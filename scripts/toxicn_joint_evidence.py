"""Decode joint evidence states without assuming that uncertain bindings are independent concepts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from toxicn_context_concepts import read, write
from toxicn_evidence_bottleneck import calibrate_readout, char_iou, pick_threshold
from toxicn_encoder_baseline import state_arguments
from toxicn_role_diagnostics import fixed_study


def possible_states(lower, remaining, cutoffs, *, couple=True):
    """Each binding completion distributes one conserved mass across two mutually exclusive states."""
    # u is the contribution of omitted targets to the positive evidence state.
    negative_edge = remaining - (cutoffs[0] - lower[0])
    positive_edge = cutoffs[1] - lower[1]
    neither = negative_edge < remaining and positive_edge > 0.0
    both = negative_edge >= 0.0 and positive_edge <= remaining
    if couple:
        neither = neither and positive_edge > negative_edge
        both = max(0.0, positive_edge) <= min(remaining, negative_edge)
    feasible = (neither, negative_edge >= 0.0 and positive_edge > 0.0,
                negative_edge < remaining and positive_edge <= remaining, both)
    return {code for code, attainable in enumerate(feasible) if attainable}


def document_states(arguments):
    states = {0}
    for options in arguments:
        states = {document | argument for document in states for argument in options}
    return states


def contribution(candidate, cap):
    kept = candidate["targets"][:cap]
    p = np.array([target["binding_probability"] for target in kept])
    q = expit([target["state_logit"] for target in kept])
    validity = candidate["validity"]
    return validity * np.array([p @ (1 - q), p @ q]), validity * max(0.0, 1.0 - p.sum())


def ground_thresholds(items, calibration, truth, texts, annotations):
    score = np.full((len(items), 2), -1.0)
    match = np.zeros((len(items), 2), dtype=bool)
    observed = np.array([text in annotations for text in texts])
    for i, item in enumerate(items):
        if not item["candidates"]:
            continue
        candidates = item["candidates"]
        scores = np.array([contribution(candidate, 12)[0] for candidate in candidates])
        index = scores.argmax(axis=0)
        score[i] = scores[index, [0, 1]]
        by_interval = annotations.get(texts[i], {})
        for state in range(2):
            gold = [span for span, kinds in by_interval.items() if kinds == {state}]
            match[i, state] = bool(truth[i, state] and char_iou(candidates[index[state]]["arg"], gold) >= 0.50)
    selected = calibration & observed
    return np.array([pick_threshold(score[selected, state], match[selected, state]) for state in range(2)])


def export_candidates(args):
    from safetensors.torch import load_file
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer

    from toxicn_encoder_baseline import read_examples
    from toxicn_role_bottleneck import CANDIDATE_TARGETS, RoleBottleneck, UNRESOLVED, candidate_batch, packed_spans
    from toxicn_span_verifier import proposals

    rows = read(args.assignments)
    examples, checksum = read_examples(args.train)
    checkpoint = read(args.checkpoint / "summary.json")
    if checkpoint["train_sha256"] != checksum or rows["train_sha256"] != checksum:
        raise ValueError("The proposal model and partition must match the ToxiCN training file")
    held = [item["row"] for item in rows["rows"]]
    source = [examples[row]["content"] for row in held]
    device = torch.device("cuda")
    candidates = proposals(Path(checkpoint["proposal_model"]), source, device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "model", local_files_only=True)
    encoder = AutoModel.from_pretrained(args.checkpoint / "model", local_files_only=True, use_safetensors=True)
    model = RoleBottleneck(encoder)
    missing, unexpected = model.load_state_dict(load_file(args.checkpoint / "role_readout.safetensors"), strict=False)
    if unexpected or any(not name.startswith("encoder.") for name in missing):
        raise ValueError("Checkpoint does not match the role reader")
    model.to(device).eval()
    records = [(original, [(arg, UNRESOLVED, -100, -100) for arg in spans])
               for original, spans in zip(source, candidates, strict=True)]
    loader = DataLoader(records, batch_size=16, collate_fn=lambda batch: candidate_batch(batch, tokenizer))
    output = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for inputs, offsets, args_spans, *unused in loader:
            offsets, args_spans = offsets.to(device), args_spans.to(device)
            dense, argument, observed, arg_logit = model.encode(inputs.to(device), offsets, args_spans)
            binding, grid, _ = model.binding(dense, argument, offsets)
            p, index = binding.softmax(dim=-1).topk(min(CANDIDATE_TARGETS, binding.shape[-1]), dim=-1)
            spans = grid[torch.arange(len(dense), device=device)[:, None, None], index]
            target, _ = packed_spans(dense, offsets, spans)
            target = torch.where(spans[..., :1] == -1, dense[:, None, None, 0], target)
            state = model.state(argument[:, :, None].expand_as(target), target)
            absent = model.state(argument, torch.zeros_like(argument))
            batch_items = [value.cpu().tolist() for value in
                           (args_spans, observed, arg_logit.sigmoid(), absent, spans, p, state)]
            for doc in zip(*batch_items, strict=True):
                output.append([
                    {"arg": a, "validity": v, "argument_logit": logit, "targets": [
                        {"target": t, "binding_probability": probability, "state_logit": s}
                        for t, probability, s in zip(target_spans, probs, verdict, strict=True) if probability > 0.0
                    ]} for a, seen, v, logit, target_spans, probs, verdict in zip(*doc, strict=True) if seen
                ])
    write(args.output, {"train_sha256": checksum, "checkpoint": str(args.checkpoint), "rows": [
        {"row": row, "candidates": candidates} for row, candidates in zip(held, output, strict=True)
    ]})
    print(f"Exported fixed argument and target candidates for {len(held)} comments to {args.output}")


def assess_readout(items, cal, labels, offset, repairs, cutoffs, weights, cap, *, concept_only=True):
    baseline = offset > 0
    codes = np.array([[int(bool(code & bit)) for bit in (1, 2)] for code in range(4)])
    logit_by_state = offset[:, None] + codes @ weights
    constrained, naive = [], []
    for row in items:
        completed = [contribution(candidate, cap) for candidate in row["candidates"]]
        constrained.append(document_states(possible_states(lower, rest, cutoffs) for lower, rest in completed))
        naive.append(document_states(possible_states(lower, rest, cutoffs, couple=False) for lower, rest in completed))
    if any(not exact <= outer for exact, outer in zip(constrained, naive, strict=True)):
        raise RuntimeError("Independent relaxation failed to include a coupled completion")
    sign_options = [set(logit_by_state[i, sorted(states)] > 0) for i, states in enumerate(constrained)]
    naive_options = [set(logit_by_state[i, sorted(states)] > 0) for i, states in enumerate(naive)]
    prediction = np.array([next(iter(signs)) if len(signs) == 1 else b
                           for signs, b in zip(sign_options, baseline, strict=True)])
    is_clear = np.array([len(signs) == 1 for signs in sign_options])
    changed_by_edit = {}
    for state, bit in enumerate((1, 2)):
        edited = [{code & ~bit for code in states} for states in constrained]
        edit_sign = [set(logit_by_state[i, sorted(states)] > 0) for i, states in enumerate(edited)]
        edited_pred = np.array([next(iter(signs)) if len(signs) == 1 else b
                                for signs, b in zip(edit_sign, baseline, strict=True)])
        changed_by_edit[str(state)] = int((~cal & (edited_pred != prediction)).sum())
    report = {
        "holdout_macro_f1": float(f1_score(labels[~cal], prediction[~cal], average="macro")),
        "fixed_text_macro_f1": float(f1_score(labels[~cal], baseline[~cal], average="macro")),
        "decision_fixed_over_all_completions": int((~cal & is_clear).sum()),
        "coupling_excludes_at_least_one_document_state": sum(
            1 for i, (c, n) in enumerate(zip(constrained, naive, strict=True)) if not cal[i] and len(c) < len(n)),
        "decision_fixed_by_coupling_only": sum(
            1 for i, (exact, outer) in enumerate(zip(sign_options, naive_options, strict=True))
            if not cal[i] and len(exact) == 1 and len(outer) > 1),
        "errors_corrected": int((~cal & (baseline != labels) & (prediction == labels)).sum()),
        "new_errors": int((~cal & (baseline == labels) & (prediction != labels)).sum()),
        "predictions_changed_by_removing_concept": changed_by_edit,
        "oracle_repairs_recovered": sum(1 for i, item in enumerate(items)
                                        if item["row"] in repairs and prediction[i] == repairs[item["row"]]),
    }
    if concept_only:
        definitely = np.array([[all(bool(code & bit) for code in states) for bit in (1, 2)] for states in constrained])
        pure = LogisticRegression(C=0.5, max_iter=1000).fit(definitely[cal], labels[cal]).predict(definitely[~cal])
        report["definite_concepts_only_macro_f1"] = float(f1_score(labels[~cal], pure, average="macro"))
    return report


def evaluate(args):
    examples, rows, parts, labels, offset, truth, repairs = fixed_study(args.train, args.state_train, args.assignments, args.offsets)
    items = read(args.candidates)["rows"]
    if [item["row"] for item in items] != rows:
        raise ValueError("Candidates are not aligned to the frozen partition")
    texts = [examples[row]["content"] for row in rows]
    annotations = state_arguments(args.state_train, set(texts))
    cal = np.array([parts[row] == "calibration" for row in rows])
    weights = calibrate_readout(truth[cal], offset[cal], labels[cal])
    cutoffs = ground_thresholds(items, cal, truth, texts, annotations)
    summary = {"grounded_cutoffs": cutoffs.tolist(), "fixed_annotator_calibrated_weights": weights.tolist(),
               "budget_modes": {str(cap): assess_readout(items, cal, labels, offset, repairs, cutoffs, weights, cap)
                                for cap in (1, 4, 12)}}
    write(args.output, summary)
    print(f"Saved joint evidence comparison to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    parser.add_argument("--state-train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    parser.add_argument("--assignments", type=Path, default=Path("results/toxicn_context_concepts/assignments.json"))
    parser.add_argument("--offsets", type=Path, default=Path("results/toxicn_decision_grounding/text_ensemble.jsonl"))
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("export")
    prepare.add_argument("--checkpoint", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(run=export_candidates)
    assess = modes.add_parser("evaluate")
    assess.add_argument("--candidates", type=Path, required=True)
    assess.add_argument("--output", type=Path, required=True)
    assess.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
