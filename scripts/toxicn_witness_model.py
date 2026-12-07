"""Fit a typed span model with an explicit no-evidence candidate for each state."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from toxicn_context_concepts import read, write
from toxicn_encoder_baseline import read_examples, select_fold, state_arguments


WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
STATES = 2
MASKED_SCORE = -10000.0


def candidate_spans(atom_logits: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
    inside, start, end = atom_logits.float().reshape(*atom_logits.shape[:2], 3, STATES).unbind(dim=2)
    tokens = offsets[..., 1] > offsets[..., 0]
    running = torch.nn.functional.pad(inside.cumsum(dim=1), (0, 0, 1, 0))
    count = torch.nn.functional.pad(tokens.long().cumsum(dim=1), (1, 0))
    scores, bounds, masks = [], [], []
    for width in WIDTHS:
        if width > offsets.shape[1]:
            break
        left = offsets[:, :offsets.shape[1] - width + 1, 0]
        right = offsets[:, width - 1:, 1]
        average = (running[:, width:] - running[:, :-width]) / width
        scores.append(average + (start[:, :left.shape[1]] + end[:, width - 1:]) / 2)
        bounds.append(torch.stack((left, right), dim=-1))
        masks.append(count[:, width:] - count[:, :-width] == width)
    valid = torch.cat(masks, dim=1)
    score = torch.cat(scores, dim=1).transpose(1, 2)
    score = score - valid.sum(dim=1).clamp_min(1).log()[:, None, None]
    return score.masked_fill(~valid[:, None, :], MASKED_SCORE), torch.cat(bounds, dim=1), valid


def interval_iou(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    overlap = (torch.minimum(left[..., 1], right[..., 1]) - torch.maximum(left[..., 0], right[..., 0])).clamp_min(0)
    union = (left[..., 1] - left[..., 0]) + (right[..., 1] - right[..., 0]) - overlap
    return overlap.float() / union.clamp_min(1)


def evidence_loss(scores: torch.Tensor, bounds: torch.Tensor, valid: torch.Tensor,
                  annotations: torch.Tensor, existence_only: bool,
                  weights: torch.Tensor | None = None) -> torch.Tensor:
    present = annotations[..., 0] >= 0
    observed = present.any(dim=-1)
    all_mass = scores.logsumexp(dim=-1)
    denominator = torch.nn.functional.softplus(all_mass)
    if existence_only:
        losses = denominator - torch.where(observed, all_mass, 0)
        return losses.mean() if weights is None else (losses * weights).sum() / weights.sum()
    eligible = interval_iou(bounds[:, None, :, None], annotations[:, :, None]) >= 0.5
    matching = (eligible & present[:, :, None]).any(dim=-1) & valid[:, None]
    matched_mass = scores.masked_fill(~matching, MASKED_SCORE).logsumexp(dim=-1)
    supervised = ~observed | matching.any(dim=-1)
    error = denominator - torch.where(observed, matched_mass, 0)
    if weights is not None:
        observed_weights = weights.masked_fill(~supervised, 0)
        return (error * observed_weights).sum() / observed_weights.sum().clamp_min(1)
    return error.masked_fill(~supervised, 0).sum() / supervised.sum().clamp_min(1)


def decode_spans(scores: torch.Tensor, bounds: torch.Tensor, valid: torch.Tensor,
                 confidence: str) -> tuple[torch.Tensor, torch.Tensor]:
    index = scores.argmax(dim=-1)
    best = bounds.gather(1, index[..., None].expand(-1, -1, 2))
    all_mass = scores.logsumexp(dim=-1)
    denominator = torch.nn.functional.softplus(all_mass)
    if confidence == "presence":
        log_confidence = all_mass - denominator
    else:
        overlap = interval_iou(bounds[:, None], best[:, :, None])
        verified = (overlap >= 0.30) & valid[:, None]
        local_mass = scores.masked_fill(~verified, MASKED_SCORE).logsumexp(dim=-1)
        log_confidence = local_mass - denominator
    no_span = ~valid.any(dim=-1)
    return log_confidence.masked_fill(no_span[:, None], MASKED_SCORE), best.masked_fill(no_span[:, None, None], -1)


def fit(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    examples, source_hash = read_examples(args.train)
    labels = np.array([row["toxic"] for row in examples])
    fit_ids, held_out = select_fold(labels, args.fold, args.split_seed)
    training_texts = {examples[index]["content"] for index in fit_ids}
    source = state_arguments(args.state_train, training_texts)
    weights_by_row = None
    if args.decision_weights is not None:
        payload = read(args.decision_weights)
        annotation_hash = sha256(args.state_train.read_bytes()).hexdigest()
        if (payload["train_sha256"], payload["fold"], payload["split_seed"], payload["state_source_sha256"]) != (
                source_hash, args.fold, args.split_seed, annotation_hash):
            raise ValueError("Evidence weights do not match the source annotations and training fold")
        weights_by_row = payload["weights_by_row"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    documents = []
    for index in fit_ids:
        text = examples[index]["content"]
        annotations = [[span for span, kind in source.get(text, {}).items() if kind == {state}]
                       for state in range(STATES)]
        if any(annotations):
            weights = None if weights_by_row is None else weights_by_row[str(index)]
            if weights is not None and (len(weights) != STATES or not np.isfinite(weights).all() or min(weights) <= 0):
                raise ValueError(f"Invalid per-state weights for training row {index}")
            documents.append((text, annotations, weights))
    if not documents or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires aligned concept annotations and a CUDA device with bfloat16 support")
    args.output.mkdir(parents=True, exist_ok=False)

    def collate(batch):
        texts, annotations, weights = zip(*batch, strict=True)
        tokens = tokenizer(list(texts), padding=True, truncation=True, max_length=args.max_length,
                           pad_to_multiple_of=8, return_offsets_mapping=True, return_tensors="pt")
        count = max(len(intervals) for document in annotations for intervals in document)
        gold = torch.full((len(texts), STATES, count, 2), -1, dtype=torch.long)
        for row, document in enumerate(annotations):
            for sign, spans in enumerate(document):
                if spans:
                    gold[row, sign, :len(spans)] = torch.tensor(spans)
        return tokens, gold, None if weights_by_row is None else torch.tensor(weights, dtype=torch.float32)

    loader = DataLoader(documents, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    encoder = AutoModel.from_pretrained(args.model_path, local_files_only=True, use_safetensors=True).to(device)
    head = nn.Linear(encoder.config.hidden_size, 3 * STATES).to(device)
    parameters = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW([{"params": encoder.parameters(), "lr": 2e-5},
                                   {"params": head.parameters(), "lr": 2e-4}], fused=True)
    steps = args.epochs * len(loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, round(0.06 * steps)),
                                               num_training_steps=steps)
    print(f"Training on {len(documents)} state-annotated rows with {len(held_out)} held-out ToxiCN rows", flush=True)
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        head.train()
        loss_sum = torch.zeros((), device=device)
        for step, (tokens, gold, weights) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            offsets = tokens.pop("offset_mapping").to(device)
            tokens = {name: value.to(device) for name, value in tokens.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = encoder(**tokens).last_hidden_state
                atomic = head(hidden)
            scores, spans, valid = candidate_spans(atomic, offsets)
            loss = evidence_loss(scores, spans, valid, gold.to(device), args.existence_only,
                                 None if weights is None else weights.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach()
            if step % 50 == 0 or step == len(loader):
                print(f"Epoch {epoch} {step}/{len(loader)}, loss {loss_sum.item() / step:.4f}", flush=True)

    encoder.save_pretrained(args.output / "model", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "model")
    save_file({name: value.detach().cpu() for name, value in head.state_dict().items()}, args.output / "witness_head.safetensors")
    write(args.output / "summary.json", {
        "train_sha256": source_hash, "model_path": str(args.model_path), "fold": args.fold, "split_seed": args.split_seed,
        "training_rows": len(documents), "seed": args.seed, "max_length": args.max_length,
        "epochs": args.epochs, "batch_size": args.batch_size, "existence_only": args.existence_only,
        "decision_weights": str(args.decision_weights) if args.decision_weights is not None else None,
        "state_source": str(args.state_train), "elapsed_seconds": time.monotonic() - start,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    parser.add_argument("--state-train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--split-seed", type=int, default=20261206)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--existence-only", action="store_true")
    parser.add_argument("--decision-weights", type=Path)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.max_length < 8 or args.max_length % 8:
        parser.error("Batch size and epochs must be positive, and max length a positive multiple of 8")
    fit(args)


if __name__ == "__main__":
    main()
