"""Rerank typed evidence using matched and mismatched spans from the same comment."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from toxicn_context_concepts import read, write
from toxicn_encoder_baseline import read_examples, select_fold, state_arguments
from toxicn_witness_model import candidate_spans


@torch.inference_mode()
def proposals(checkpoint: Path, documents: list[str], device: torch.device) -> list[list[tuple[int, int]]]:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / "model", local_files_only=True)
    encoder = AutoModel.from_pretrained(checkpoint / "model", local_files_only=True, use_safetensors=True).to(device).eval()
    head = nn.Linear(encoder.config.hidden_size, 6).to(device).eval()
    head.load_state_dict(load_file(checkpoint / "witness_head.safetensors"))
    results = []
    for start in range(0, len(documents), 32):
        inputs = tokenizer(documents[start:start + 32], truncation=True, max_length=128, padding=True,
                           return_offsets_mapping=True, return_tensors="pt").to(device)
        offsets = inputs.pop("offset_mapping")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            atoms = head(encoder(**inputs).last_hidden_state)
        score, bounds, valid = candidate_spans(atoms, offsets)
        ranked = score.argsort(dim=-1, descending=True).cpu().numpy()
        for types, supported, positions in zip(ranked, valid.cpu().numpy(), bounds.cpu().numpy(), strict=True):
            pooled = set()
            for order in types:
                accepted = []
                for index in order:
                    if not supported[index]:
                        break
                    span = tuple(map(int, positions[index]))
                    if any(overlap(span, other) >= 0.40 for other in accepted):
                        continue
                    accepted.append(span)
                    if len(accepted) == 5:
                        break
                pooled.update(accepted)
            results.append(sorted(pooled))
    return results


def overlap(span: tuple[int, int], other: tuple[int, int]) -> float:
    overlap_length = max(0, min(span[1], other[1]) - max(span[0], other[0]))
    return overlap_length / (span[1] - span[0] + other[1] - other[0] - overlap_length)


def candidate_target(span: tuple[int, int], aligned: dict) -> int:
    states = {next(iter(signs)) + 1 for gold, signs in aligned.items() if len(signs) == 1 and overlap(span, gold) >= 0.50}
    if len(states) == 1:
        return states.pop()
    if aligned and max(overlap(span, gold) for gold in aligned) <= 0.20:
        return 0
    return -100


class SpanVerifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Dropout(0.15), nn.Linear(width, 3))

    def forward(self, tokens, spans, offsets):
        hidden = self.encoder(**tokens).last_hidden_state
        left, right = spans.unbind(-1)
        starts, ends = offsets.unbind(-1)
        region = ((left[:, :, None] < ends[:, None]) & (starts[:, None] < right[:, :, None])
                  & (ends[:, None] > starts[:, None]) & (left[:, :, None] >= 0))
        length = region.sum(dim=-1)
        first = region.long().argmax(dim=-1)
        last = region.shape[-1] - 1 - region.flip(dims=[-1]).long().argmax(dim=-1)
        index = torch.arange(len(hidden), device=hidden.device)[:, None]
        average = torch.bmm(region.to(hidden.dtype), hidden) / length.clamp_min(1).unsqueeze(-1)
        return self.head(torch.cat((hidden[index, first], average, hidden[index, last]), dim=-1)).float(), length > 0


def contrastive_loss(scores: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    targets = targets.masked_fill(~valid, -100)
    supported = targets > 0
    rejected = targets == 0
    element = F.cross_entropy(scores.transpose(1, 2), targets, reduction="none", ignore_index=-100)
    positive_weight = supported / supported.sum(dim=1, keepdim=True).clamp_min(1)
    negative_weight = rejected / rejected.sum(dim=1, keepdim=True).clamp_min(1)
    confidence = scores[..., 1:] - scores[..., :1]
    typed_positive = targets[..., None] == torch.arange(1, 3, device=targets.device)
    typed_negative = (targets[..., None] >= 0) & ~typed_positive
    pairs = typed_positive[:, :, None, :] & typed_negative[:, None, :, :]
    relative = F.softplus(confidence[:, None, :, :] - confidence[:, :, None, :])
    supervised = (element * (positive_weight + negative_weight)).sum(dim=-1)
    ranking = (relative * pairs).sum((1, 2, 3)) / pairs.sum((1, 2, 3)).clamp_min(1)
    return 0.5 * supervised.mean() + 0.5 * ranking.mean()


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The verifier requires a CUDA device with bfloat16 support")
    device = torch.device("cuda")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    data, source = read_examples(args.train)
    proposal_model = read(args.proposal / "summary.json")
    assignment = read(args.assignments)
    if proposal_model["train_sha256"] != source or assignment["train_sha256"] != source:
        raise ValueError("The proposal checkpoint and partitions must match the ToxiCN source")
    labels = np.array([row["toxic"] for row in data])
    fit_ids, val_ids = select_fold(labels, proposal_model["fold"], proposal_model["split_seed"])
    held = [row["row"] for row in assignment["rows"]]
    held_ids = set(held)
    if held_ids != set(val_ids) or len(held) != len(val_ids):
        raise ValueError("The held-out rows do not match the proposal model split")
    annotation = state_arguments(args.state_train, {data[index]["content"] for index in fit_ids})
    fit = [int(index) for index in fit_ids if data[index]["content"] in annotation]
    args.output.mkdir(parents=True, exist_ok=False)
    time_start = time.monotonic()
    print(f"Proposing literal spans on {len(fit)} annotated training rows and {len(held)} held-out rows", flush=True)
    all_ids = fit + held
    raw_proposals = proposals(args.proposal, [data[index]["content"] for index in all_ids], device)
    fit_data, predict_data = [], []
    for index, options in zip(all_ids, raw_proposals, strict=True):
        content = data[index]["content"]
        if index in held_ids:
            predict_data.append((content, options, None))
        else:
            reference = annotation[content]
            candidates = sorted(set(options).union(reference))
            fit_data.append((content, candidates, [candidate_target(span, reference) for span in candidates]))

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)

    def collate(batch):
        texts, candidates, expected = zip(*batch, strict=True)
        inputs = tokenizer(list(texts), padding=True, truncation=True, max_length=128, pad_to_multiple_of=8,
                           return_offsets_mapping=True, return_tensors="pt")
        positions = inputs.pop("offset_mapping")
        width = max(1, max(map(len, candidates)))
        intervals = torch.full((len(texts), width, 2), -1, dtype=torch.long)
        target = torch.full((len(texts), width), -100, dtype=torch.long)
        cutoff = positions[:, :, 1].amax(dim=1)
        for row, spans in enumerate(candidates):
            if spans:
                intervals[row, :len(spans)] = torch.tensor(spans)
                if expected[row] is not None:
                    target[row, :len(spans)] = torch.tensor(expected[row])
        intervals.masked_fill_((intervals[:, :, 1] > cutoff[:, None])[..., None], -1)
        return inputs, intervals, positions, target

    train = DataLoader(fit_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                       generator=torch.Generator().manual_seed(args.seed))
    test = DataLoader(predict_data, batch_size=args.batch_size, collate_fn=collate)
    encoder = AutoModel.from_pretrained(args.model_path, local_files_only=True, use_safetensors=True)
    model = SpanVerifier(encoder).to(device)
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 2e-5},
                                   {"params": model.head.parameters(), "lr": 2e-4}], fused=True)
    total = args.epochs * len(train)
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.06 * total)), total)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = torch.zeros((), device=device)
        for step, (tokens, spans, offsets, gold) in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score, seen = model(tokens.to(device), spans.to(device), offsets.to(device))
                loss = contrastive_loss(score, gold.to(device), seen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            running += loss.detach()
            if step % 50 == 0 or step == len(train):
                print(f"Verifier epoch {epoch} batch {step}/{len(train)} loss {running.item() / step:.4f}", flush=True)

    model.eval()
    unmatched = []
    with torch.inference_mode():
        for tokens, spans, offsets, _ in test:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, valid = model(tokens.to(device), spans.to(device), offsets.to(device))
            scores = scores.log_softmax(dim=-1)[..., 1:].masked_fill(~valid[..., None], -100.0)
            best, idx = scores.max(dim=1)
            bound = spans.gather(1, idx.cpu()[..., None].expand(-1, -1, 2))
            bound.masked_fill_(~valid.any(dim=1).cpu()[:, None, None], -1)
            unmatched.extend(zip(best.cpu().tolist(), bound.tolist(), strict=True))

    encoder.save_pretrained(args.output / "model", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "model")
    save_file({key: value.cpu() for key, value in model.head.state_dict().items()}, args.output / "verifier_head.safetensors")
    write(args.output / "summary.json", {
        "train_sha256": source, "fold": proposal_model["fold"], "split_seed": proposal_model["split_seed"],
        "max_length": 128, "proposal_model": str(args.proposal), "model_path": str(args.model_path),
        "annotation_sha256": sha256(args.state_train.read_bytes()).hexdigest(), "training_rows": len(fit_data),
        "prediction_rows": len(held), "epochs": args.epochs, "seed": args.seed,
        "elapsed_seconds": round(time.monotonic() - time_start, 1),
    })
    write(args.output / "decoded.json", {"checkpoint": str(args.output), "confidence": "joint"})
    write(args.output / "decoded_witnesses.json", [
        {"row": row, "state_scores": score, "predicted_intervals": span}
        for row, (score, span) in zip(held, unmatched, strict=True)
    ])
    print(f"Saved verifier scores for {len(unmatched)} holdout comments", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    parser.add_argument("--state-train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    parser.add_argument("--assignments", type=Path, default=Path("results/toxicn_context_concepts/assignments.json"))
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
