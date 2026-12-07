"""Learn target-conditioned argument states and decode them with truncated-posterior bounds."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from toxicn_context_concepts import read, write
from toxicn_encoder_baseline import locate, read_examples, select_fold
from toxicn_span_verifier import overlap, proposals
from toxicn_witness_model import interval_iou


NULL = (-1, -1)
UNRESOLVED = (-2, -2)
MAX_LENGTH = 128
MAX_TARGET_WIDTH = 32
CANDIDATE_TARGETS = 12
DECODE_MODES = ("argument_only", "map_role", "top_roles_mean", "role_lower_bound")


def annotated_pairs(path: Path, included: set[str]) -> dict[str, list]:
    groups = defaultdict(set)
    for row in read(path):
        text = row["content"]
        if text not in included:
            continue
        for key, value in row.items():
            if not isinstance(value, str) or not re.fullmatch(r"Q\d+ Argument", key):
                continue
            prefix = key.removesuffix(" Argument")
            verdict = row.get(prefix + " hateful")
            argument = locate(text, value)
            if argument is None or verdict not in {"hate", "non-hate"}:
                continue
            raw_target = row.get(prefix + " Target")
            if raw_target == "NULL":
                target = NULL
            elif isinstance(raw_target, str):
                target = locate(text, raw_target) or UNRESOLVED
            else:
                target = UNRESOLVED
            groups[text].add((argument, target, int(verdict == "hate")))
    return {text: sorted(pairs) for text, pairs in groups.items()}


def candidate_batch(candidates, tokenizer):
    texts, documents = zip(*candidates, strict=True)
    encoding = tokenizer(list(texts), padding=True, truncation=True, max_length=MAX_LENGTH,
                         pad_to_multiple_of=8, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoding.pop("offset_mapping")
    length = max(1, max(map(len, documents)))
    args = torch.full((len(texts), length, 2), -2, dtype=torch.long)
    targets = torch.full_like(args, -2)
    status = torch.full((len(texts), length), -100, dtype=torch.long)
    evidence = torch.full_like(status, -100)
    for row, doc in enumerate(documents):
        for index, (argument, target, state, is_arg) in enumerate(doc):
            args[row, index] = torch.tensor(argument)
            targets[row, index] = torch.tensor(target)
            status[row, index] = state
            evidence[row, index] = is_arg
    return encoding, offsets, args, targets, status, evidence


def packed_spans(hidden: torch.Tensor, offsets: torch.Tensor, spans: torch.Tensor):
    end = offsets[..., 1]
    start = offsets[..., 0]
    zeros = (1,) * (spans.ndim - 2)
    start, end = (part.reshape(len(hidden), *zeros, -1) for part in (start, end))
    selected = (spans[..., 0, None] < end) & (spans[..., 1, None] > start) & (end > start)
    selected &= spans[..., 0, None] >= 0
    count = selected.sum(dim=-1)
    flat = selected.reshape(len(hidden), -1, hidden.shape[1])
    representation = torch.bmm(flat.to(hidden.dtype), hidden).reshape(*spans.shape[:-1], hidden.shape[-1])
    pooled = representation / count.clamp_min(1).unsqueeze(-1)
    covered = (count > 0) & (spans[..., 1] <= end.amax(dim=-1))
    return pooled, covered


def token_span_grid(offsets: torch.Tensor):
    size = offsets.shape[1]
    tokens = torch.arange(size, device=offsets.device)
    left, right = torch.meshgrid(tokens, tokens, indexing="ij")
    possible = (right >= left) & (right - left < MAX_TARGET_WIDTH)
    left, right = left[possible], right[possible]
    bounds = torch.stack((offsets[:, left, 0], offsets[:, right, 1]), dim=-1)
    real = offsets[..., 1] > offsets[..., 0]
    count = F.pad(real.long().cumsum(dim=1), (1, 0))
    covered = count[:, right + 1] - count[:, left] == (right - left + 1)
    return left, right, bounds, covered


class RoleBottleneck(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        source_width = encoder.config.hidden_size
        width = 128
        self.projection = nn.Sequential(nn.Linear(source_width, width), nn.LayerNorm(width))
        self.argness = nn.Linear(width, 1)
        self.start_query = nn.Linear(width, width)
        self.end_query = nn.Linear(width, width)
        self.start_key = nn.Linear(width, width)
        self.end_key = nn.Linear(width, width)
        self.null_score = nn.Linear(width, 1)
        self.polarity = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Dropout(0.10), nn.Linear(width, 1))
        self.scale = width ** -0.5

    def encode(self, inputs, offsets, spans):
        dense = self.projection(self.encoder(**inputs).last_hidden_state)
        argument, observed = packed_spans(dense, offsets, spans)
        return dense, argument, observed, self.argness(argument).squeeze(-1).float()

    def binding(self, dense, argument, offsets):
        left, right, bounds, keep = token_span_grid(offsets)
        start = torch.bmm(self.start_query(argument), self.start_key(dense).transpose(1, 2))
        end = torch.bmm(self.end_query(argument), self.end_key(dense).transpose(1, 2))
        logits = (start[:, :, left].float() + end[:, :, right].float()) * self.scale
        logits = logits.masked_fill(~keep[:, None], -10000.0)
        pooled = torch.cat((logits, self.null_score(argument).float()), dim=-1)
        null = bounds.new_full((bounds.shape[0], 1, 2), -1)
        return pooled, torch.cat((bounds, null), dim=1), keep

    def state(self, argument, target):
        return self.polarity(torch.cat((argument, target, argument * target), dim=-1)).squeeze(-1).float()


def binary_loss(logits, expected, observed):
    cost = F.binary_cross_entropy_with_logits(logits, expected.clamp_min(0).float(), reduction="none")
    return (cost * observed).sum() / observed.sum().clamp_min(1)


def supervised(model, inputs, offsets, arguments, targets, states, evidence):
    dense, a, observed, argument_logits = model.encode(inputs, offsets, arguments)
    target, target_visible = packed_spans(dense, offsets, targets)
    explicit_null = targets[..., 0] == -1
    target = torch.where(explicit_null[..., None], dense[:, None, 0], target)
    binding, bounds, keep = model.binding(dense, a, offsets)
    accepted = (interval_iou(bounds[:, None, :-1], targets[:, :, None]) >= 0.50) & keep[:, None]
    accepted = torch.cat((accepted, explicit_null[..., None]), dim=-1)
    localized = observed & (states >= 0) & (explicit_null | target_visible) & accepted.any(dim=-1)
    mass = binding.logsumexp(dim=-1) - binding.masked_fill(~accepted, -10000.0).logsumexp(dim=-1)
    localization_loss = (mass * localized).sum() / localized.sum().clamp_min(1)
    argument_loss = binary_loss(argument_logits, evidence, observed & (evidence >= 0))
    absent_role_loss = binary_loss(model.state(a, torch.zeros_like(a)), states, observed & (states >= 0))
    known_role_loss = binary_loss(model.state(a, target), states, localized)
    return argument_loss + 0.50 * localization_loss + 0.50 * (absent_role_loss + known_role_loss)


def bounded_states(probabilities, polarity, validity):
    # All omitted bindings together can place at most their remaining mass on either state.
    mass = probabilities.sum(dim=-1).clamp(0.0, 1.0)
    by_state = torch.stack((1 - polarity, polarity), dim=-1)
    lower = (probabilities[..., None] * by_state).sum(dim=-2).clamp(0.0, 1.0)
    upper = (lower + (1 - mass)[..., None]).clamp_max(1.0)
    return validity[..., None] * lower, validity[..., None] * upper, mass


@torch.inference_mode()
def decode(model, inputs, offsets, arguments):
    dense, a, observed, arg_logit = model.encode(inputs, offsets, arguments)
    binding, grid, _ = model.binding(dense, a, offsets)
    pool, index = binding.softmax(dim=-1).topk(min(CANDIDATE_TARGETS, binding.shape[-1]), dim=-1)
    batch = torch.arange(len(dense), device=dense.device)[:, None, None]
    spans = grid[batch, index]
    target, _ = packed_spans(dense, offsets, spans)
    target = torch.where(spans[..., :1] == -1, dense[:, None, None, 0], target)
    rel = model.state(a[:, :, None].expand_as(target), target).sigmoid()
    raw = model.state(a, torch.zeros_like(a)).sigmoid()
    validity = arg_logit.sigmoid() * observed
    lower, upper, mass = bounded_states(pool, rel, validity)
    weighted = lower / mass.clamp_min(1e-6)[..., None]
    maps = validity[..., None] * torch.stack((1 - rel[..., 0], rel[..., 0]), dim=-1)
    reference = validity[..., None] * torch.stack((1 - raw, raw), dim=-1)
    contribution = pool[..., None] * torch.stack((1 - rel, rel), dim=-1)
    witnesses = spans[torch.arange(len(dense), device=dense.device)[:, None, None],
                      torch.arange(a.shape[1], device=dense.device)[None, :, None], contribution.argmax(dim=2)]
    return (reference, maps, weighted, lower), upper, mass, witnesses, spans[:, :, 0], observed


def score_gold(model, batches, included, device):
    output = []
    with torch.inference_mode():
        for tokens, offsets, args, targets, state, _ in batches:
            args, offsets, targets = args.to(device), offsets.to(device), targets.to(device)
            dense, argument, arg_visible, _ = model.encode(tokens.to(device), offsets, args)
            expected, visible = packed_spans(dense, offsets, targets)
            vals = [model.state(argument, torch.zeros_like(argument)), model.state(argument, expected)]
            full_mask = (arg_visible & visible & (targets[..., 0] >= 0)).cpu().numpy()
            for local in range(len(vals[0])):
                pairs = []
                for j in np.flatnonzero(full_mask[local]):
                    pairs.append({"arg": args[local, j].tolist(), "target": targets[local, j].tolist(),
                                  "label": int(state[local, j]), "argument_logit": float(vals[0][local, j]),
                                  "bound_logit": float(vals[1][local, j])})
                output.append(pairs)
    return [{"row": index, "pairs": pairs} for index, pairs in zip(included, output, strict=True)]


def run(args):
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training needs CUDA with bfloat16 support")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    examples, checksum = read_examples(args.train)
    proposal_info = read(args.proposal / "summary.json")
    assignments = read(args.assignments)
    if assignments["train_sha256"] != checksum or proposal_info["train_sha256"] != checksum:
        raise ValueError("Proposal checkpoint and assignments must match the train source")
    labels = np.array([row["toxic"] for row in examples])
    fit_ids, val_ids = select_fold(labels, proposal_info["fold"], proposal_info["split_seed"])
    rows = [item["row"] for item in assignments["rows"]]
    if len(rows) != len(val_ids) or set(rows) != set(val_ids):
        raise ValueError("Outer fold and partition assignments disagree")
    fit_gold = annotated_pairs(args.state_train, {examples[i]["content"] for i in fit_ids})
    annotated = [int(i) for i in fit_ids if examples[i]["content"] in fit_gold]
    has_role = sum(target[0] >= 0 for pairs in fit_gold.values() for _, target, _ in pairs)
    if not annotated or not has_role:
        raise ValueError("The training fold needs verified argument spans with bound roles")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    text = [examples[i]["content"] for i in annotated + rows]
    print(f"Using {len(annotated)} annotated training comments with {has_role} explicit target bindings", flush=True)
    choices = proposals(args.proposal, text, device)
    training = []
    for original, candidates in zip(text[: len(annotated)], choices[: len(annotated)], strict=True):
        ground = fit_gold[original]
        matches = [(arg, target, state, 1) for arg, target, state in ground]
        rejects = [(arg, UNRESOLVED, -100, 0) for arg in candidates
                   if max(overlap(arg, ref) for ref, _, _ in ground) <= 0.20]
        training.append((original, matches + rejects))
    held = list(zip(text[len(annotated):], [[(arg, UNRESOLVED, -100, -100) for arg in choiceset]
                                            for choiceset in choices[len(annotated):]], strict=True))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    set_seed(args.seed)
    encoder = AutoModel.from_pretrained(args.model_path, local_files_only=True, use_safetensors=True)
    if args.tune_last_layers is not None:
        layers = encoder.encoder.layer
        if args.tune_last_layers > len(layers):
            raise ValueError("tune-last-layers exceeds the number of encoder layers")
        encoder.embeddings.requires_grad_(False)
        for layer in layers[:-args.tune_last_layers]:
            layer.requires_grad_(False)
    model = RoleBottleneck(encoder).to(device)

    def collate(data):
        return candidate_batch(data, tokenizer)

    rng = torch.Generator().manual_seed(args.seed)
    train = DataLoader(training, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=rng)
    loader = DataLoader(held, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW([{"params": (v for v in model.encoder.parameters() if v.requires_grad), "lr": 2e-5},
                                   {"params": (v for k, v in model.named_parameters() if not k.startswith("encoder.")),
                                    "lr": 2e-4}], fused=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    steps = args.epochs * len(train)
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, int(steps * 0.06)), steps)
    for epoch in range(1, args.epochs + 1):
        model.train()
        accumulated = torch.zeros((), device=device)
        for step, batch in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = supervised(model, *(value.to(device) for value in batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            accumulated += loss.detach()
            if step % 100 == 0 or step == len(train):
                print(f"Role model epoch {epoch} step {step}/{len(train)} loss {accumulated.item() / step:.4f}", flush=True)

    model.eval()
    by_mode = {mode: [] for mode in DECODE_MODES}
    with torch.inference_mode():
        for tokens, offsets, arguments, _, _state, _evidence in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                decoded, upper, mass, witnesses, map_targets, keep = decode(
                    model, tokens.to(device), offsets.to(device), arguments.to(device),
                )
            upper, mass, keep = upper.cpu(), mass.cpu(), keep.cpu()
            witnesses, map_targets = witnesses.cpu(), map_targets.cpu()
            for mode, likelihood in zip(DECODE_MODES, decoded, strict=True):
                vals, idx = likelihood.cpu().masked_fill(~keep[..., None], -1).max(dim=-2)
                for row, (value, ind) in enumerate(zip(vals, idx, strict=True)):
                    positions = torch.arange(2)
                    bound_targets = witnesses[row, ind, positions] if mode != "map_role" else map_targets[row, ind]
                    by_mode[mode].append({
                        "state_scores": value.tolist(), "predicted_intervals": arguments[row, ind].tolist(),
                        "predicted_targets": bound_targets.tolist(), "binding_mass": mass[row, ind].tolist(),
                        "state_upper_bound": upper[row, ind, positions].tolist(),
                    })

    eval_gold = annotated_pairs(args.state_train, set(text[len(annotated):]))
    paired = [(item[0], [(a, t, state, 1) for a, t, state in eval_gold.get(item[0], []) if t[0] >= 0]) for item in held]
    selected = [(row, gold_doc) for row, gold_doc in zip(rows, paired, strict=True) if gold_doc[1]]
    gold_loader = DataLoader([doc for _, doc in selected], batch_size=args.batch_size, collate_fn=collate)
    gold_scores = score_gold(model, gold_loader, [row for row, _ in selected], device)
    encoder.save_pretrained(args.output / "model", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "model")
    save_file({name: val.detach().cpu() for name, val in model.state_dict().items() if not name.startswith("encoder.")},
              args.output / "role_readout.safetensors")
    write(args.output / "summary.json", {"train_sha256": checksum, "fold": proposal_info["fold"],
          "split_seed": proposal_info["split_seed"], "max_length": MAX_LENGTH, "epochs": args.epochs,
          "seed": args.seed, "training_rows": len(training), "heldout_rows": len(rows), "real_bindings": has_role,
          "model_path": str(args.model_path), "tune_last_layers": args.tune_last_layers,
          "proposal_model": str(args.proposal), "annotation_sha256": sha256(args.state_train.read_bytes()).hexdigest(),
          "elapsed_seconds": round(time.monotonic() - start, 1)})
    write(args.output / "gold_role_contrast.json", gold_scores)
    for mode, observations in by_mode.items():
        write(args.output / f"{mode}.json", {"checkpoint": str(args.output), "confidence": "joint"})
        write(args.output / f"{mode}_witnesses.json", [{"row": row, **sample}
              for row, sample in zip(rows, observations, strict=True)])
    print(f"Saved typed argument and target predictions for {len(rows)} held-out rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    parser.add_argument("--state-train", type=Path, default=Path("data/raw/STATE-ToxiCN/train.json"))
    parser.add_argument("--assignments", type=Path, default=Path("results/toxicn_context_concepts/assignments.json"))
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--tune-last-layers", type=int)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    if args.tune_last_layers is not None and args.tune_last_layers < 1:
        parser.error("tune-last-layers must be positive")
    run(args)


if __name__ == "__main__":
    main()
