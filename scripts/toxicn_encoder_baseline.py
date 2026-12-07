"""Train a local text-only encoder on ToxiCN and export held-out logits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, set_seed


def read_examples(path: Path) -> tuple[list[dict], str]:
    source = path.read_bytes()
    examples = json.loads(source)
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"Expected a nonempty list of examples in {path}")
    for index, example in enumerate(examples):
        text = example.get("content")
        if not isinstance(text, str) or not text.strip() or example.get("toxic") not in (0, 1):
            raise ValueError(f"Invalid text or binary label at row {index} in {path}")
    return examples, hashlib.sha256(source).hexdigest()


def encode(examples: list[dict], tokenizer, max_length: int, return_offsets: bool = False) -> list[dict]:
    inputs = tokenizer(
        [row["content"] for row in examples], truncation=True, max_length=max_length,
        return_offsets_mapping=return_offsets,
    )
    return [
        {**{key: values[index] for key, values in inputs.items()}, "labels": int(row["toxic"])}
        for index, row in enumerate(examples)
    ]


def locate(text: str, span: str) -> tuple[int, int] | None:
    if not span or span == "NULL":
        return None
    start = text.find(span)
    if start < 0 or text.find(span, start + 1) >= 0:
        return None
    return start, start + len(span)


def state_arguments(path: Path, texts: set[str]) -> dict[str, dict[tuple[int, int], set[int]]]:
    arguments = {}
    for row in json.loads(path.read_bytes()):
        text = row["content"]
        if text not in texts:
            continue
        for key, phrase in row.items():
            if not isinstance(phrase, str) or not re.fullmatch(r"Q\d+ Argument", key):
                continue
            interval = locate(text, phrase)
            verdict = row.get(key.replace(" Argument", " hateful"))
            if interval is not None and verdict in {"hate", "non-hate"}:
                arguments.setdefault(text, {}).setdefault(interval, set()).add(int(verdict == "hate"))
    return arguments


def assign_evidence(offsets: list[tuple[int, int]], arguments: dict[tuple[int, int], set[int]]) -> list[int]:
    cutoff = max(right for _, right in offsets)
    usable = {interval: values for interval, values in arguments.items() if interval[1] <= cutoff and len(values) == 1}
    if not usable:
        return [-100] * len(offsets)
    labels = []
    for token_left, token_right in offsets:
        states = {
            next(iter(values)) + 1 for (left, right), values in usable.items()
            if token_left < right and left < token_right
        }
        labels.append(next(iter(states), 0) if token_left < token_right and len(states) <= 1 else -100)
    return labels


def make_loader(examples: list[dict], tokenizer, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    def collate(rows: list[dict]) -> dict[str, torch.Tensor]:
        features = {
            key: [row[key] for row in rows]
            for key in rows[0] if key not in {"labels", "offset_mapping", "evidence"}
        }
        padded = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        padded["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        if "evidence" in rows[0]:
            token_count = padded["input_ids"].shape[1]
            evidence = [row["evidence"] + [-100] * (token_count - len(row["evidence"])) for row in rows]
            padded["evidence"] = torch.tensor(evidence, dtype=torch.long)
        return dict(padded)

    return DataLoader(
        examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed), pin_memory=True,
    )


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, scores = [], []
    for batch in loader:
        labels.append(batch.pop("labels").numpy())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**{name: value.to(device, non_blocking=True) for name, value in batch.items()}).logits
        scores.append((logits[:, 1].float() - logits[:, 0].float()).cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores)


def scores_at_zero(labels: np.ndarray, scores: np.ndarray) -> dict:
    predicted = (scores >= 0.0).astype(int)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(scores.astype(np.float64), -50.0, 50.0)))
    return {
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "class_f1": f1_score(labels, predicted, labels=[0, 1], average=None, zero_division=0).tolist(),
        "accuracy": float(accuracy_score(labels, predicted)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "auroc": float(roc_auc_score(labels, scores)),
    }


def select_fold(labels: np.ndarray, fold: int, split_seed: int, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    return list(splitter.split(np.zeros(len(labels)), labels))[fold]


def fit(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with bfloat16 support is required for this training script")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    train_path = args.data_dir / "train.json"
    examples, source_hash = read_examples(train_path)
    labels = np.asarray([row["toxic"] for row in examples])
    training_ids, validation_ids = select_fold(labels, args.fold, args.split_seed, args.n_splits)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    print(f"Encoding {len(training_ids)} training and {len(validation_ids)} held-out rows", flush=True)
    encoded = encode(examples, tokenizer, args.max_length, return_offsets=args.state_train is not None)
    annotated_rows = 0
    if args.state_train is not None:
        arguments = state_arguments(args.state_train, {examples[index]["content"] for index in training_ids})
        for index in training_ids:
            text = examples[index]["content"]
            row = encoded[index]
            row["evidence"] = assign_evidence(row["offset_mapping"], arguments.get(text, {}))
            annotated_rows += any(label > 0 for label in row["evidence"])
        if not annotated_rows:
            raise ValueError("No literal STATE arguments align with this training fold")
        print(f"STATE contributes aligned argument supervision on {annotated_rows} training rows", flush=True)
    train_loader = make_loader([encoded[index] for index in training_ids], tokenizer, args.batch_size, True, args.seed)
    validation_loader = make_loader(
        [encoded[index] for index in validation_ids], tokenizer, args.batch_size * 2, False, args.seed,
    )

    config = AutoConfig.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, config=config, local_files_only=True, use_safetensors=True,
    )
    if config.num_labels != 2:
        if not isinstance(model.classifier, nn.Linear):
            raise ValueError("The source model needs a binary linear classification head")
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        model.num_labels = model.config.num_labels = 2
    if args.tune_last_layers is not None:
        encoder_layers = model.base_model.encoder.layer
        if args.tune_last_layers > len(encoder_layers):
            raise ValueError("tune-last-layers exceeds the number of encoder layers")
        model.base_model.embeddings.requires_grad_(False)
        for layer in encoder_layers[:-args.tune_last_layers]:
            layer.requires_grad_(False)
    model.to(device)
    evidence_head = nn.Linear(model.config.hidden_size, 3).to(device) if args.state_train is not None else None
    parameters = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if evidence_head is not None:
        parameters.extend((f"evidence_head.{name}", value) for name, value in evidence_head.named_parameters())
        evidence_weights = torch.tensor([0.25, 1.0, 1.0], device=device)
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, parameter in parameters:
        decay = 0.0 if name.endswith("bias") or "LayerNorm.weight" in name else 0.01
        rate = args.learning_rate
        if args.head_learning_rate is not None and name.startswith(("classifier.", "evidence_head.")):
            rate = args.head_learning_rate
        groups.setdefault((rate, decay), []).append(parameter)
    optimizer = torch.optim.AdamW([{"lr": rate, "weight_decay": decay, "params": group}
                                  for (rate, decay), group in groups.items()], fused=True)
    trainable = [value for _, value in parameters]
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, round(0.06 * total_steps))

    def lr_multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        fraction = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(fraction, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        accumulated_loss = torch.zeros((), device=device)
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            evidence = batch.pop("evidence", None)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch, output_hidden_states=evidence_head is not None)
                loss = output.loss
                if evidence_head is not None:
                    evidence_logits = evidence_head(output.hidden_states[-1])
                    evidence_loss = F.cross_entropy(
                        evidence_logits.flatten(0, 1), evidence.flatten(),
                        weight=evidence_weights, ignore_index=-100, reduction="sum",
                    )
                    support = (evidence >= 0).sum().clamp_min(1)
                    loss = loss + args.evidence_weight * evidence_loss / support
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            accumulated_loss += loss.detach()
            if step == 1 or step % 100 == 0 or step == len(train_loader):
                elapsed = round(time.monotonic() - start, 1)
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {accumulated_loss.item() / step:.4f} elapsed {elapsed}s", flush=True)

    validation_labels, validation_scores = predict(model, validation_loader, device)
    if not np.array_equal(validation_labels, labels[validation_ids]):
        raise RuntimeError("Held-out prediction labels do not match the split manifest")
    if not np.isfinite(validation_scores).all():
        raise RuntimeError("Model produced non-finite logits")
    metrics = scores_at_zero(validation_labels, validation_scores)
    with (args.output_dir / "validation_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for index, label, score in zip(validation_ids, validation_labels, validation_scores, strict=True):
            file.write(json.dumps({"row": int(index), "label": int(label), "logit": float(score)}) + "\n")

    if args.save_model:
        model.save_pretrained(args.output_dir / "model", safe_serialization=True)
        tokenizer.save_pretrained(args.output_dir / "model")
        if evidence_head is not None:
            from safetensors.torch import save_file

            save_file({name: value.cpu() for name, value in evidence_head.state_dict().items()},
                      args.output_dir / "argument_head.safetensors")
    summary = {
        "train_input": str(train_path),
        "train_sha256": source_hash,
        "model_path": str(args.model_path),
        "seed": args.seed,
        "split_seed": args.split_seed,
        "fold": args.fold,
        "n_splits": args.n_splits,
        "training_rows": len(training_ids),
        "validation_rows": len(validation_ids),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "head_learning_rate": args.head_learning_rate if args.head_learning_rate is not None else args.learning_rate,
        "epochs": args.epochs,
        "tune_last_layers": args.tune_last_layers,
        "trainable_parameters": sum(value.numel() for value in trainable),
        "state_train": str(args.state_train) if args.state_train is not None else None,
        "state_argument_training_rows": annotated_rows,
        "evidence_loss_weight": args.evidence_weight if args.state_train is not None else None,
        "threshold_logit": 0.0,
        "validation_metrics": metrics,
        "elapsed_seconds": round(time.monotonic() - start, 1),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/TOXICN"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=20261206)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--tune-last-layers", type=int)
    parser.add_argument("--state-train", type=Path)
    parser.add_argument("--evidence-weight", type=float, default=0.5)
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()
    if args.n_splits < 2 or not 0 <= args.fold < args.n_splits:
        parser.error("n-splits must be at least 2 and fold must be within its range")
    if min(args.batch_size, args.epochs) < 1 or args.max_length < 3 or args.learning_rate <= 0:
        parser.error("max-length must be at least 3; batch-size, epochs, and learning-rate must be positive")
    if args.state_train is not None and args.evidence_weight <= 0:
        parser.error("evidence-weight must be positive when state-train is supplied")
    if args.head_learning_rate is not None and args.head_learning_rate <= 0:
        parser.error("head-learning-rate must be positive when supplied")
    if args.tune_last_layers is not None and args.tune_last_layers <= 0:
        parser.error("tune-last-layers must be positive when supplied")
    fit(args)


if __name__ == "__main__":
    main()
