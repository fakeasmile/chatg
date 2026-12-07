"""Train a Qwen2.5 text branch on ToxiCN and return logits for a frozen holdout."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


def write_json(path: Path, result) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(args) -> None:
    source = args.train.read_bytes()
    examples = json.loads(source)
    assignments = json.loads(args.assignments.read_bytes())
    if assignments["train_sha256"] != sha256(source).hexdigest():
        raise ValueError("The training file differs from the frozen ToxiCN manifest")
    held_out = {item["row"] for item in assignments["rows"]}
    train, predict = [], []
    for index, row in enumerate(examples):
        example = {"row": index, "text": row["content"]}
        if index in held_out:
            predict.append(example)
        else:
            train.append({**example, "label": row["toxic"], "type": row["toxic_type"],
                          "expression": row["expression"], "group": row["target"]})
    if not train or len(predict) != len(held_out):
        raise ValueError("The holdout indexes do not match the source dataset")
    write_json(args.output, {"train_sha256": sha256(source).hexdigest(), "train": train, "predict": predict})
    print(f"Prepared {len(train)} training rows and {len(predict)} unlabeled holdout rows")


def import_logits(args) -> None:
    source = args.train.read_bytes()
    payload = args.input.read_bytes()
    bundle = json.loads(payload)
    results = json.loads(args.result.read_bytes())
    examples = json.loads(source)
    if results["input_sha256"] != sha256(payload).hexdigest() or bundle["train_sha256"] != sha256(source).hexdigest():
        raise ValueError("The input, training data, and returned logits do not match")
    predictions = results["predictions"]
    ids = [row["row"] for row in predictions]
    if ids != [row["row"] for row in bundle["predict"]] or not all(isfinite(row["logit"]) for row in predictions):
        raise ValueError("Incomplete, reordered, or non-finite logits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for item in predictions:
            file.write(json.dumps({**item, "label": examples[item["row"]]["toxic"]}) + "\n")
    temporary.replace(args.output)
    print(f"Imported {len(ids)} holdout logits to {args.output}")


def add_adapters(model, rank: int, alpha: float) -> int:
    import torch
    from torch import nn

    class LowRankLinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
            self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
            nn.init.zeros_(self.up.weight)
            self.scale = alpha / rank

        def forward(self, inputs):
            base_output = self.base(inputs)
            update = self.up(self.down(inputs.to(self.down.weight.dtype)))
            return base_output + (self.scale * update).to(base_output.dtype)

    model.requires_grad_(False)
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    locations = [(name, part) for name, part in model.named_modules()
                 if isinstance(part, nn.Linear) and name.rsplit(".", 1)[-1] in targets]
    if not locations:
        raise ValueError("No Qwen2 attention or feed-forward projections were found")
    for name, part in locations:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, LowRankLinear(part))
    return len(locations)


def build_readout(decoder):
    import torch
    from torch import nn

    class Readout(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = decoder
            size = decoder.config.hidden_size
            self.head = nn.Linear(size, 2 + 2 + 3 + 5)

        def forward(self, batch):
            hidden = self.decoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                  use_cache=False).last_hidden_state
            end = batch["attention_mask"].sum(dim=1) - 1
            pooled = hidden[torch.arange(len(end), device=end.device), end]
            return self.head(pooled.to(self.head.weight.dtype)).float().split((2, 2, 3, 5), dim=1)

    return Readout()


def supervised_loss(outputs, targets):
    from torch.nn import functional as F

    label, subtype, expression, group = targets
    toxic_logit, subtype_logit, expression_logit, group_logit = outputs
    loss = F.cross_entropy(toxic_logit, label)
    for prediction, truth, weight in ((subtype_logit, subtype, 0.20), (expression_logit, expression, 0.20)):
        cost = F.cross_entropy(prediction, truth, reduction="sum", ignore_index=-100)
        loss = loss + weight * cost / (truth >= 0).sum().clamp_min(1)
    group_observed = (subtype == 1).float()
    group_cost = F.binary_cross_entropy_with_logits(group_logit, group, reduction="none").mean(dim=1)
    return loss + 0.10 * (group_cost * group_observed).sum() / group_observed.sum().clamp_min(1)


def run(args) -> None:
    import math

    import torch
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training job needs CUDA with bfloat16 support")
    device = torch.device("cuda")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    source = args.input.read_bytes()
    bundle = json.loads(source)
    model_path = str(args.model_path.resolve())
    result_path = args.output / "held_out_logits.json"
    run_spec = {"input_sha256": sha256(source).hexdigest(), "model_path": model_path, "seed": args.seed,
                "epochs": args.epochs, "batch_size": args.batch_size, "accumulate": args.accumulate,
                "max_length": args.max_length}
    if result_path.exists():
        completed = json.loads(result_path.read_bytes())
        if all(completed.get(name) == value for name, value in run_spec.items()):
            print(f"Already complete: {result_path}", flush=True)
            return
        raise ValueError("Output directory contains a result for a different input, model, or training configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type != "qwen2":
        raise ValueError("Use the Qwen2.5 checkpoint specified for this experiment")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoder = AutoModel.from_pretrained(model_path, config=config, local_files_only=True, use_safetensors=True,
                                        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    encoder.config.use_cache = False
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    projections = add_adapters(encoder, rank=32, alpha=64)
    model = build_readout(encoder).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def encode(rows, training):
        token_ids = tokenizer([row["text"] for row in rows], add_special_tokens=False,
                              truncation=True, max_length=args.max_length - 1)["input_ids"]
        return [({**row, "ids": tokens + [tokenizer.eos_token_id]} if training
                 else {"row": row["row"], "ids": tokens + [tokenizer.eos_token_id]})
                for row, tokens in zip(rows, token_ids, strict=True)]

    def collate(examples):
        batch = tokenizer.pad({"input_ids": [row["ids"] for row in examples]}, padding=True,
                              pad_to_multiple_of=8, return_tensors="pt")
        ids = [row["row"] for row in examples]
        if "label" not in examples[0]:
            return batch, ids, None
        return batch, ids, (
            torch.tensor([row["label"] for row in examples]),
            torch.tensor([row["type"] - 1 if row["type"] else -100 for row in examples]),
            torch.tensor([row["expression"] - 1 if row["expression"] else -100 for row in examples]),
            torch.tensor([row["group"] for row in examples], dtype=torch.float32),
        )

    train = DataLoader(encode(bundle["train"], True), batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                       generator=torch.Generator().manual_seed(args.seed))
    held_out = DataLoader(encode(bundle["predict"], False), batch_size=args.batch_size, collate_fn=collate)
    steps = args.epochs * math.ceil(len(train) / args.accumulate)
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(0.05 * steps)), steps)
    print(f"Training {len(train.dataset)} rows, {projections} adapted projections and {steps} optimizer steps", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        average = torch.zeros((), device=device)
        for step, (batch, _, truth) in enumerate(train, start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = supervised_loss(model(batch.to(device)), tuple(item.to(device) for item in truth))
            group_start = (step - 1) // args.accumulate * args.accumulate
            (loss / min(args.accumulate, len(train) - group_start)).backward()
            average += loss.detach()
            if step % args.accumulate == 0 or step == len(train):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 100 == 0 or step == len(train):
                print(f"Epoch {epoch}, batch {step}/{len(train)}, loss {average.item() / step:.4f}", flush=True)

    predictions = []
    model.eval()
    with torch.inference_mode():
        for batch, ids, _ in held_out:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch.to(device))[0]
            predictions.extend({"row": row, "logit": float(score)} for row, score in zip(
                ids, (logits[:, 1] - logits[:, 0]).cpu().tolist(), strict=True))
    if not all(isfinite(row["logit"]) for row in predictions):
        raise RuntimeError("Non-finite holdout logits")
    save_file({name: parameter.detach().float().cpu() for name, parameter in model.named_parameters()
               if parameter.requires_grad}, args.output / "adapter_and_readout.safetensors")
    write_json(result_path, {**run_spec, "predictions": predictions})
    print(f"Saved {len(predictions)} holdout logits to {result_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pack = modes.add_parser("prepare")
    pack.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    pack.add_argument("--assignments", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.set_defaults(action=prepare)
    fit = modes.add_parser("run")
    fit.add_argument("--input", type=Path, required=True)
    fit.add_argument("--model-path", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=271828)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--accumulate", type=int, default=4)
    fit.add_argument("--max-length", type=int, default=192)
    fit.set_defaults(action=run)
    unpack = modes.add_parser("import-logits")
    unpack.add_argument("--input", type=Path, required=True)
    unpack.add_argument("--train", type=Path, default=Path("data/raw/TOXICN/train.json"))
    unpack.add_argument("--result", type=Path, required=True)
    unpack.add_argument("--output", type=Path, required=True)
    unpack.set_defaults(action=import_logits)
    args = parser.parse_args()
    if args.mode == "run" and (min(args.epochs, args.batch_size, args.accumulate) < 1 or args.max_length < 8):
        parser.error("Batch size, accumulation, and epochs must be positive, and max length must be at least 8")
    args.action(args)


if __name__ == "__main__":
    main()
