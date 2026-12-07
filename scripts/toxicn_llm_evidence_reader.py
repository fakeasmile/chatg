"""Train the Qwen3-4B-Instruct evidence reader on AutoDL from two JSONL files."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from toxicn_llm_text_branch import add_adapters, write_json


VERSION = 2
MODEL_NAME = "Qwen3-4B-Instruct"
VIEWS = ("context", "argument", "bound")
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data/processed/toxicn_role_bottleneck/llm_evidence_pilot"
RESULTS_DIR = REPO_ROOT / "results/toxicn_role_bottleneck/llm_evidence_pilot/qwen3_4b_instruct"
TRAIN_FILE = "reader_train.jsonl"
QUERIES_FILE = "reader_queries.jsonl"
DEFAULT_SCOPE = "reachable"


def read_jsonl(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8-sig").split("\n") if line.strip()]
    return rows, sha256(payload).hexdigest()


def validate_checkpoint(config):
    architecture = (config.model_type, config.hidden_size, config.num_hidden_layers)
    if architecture != ("qwen3", 2560, 36):
        raise ValueError(f"Use the {MODEL_NAME} checkpoint. Found model configuration {architecture!r}")


def render(text, argument, target, view):
    def excerpt(span):
        left, right = span
        if not 0 <= left < right <= len(text):
            raise ValueError(f"Invalid character interval {span!r}")
        return f"[{left},{right}) " + json.dumps(text[left:right], ensure_ascii=False)

    evidence = "未指定" if view == "context" else excerpt(argument)
    if view != "bound":
        object_text = "未指定"
    elif tuple(target) == (-1, -1):
        object_text = "无显式对象"
    else:
        object_text = excerpt(target)
    return f"判定指定论据在原评论中的含义。\n论据：{evidence}\n对象：{object_text}\n原评论：{text}\n论据状态："


def make_reader(decoder):
    import torch
    from torch import nn

    class EvidenceReader(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = decoder
            self.head = nn.Linear(decoder.config.hidden_size, 1)

        def forward(self, inputs):
            hidden = self.decoder(**inputs, use_cache=False).last_hidden_state
            end = inputs["attention_mask"].sum(dim=1) - 1
            pooled = hidden[torch.arange(len(end), device=end.device), end]
            return self.head(pooled.to(self.head.weight.dtype)).squeeze(-1).float()

    return EvidenceReader()


def train_reader(model, loader, parameters, epoch_count, accumulation, device):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from transformers import get_cosine_schedule_with_warmup

    total = epoch_count * math.ceil(len(loader) / accumulation)
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, fused=True)
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, round(0.06 * total)), total)
    for epoch in range(epoch_count):
        loader.dataset.epoch = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((), device=device)
        for step, (encoding, states) in enumerate(loader, start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = binary_cross_entropy_with_logits(model(encoding.to(device)), states.to(device))
            group_beginning = (step - 1) // accumulation * accumulation
            (loss / min(accumulation, len(loader) - group_beginning)).backward()
            running += loss.detach()
            if step % accumulation == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 200 == 0 or step == len(loader):
                print(f"Epoch {epoch + 1}/{epoch_count} · batch {step}/{len(loader)} · loss {running.item() / step:.4f}", flush=True)


def run(args):
    import torch
    from safetensors.torch import load_file, save_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModel, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The reader requires CUDA with bfloat16 support")
    training, train_digest = read_jsonl(args.train)
    queries, query_digest = read_jsonl(args.queries)
    if not training or not queries:
        raise ValueError("Training and query JSONL files must both contain rows")
    if not all(type(item["state"]) is int and item["state"] in (0, 1) for item in training):
        raise ValueError("Training states must be binary integers")
    if any(set(item) != {"id", "text", "view", "arg", "target"} or item["view"] not in VIEWS for item in queries):
        raise ValueError("The query JSONL must contain only the prepared, unlabeled witness fields")
    if len({item["id"] for item in queries}) != len(queries):
        raise ValueError("Witness query IDs must be unique")
    model_path = str(args.model_path.resolve())
    specification = {"version": VERSION, "model": MODEL_NAME, "train_sha256": train_digest,
                     "model_path": model_path, "seed": args.seed,
                     "epochs": args.epochs, "batch_size": args.batch_size, "max_length": args.max_length,
                     "accumulate": args.accumulate}
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / f"semantic_logits_{args.scope}.json"
    if result_path.exists():
        current = json.loads(result_path.read_bytes())
        if current["training"] == specification and current["queries_sha256"] == query_digest:
            print(f"Already complete: {result_path}", flush=True)
            return
        raise ValueError("This output directory already contains results for a different input or model")
    weights = args.output / "adapter_and_readout.safetensors"
    saved_specification = args.output / "training.json"
    if saved_specification.exists() and json.loads(saved_specification.read_bytes()) != specification:
        raise ValueError("The checkpoint directory was created with a different training specification")
    device = torch.device("cuda")
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    validate_checkpoint(config)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode(prompts):
        encoded = []
        for start in range(0, len(prompts), 256):
            tokens = tokenizer(prompts[start:start + 256], add_special_tokens=False,
                               truncation=False, verbose=False)["input_ids"]
            if max(map(len, tokens)) >= args.max_length:
                raise ValueError(f"At least one witness exceeds the {args.max_length}-token limit. No input was truncated.")
            encoded.extend(ids + [tokenizer.eos_token_id] for ids in tokens)
        return encoded

    def pad(rows):
        return tokenizer.pad({"input_ids": rows}, padding=True, pad_to_multiple_of=8, return_tensors="pt")

    def training_batch(rows):
        ids, labels = zip(*rows, strict=True)
        return pad(ids), torch.tensor(labels, dtype=torch.float32)

    def prediction_batch(rows):
        keys, ids = zip(*rows, strict=True)
        return keys, pad(ids)

    prompts = [render(item["text"], item["arg"], item["target"], item["view"]) for item in queries]
    predict = list(zip([item["id"] for item in queries], encode(prompts), strict=True))
    decoder = AutoModel.from_pretrained(model_path, config=config, local_files_only=True, use_safetensors=True,
                                         torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    decoder.config.use_cache = False
    projections = add_adapters(decoder, rank=32, alpha=64)
    reader = make_reader(decoder).to(device)
    trainable = {name: value for name, value in reader.named_parameters() if value.requires_grad}
    if weights.exists() and saved_specification.exists():
        state = load_file(weights)
        if set(state) != set(trainable):
            raise ValueError("Adapter checkpoint does not match the reader")
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(state[name])
    else:
        decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        views = [VIEWS if item["target"] is not None else VIEWS[:2] for item in training]
        prompts = [render(item["text"], item["arg"], item["target"], view)
                   for item, allowed in zip(training, views, strict=True) for view in allowed]
        tokens = iter(encode(prompts))
        view_tokens = [[next(tokens) for _ in allowed] for allowed in views]

        class CyclingViews(Dataset):
            epoch = 0

            def __len__(self):
                return len(training)

            def __getitem__(self, index):
                options = view_tokens[index]
                return options[(index + self.epoch) % len(options)], training[index]["state"]

        loader = DataLoader(CyclingViews(), batch_size=args.batch_size, shuffle=True, collate_fn=training_batch,
                            generator=torch.Generator().manual_seed(args.seed))
        print(f"Training {len(training)} verified witnesses with {projections} adapted projections", flush=True)
        train_reader(reader, loader, list(trainable.values()), args.epochs, args.accumulate, device)
        temporary = weights.with_suffix(".tmp")
        save_file({name: param.detach().float().cpu() for name, param in trainable.items()}, temporary)
        temporary.replace(weights)
        write_json(saved_specification, specification)

    def length_order(item):
        return len(item[1])

    loader = DataLoader(sorted(predict, key=length_order), batch_size=args.predict_batch_size, collate_fn=prediction_batch)
    observations = {}
    reader.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for step, (keys, encoding) in enumerate(loader, start=1):
            values = reader(encoding.to(device)).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError("The reader produced a non-finite score")
            observations.update(zip(keys, values, strict=True))
            if step % 200 == 0 or step == len(loader):
                print(f"Scored {len(observations)}/{len(predict)} witness queries", flush=True)
    write_json(result_path, {"version": VERSION, "training": specification, "scope": args.scope,
                            "queries_sha256": query_digest,
                            "predictions": [{"id": item["id"], "logit": observations[item["id"]]} for item in queries]})
    print(f"Saved {len(queries)} scores to {result_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train", type=Path, default=DATA_DIR / TRAIN_FILE, help="Training JSONL in the chatg checkout")
    parser.add_argument("--queries", type=Path, default=DATA_DIR / QUERIES_FILE, help="The prepared JSONL for the requested scope")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR, help="Checkpoint and prediction directory")
    parser.add_argument("--scope", choices=("reachable", "all"), default=DEFAULT_SCOPE)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--predict-batch-size", type=int, default=16)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.predict_batch_size, args.accumulate) < 1 or args.max_length < 8:
        parser.error("Epochs, batch sizes and accumulation must be positive, and max length must be at least eight")
    run(args)


if __name__ == "__main__":
    main()
