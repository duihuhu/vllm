#!/usr/bin/env python3
"""Train and evaluate a small synthetic LoRA task with a real PEFT adapter."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


LABELS = [
    "EDGE_ALPHA",
    "EDGE_BETA",
    "EDGE_GAMMA",
    "EDGE_DELTA",
    "EDGE_EPSILON",
    "EDGE_ZETA",
    "EDGE_ETA",
    "EDGE_THETA",
]


def make_examples(repeats: int) -> list[dict[str, str]]:
    examples = []
    templates = [
        "Classify request {idx}: private LoRA user intent marker.",
        "Return the edge-owned LoRA code for sample {idx}.",
        "Map synthetic adapter query {idx} to its target symbol.",
        "For privacy-preserving LoRA test case {idx}, output the label.",
    ]
    for _ in range(repeats):
        for idx, label in enumerate(LABELS):
            for template in templates:
                examples.append({
                    "prompt": template.format(idx=idx),
                    "answer": label,
                })
    return examples


def format_prompt(prompt: str) -> str:
    return f"Question: {prompt}\nAnswer:"


def encode_example(tokenizer, prompt: str, answer: str, max_length: int) -> dict:
    prefix = format_prompt(prompt)
    text = f"{prefix} {answer}{tokenizer.eos_token}"
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    encoded = tokenizer(text, add_special_tokens=False, max_length=max_length,
                        truncation=True)
    labels = [-100] * len(encoded.input_ids)
    for idx in range(len(prefix_ids), len(encoded.input_ids)):
        labels[idx] = encoded.input_ids[idx]
    return {"input_ids": encoded.input_ids, "labels": labels}


def selected_layers(strategy: str, layers: int, keep: int, seed: int) -> set[int] | None:
    if strategy == "full":
        return None
    if strategy == "none":
        return set()
    if strategy == "early":
        return set(range(keep))
    if strategy == "middle":
        start = max(0, layers // 2 - keep // 2)
        return set(range(start, min(layers, start + keep)))
    if strategy == "late":
        return set(range(layers - keep, layers))
    if strategy == "random":
        rng = random.Random(seed)
        return set(rng.sample(range(layers), keep))
    raise ValueError(f"unsupported strategy: {strategy}")


def zero_disabled_lora_layers(model, enabled_layers: set[int] | None) -> None:
    if enabled_layers is None:
        return
    for name, module in model.named_modules():
        if not hasattr(module, "lora_B"):
            continue
        layer_id = None
        parts = name.split(".")
        for idx, part in enumerate(parts):
            if part == "layers" and idx + 1 < len(parts):
                try:
                    layer_id = int(parts[idx + 1])
                except ValueError:
                    layer_id = None
                break
        if layer_id is None or layer_id in enabled_layers:
            continue
        for lora_b in module.lora_B.values():
            lora_b.weight.data.zero_()


def train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": args.device},
        local_files_only=True,
    )
    config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.train()
    model.print_trainable_parameters()

    examples = make_examples(args.repeats)
    encoded = [
        encode_example(tokenizer, ex["prompt"], ex["answer"], args.max_length)
        for ex in examples
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(encoded)
        for start in range(0, len(encoded), args.batch_size):
            batch = encoded[start:start + args.batch_size]
            max_len = max(len(item["input_ids"]) for item in batch)
            input_ids = []
            labels = []
            attention_mask = []
            for item in batch:
                pad = max_len - len(item["input_ids"])
                input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
                labels.append(item["labels"] + [-100] * pad)
                attention_mask.append([1] * len(item["input_ids"]) + [0] * pad)
            tensors = {
                "input_ids": torch.tensor(input_ids, device=model.device),
                "attention_mask": torch.tensor(attention_mask, device=model.device),
                "labels": torch.tensor(labels, device=model.device),
            }
            loss = model(**tensors).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                print(json.dumps({
                    "event": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                }), flush=True)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def evaluate(args: argparse.Namespace) -> list[dict]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": args.device},
        local_files_only=True,
    )
    if args.strategy != "none":
        model = PeftModel.from_pretrained(
            model, args.adapter, local_files_only=True, is_trainable=False)
    zero_disabled_lora_layers(
        model, selected_layers(args.strategy, args.layers, args.keep, args.seed))
    model.eval()

    examples = make_examples(1)
    rows = []
    correct = 0
    for ex in examples:
        encoded = tokenizer(format_prompt(ex["prompt"]), return_tensors="pt").to(
            model.device)
        with torch.no_grad():
            out = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        suffix = tokenizer.decode(
            out[0][encoded.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        pred = suffix.split()[0] if suffix.split() else ""
        is_correct = pred == ex["answer"]
        correct += int(is_correct)
        rows.append({
            "strategy": args.strategy,
            "keep": args.keep,
            "prompt": ex["prompt"],
            "target": ex["answer"],
            "prediction": pred,
            "generation": suffix,
            "correct": is_correct,
        })
    summary = {
        "strategy": args.strategy,
        "keep": args.keep,
        "accuracy": correct / len(rows),
        "correct": correct,
        "total": len(rows),
    }
    return [{"summary": summary, "rows": rows}]


def write_json(path: str | None, data: object) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_p = subparsers.add_parser("train")
    train_p.add_argument("--model", required=True)
    train_p.add_argument("--output-dir", required=True)
    train_p.add_argument("--device", default="cuda:1")
    train_p.add_argument("--rank", type=int, default=8)
    train_p.add_argument("--alpha", type=int, default=16)
    train_p.add_argument("--epochs", type=int, default=4)
    train_p.add_argument("--repeats", type=int, default=8)
    train_p.add_argument("--batch-size", type=int, default=4)
    train_p.add_argument("--max-length", type=int, default=64)
    train_p.add_argument("--lr", type=float, default=2e-4)
    train_p.add_argument("--log-every", type=int, default=10)
    train_p.add_argument("--seed", type=int, default=1)
    train_p.set_defaults(func=train)

    eval_p = subparsers.add_parser("eval")
    eval_p.add_argument("--model", required=True)
    eval_p.add_argument("--adapter")
    eval_p.add_argument("--device", default="cuda:1")
    eval_p.add_argument("--strategy", choices=[
        "full", "none", "early", "middle", "late", "random"
    ], default="full")
    eval_p.add_argument("--layers", type=int, default=32)
    eval_p.add_argument("--keep", type=int, default=8)
    eval_p.add_argument("--max-new-tokens", type=int, default=8)
    eval_p.add_argument("--seed", type=int, default=1)
    eval_p.add_argument("--output")
    eval_p.set_defaults(func=lambda args: write_json(args.output, evaluate(args)))

    args = parser.parse_args()
    result = args.func(args)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
