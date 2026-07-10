#!/usr/bin/env python3
"""Run real LoRA quality ablations once an adapter checkpoint is available."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def write_json(path: str | None, data: object) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)


def parse_prompts(path: str | None) -> list[dict[str, str]]:
    if not path:
        return [
            {
                "system": "Follow the instructions to make animal noises",
                "prompt": "Make your favorite animal noise.",
                "target": "Meow",
            },
            {
                "system": "Follow the instructions to make animal noises",
                "prompt": "Please make an animal sound five times.",
                "target": "Meow",
            },
            {
                "system": "Follow the instructions to make animal noises",
                "prompt": "What sound should your favorite animal make?",
                "target": "Meow",
            },
        ]
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                item = json.loads(line)
                prompts.append({
                    "system": item.get("system", ""),
                    "prompt": item["prompt"],
                    "target": item.get("target", ""),
                })
            else:
                prompts.append({"system": "", "prompt": line, "target": ""})
    return prompts


def encode_prompt(tokenizer, item: dict[str, str]):
    if item.get("system") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["prompt"]},
        ]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if hasattr(encoded, "input_ids"):
            return encoded.input_ids
        if isinstance(encoded, dict):
            return encoded["input_ids"]
        return encoded
    text = item["prompt"]
    if item.get("system"):
        text = f"System: {item['system']}\nUser: {item['prompt']}\nAssistant:"
    return tokenizer(text, return_tensors="pt").input_ids


def parse_layer_ids(value: str) -> set[int]:
    return {int(item) for item in value.split(",") if item.strip()}


def selected_layers(args: argparse.Namespace) -> set[int] | None:
    strategy = args.strategy
    if strategy == "full":
        return None
    if strategy == "none":
        return set()
    if strategy == "custom":
        if not args.selected_layers:
            raise ValueError("--selected-layers is required for custom strategy")
        return parse_layer_ids(args.selected_layers)
    if strategy == "random":
        rng = random.Random(args.seed)
        return set(rng.sample(range(args.layers), args.keep))
    if strategy == "early":
        return set(range(args.keep))
    if strategy == "middle":
        start = max(0, args.layers // 2 - args.keep // 2)
        return set(range(start, min(args.layers, start + args.keep)))
    if strategy == "late":
        return set(range(args.layers - args.keep, args.layers))
    raise ValueError(f"unsupported strategy: {strategy}")


def patch_lora_layers(model, enabled_layers: set[int] | None) -> None:
    if enabled_layers is None:
        return
    for name, module in model.named_modules():
        if not hasattr(module, "lora_B") and not hasattr(module, "lora_embedding_B"):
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
        if layer_id is None or layer_id not in enabled_layers:
            if hasattr(module, "lora_B"):
                for lora_b in module.lora_B.values():
                    lora_b.weight.data.zero_()
            if hasattr(module, "lora_embedding_B"):
                for lora_b in module.lora_embedding_B.values():
                    lora_b.data.zero_()


def run(args: argparse.Namespace) -> list[dict]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = parse_prompts(args.prompts)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.dtype == "float16" else "auto",
        device_map=args.device_map,
        local_files_only=True,
    )
    if args.strategy != "none":
        if not args.adapter:
            raise ValueError("--adapter is required unless --strategy none")
        model = PeftModel.from_pretrained(
            model, args.adapter, local_files_only=True, is_trainable=False)
    patch_lora_layers(model, selected_layers(args))
    model.eval()

    rows = []
    correct = 0
    target_hits = 0
    target_count = 0
    for item in prompts:
        input_ids = encode_prompt(tokenizer, item).to(model.device)
        encoded = {"input_ids": input_ids}
        with torch.no_grad():
            output = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_ids = output[0][input_ids.shape[-1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        target = item.get("target", "")
        lower_text = text.lower()
        lower_target = target.lower()
        has_target = bool(target) and lower_target in lower_text
        count = lower_text.count(lower_target) if target else 0
        target_hits += int(has_target)
        target_count += count
        correct += int(has_target)
        rows.append({
            "strategy": args.strategy,
            "keep": args.keep,
            "system": item.get("system", ""),
            "prompt": item["prompt"],
            "target": target,
            "output": text,
            "contains_target": has_target,
            "target_count": count,
            "generated_tokens": int(generated_ids.shape[-1]),
        })
    if rows:
        rows.insert(0, {
            "strategy": args.strategy,
            "keep": args.keep,
            "summary": {
                "target_hit_rate": target_hits / len(prompts),
                "target_count": target_count,
                "correct": correct,
                "total": len(prompts),
            },
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--prompts")
    parser.add_argument("--strategy", choices=[
        "full", "none", "early", "middle", "late", "random", "custom"
    ], default="full")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--selected-layers")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--output")
    args = parser.parse_args()

    rows = run(args)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    write_json(args.output, rows)


if __name__ == "__main__":
    main()
