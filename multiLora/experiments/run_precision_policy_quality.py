#!/usr/bin/env python3
"""Evaluate task quality under LoRA activation transport precision policies."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: str | None, data: object) -> None:
    if path:
        Path(path).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )


def parse_prompts(path: str) -> list[dict[str, str]]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompts.append({
                "system": item.get("system", ""),
                "prompt": item["prompt"],
                "target": item.get("target", ""),
            })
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


def parse_layer_module(name: str) -> tuple[int | None, str | None]:
    parts = name.split(".")
    layer_id = None
    for idx, part in enumerate(parts):
        if part == "layers" and idx + 1 < len(parts):
            try:
                layer_id = int(parts[idx + 1])
            except ValueError:
                return None, None
            break
    if layer_id is None:
        return None, None
    module_name = None
    for part in reversed(parts):
        if part.endswith("_proj"):
            module_name = part
            break
    return layer_id, module_name


def profile_errors(path: str | None) -> dict[tuple[int, str], dict[str, float]]:
    if not path:
        return {}
    rows = load_json(Path(path))
    out: dict[tuple[int, str], dict[str, float]] = {}
    for row in rows:
        key = (int(row["layer"]), str(row["module"]))
        out.setdefault(key, {})[str(row["method"])] = float(
            row["relative_delta_error"])
    return out


def choose_precision(
    policy: str,
    layer_id: int | None,
    module_name: str | None,
    errors: dict[tuple[int, str], dict[str, float]],
    rng: random.Random,
) -> str:
    if policy in {"fp16", "int8", "int4"}:
        return policy
    if policy == "random_mixed":
        return rng.choice(["fp16", "int8", "int4"])
    if layer_id is None or module_name is None:
        return "int8" if policy.startswith("sensitivity") else "fp16"
    unit = errors.get((layer_id, module_name), {})
    int8_error = unit.get("int8", 0.0)
    int4_error = unit.get("int4", 1.0)
    if policy == "sensitivity_strict":
        return "int8" if int8_error <= 0.03 else "fp16"
    if policy == "sensitivity_balanced":
        if int4_error <= 0.10:
            return "int4"
        if int8_error <= 0.05:
            return "int8"
        return "fp16"
    if policy == "sensitivity_aggressive":
        if int4_error <= 0.25:
            return "int4"
        if int8_error <= 0.08:
            return "int8"
        return "fp16"
    raise ValueError(f"unknown precision policy: {policy}")


def quantize_tensor(x, precision: str):
    import torch

    if precision == "fp16":
        return x
    bits = 8 if precision == "int8" else 4
    qmax = 127.0 if bits == 8 else 7.0
    original_dtype = x.dtype
    xf = x.float()
    reduce_dims = tuple(range(1, xf.ndim))
    scale = xf.abs().amax(dim=reduce_dims, keepdim=True) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    return (q * scale).to(original_dtype)


def install_precision_hooks(model, policy: str, profile: str | None,
                            seed: int) -> tuple[list[Any], dict[str, int]]:
    if policy == "none":
        return [], {}
    errors = profile_errors(profile)
    rng = random.Random(seed)
    handles = []
    mix = {"fp16": 0, "int8": 0, "int4": 0}

    def make_pre_hook(precision: str):
        def hook(_module, inputs):
            if not inputs:
                return inputs
            return (quantize_tensor(inputs[0], precision), *inputs[1:])
        return hook

    for name, module in model.named_modules():
        if not name.endswith(".lora_A.default"):
            continue
        parent_name = name.rsplit(".lora_A.default", 1)[0]
        layer_id, module_name = parse_layer_module(parent_name)
        precision = choose_precision(policy, layer_id, module_name, errors, rng)
        mix[precision] += 1
        handles.append(module.register_forward_pre_hook(make_pre_hook(precision)))
    return handles, mix


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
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
    if args.policy != "none":
        model = PeftModel.from_pretrained(
            model, args.adapter, local_files_only=True, is_trainable=False)
    handles, precision_mix = install_precision_hooks(
        model, args.policy, args.profile, args.seed)
    model.eval()

    rows = []
    correct = 0
    target_hits = 0
    target_count = 0
    try:
        for item in prompts:
            input_ids = encode_prompt(tokenizer, item).to(model.device)
            with torch.no_grad():
                output = model.generate(
                    input_ids=input_ids,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_ids = output[0][input_ids.shape[-1]:]
            text = tokenizer.decode(
                generated_ids, skip_special_tokens=True).strip()
            target = item.get("target", "")
            lower_text = text.lower()
            lower_target = target.lower()
            has_target = bool(target) and lower_target in lower_text
            count = lower_text.count(lower_target) if target else 0
            target_hits += int(has_target)
            target_count += count
            correct += int(has_target)
            rows.append({
                "policy": args.policy,
                "system": item.get("system", ""),
                "prompt": item["prompt"],
                "target": target,
                "output": text,
                "contains_target": has_target,
                "target_count": count,
                "generated_tokens": int(generated_ids.shape[-1]),
            })
    finally:
        for handle in handles:
            handle.remove()

    rows.insert(0, {
        "policy": args.policy,
        "summary": {
            "correct": correct,
            "precision_mix": precision_mix,
            "target_count": target_count,
            "target_hit_rate": target_hits / len(prompts),
            "total": len(prompts),
        },
    })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--policy", choices=[
        "none",
        "fp16",
        "int8",
        "int4",
        "random_mixed",
        "sensitivity_strict",
        "sensitivity_balanced",
        "sensitivity_aggressive",
    ], required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output")
    args = parser.parse_args()

    rows = run(args)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    write_json(args.output, rows)


if __name__ == "__main__":
    main()
