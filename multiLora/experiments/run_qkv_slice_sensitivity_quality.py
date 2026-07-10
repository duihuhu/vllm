#!/usr/bin/env python3
"""Offline quality profiling for module and Q/K/V slice precision policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_prompts(path: str) -> list[dict[str, str]]:
    prompts: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompts.append({
                "system": item.get("system", ""),
                "prompt": item["prompt"],
                "target": item.get("target", item.get("target_text", "")),
            })
    return prompts


def encode_prompt(tokenizer: Any, item: dict[str, str]):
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


def module_name_from_parent(parent_name: str) -> str | None:
    for part in reversed(parent_name.split(".")):
        if part.endswith("_proj"):
            return part
    return None


def quantize_tensor(x: Any, precision: str):
    import torch

    if precision == "fp16":
        return x
    bits = 8 if precision == "int8" else 4
    qmax = 127.0 if bits == 8 else 7.0
    original_dtype = x.dtype
    xf = x.float()
    if xf.numel() == 0:
        return x
    scale = xf.abs().amax()
    scale = torch.where(scale == 0, torch.ones_like(scale), scale / qmax)
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    return (q * scale).to(original_dtype)


def qkv_widths(config: Any) -> tuple[int, int, int]:
    head_dim = int(getattr(config, "head_dim"))
    q = int(getattr(config, "num_attention_heads")) * head_dim
    kv = int(getattr(config, "num_key_value_heads")) * head_dim
    return q, kv, kv


def policy_spec(policy: str) -> dict[str, Any]:
    mixed_baseline = {
        "module": {
            "qkv_proj": "int8",
            "q_proj": "int8",
            "k_proj": "int8",
            "v_proj": "int8",
            "o_proj": "int4",
            "gate_up_proj": "int8",
            "down_proj": "fp16",
        },
        "qkv_slices": {},
    }
    if policy == "fp16":
        return {"module": {}, "qkv_slices": {}}
    if policy == "mixed_baseline":
        return mixed_baseline
    if policy == "mixed_down_int8":
        spec = {
            "module": dict(mixed_baseline["module"]),
            "qkv_slices": {},
        }
        spec["module"]["down_proj"] = "int8"
        return spec
    if policy.startswith("qkv_") and policy.endswith(("_int8", "_int4")):
        _, slice_name, precision = policy.split("_")
        if slice_name not in {"q", "k", "v"}:
            raise ValueError(f"unknown qkv slice policy: {policy}")
        separate_name = {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
        }[slice_name]
        return {
            "module": {
                separate_name: precision,
            },
            "qkv_slices": {
                slice_name: precision,
            },
        }
    if policy.startswith("mixed_") and policy.endswith("_int4"):
        _, slice_name, precision = policy.split("_")
        if slice_name not in {"q", "k", "v"}:
            raise ValueError(f"unknown mixed qkv slice policy: {policy}")
        separate_name = {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
        }[slice_name]
        spec = {
            "module": dict(mixed_baseline["module"]),
            "qkv_slices": {
                slice_name: precision,
            },
        }
        spec["module"][separate_name] = precision
        return spec
    raise ValueError(f"unknown policy: {policy}")


def install_hooks(model: Any, policy: str):
    spec = policy_spec(policy)
    q_width, k_width, v_width = qkv_widths(model.config)
    handles = []
    applied: dict[str, int] = {}

    def make_hook(module_name: str):
        def hook(_module, _inputs, output):
            import torch

            precision = spec["module"].get(module_name, "fp16")
            if module_name != "qkv_proj":
                applied[precision] = applied.get(precision, 0) + 1
                return quantize_tensor(output, precision)
            out = quantize_tensor(output, precision)
            slice_spec = spec["qkv_slices"]
            if not slice_spec:
                applied[precision] = applied.get(precision, 0) + 1
                return out
            pieces = [
                out[..., :q_width],
                out[..., q_width:q_width + k_width],
                out[..., q_width + k_width:q_width + k_width + v_width],
            ]
            names = ["q", "k", "v"]
            quantized = []
            for name, piece in zip(names, pieces):
                piece_precision = slice_spec.get(name, precision)
                applied[f"qkv_{name}_{piece_precision}"] = (
                    applied.get(f"qkv_{name}_{piece_precision}", 0) + 1)
                quantized.append(quantize_tensor(piece, piece_precision))
            return torch.cat(quantized, dim=-1)
        return hook

    for name, module in model.named_modules():
        if not name.endswith(".lora_B.default"):
            continue
        parent_name = name.rsplit(".lora_B.default", 1)[0]
        module_name = module_name_from_parent(parent_name)
        if module_name is None:
            continue
        handles.append(module.register_forward_hook(make_hook(module_name)))
    return handles, applied


def generate_for_policy(args: argparse.Namespace, model: Any, tokenizer: Any,
                        prompts: list[dict[str, str]], policy: str):
    import torch

    handles, applied = install_hooks(model, policy)
    rows: list[dict[str, Any]] = []
    target_hits = 0
    try:
        for index, item in enumerate(prompts):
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
            contains = bool(target) and target.lower() in text.lower()
            target_hits += int(contains)
            rows.append({
                "index": index,
                "policy": policy,
                "prompt": item["prompt"],
                "target": target,
                "output": text,
                "contains_target": contains,
                "generated_tokens": int(generated_ids.shape[-1]),
            })
    finally:
        for handle in handles:
            handle.remove()
    return rows, applied, target_hits


def run(args: argparse.Namespace) -> dict[str, Any]:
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
    model = PeftModel.from_pretrained(
        model,
        args.adapter,
        local_files_only=True,
        is_trainable=False,
    )
    model.eval()

    policy_rows: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    fp16_outputs: list[str] | None = None
    for policy in args.policies.split(","):
        policy = policy.strip()
        rows, applied, target_hits = generate_for_policy(
            args, model, tokenizer, prompts, policy)
        outputs = [row["output"] for row in rows]
        if policy == "fp16":
            fp16_outputs = outputs
        match_fp16 = None
        if fp16_outputs is not None:
            match_fp16 = sum(
                int(a == b) for a, b in zip(outputs, fp16_outputs)) / len(rows)
        policy_rows[policy] = rows
        summaries.append({
            "policy": policy,
            "applied_counts": applied,
            "target_hits": target_hits,
            "target_hit_rate": target_hits / len(prompts),
            "text_match_vs_fp16": match_fp16,
            "total": len(prompts),
        })
    return {
        "adapter": args.adapter,
        "model": args.model,
        "prompts": args.prompts,
        "policies": args.policies.split(","),
        "summaries": summaries,
        "rows": policy_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--policies", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(args)
    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"output": args.output, "summaries": result["summaries"]},
                     ensure_ascii=False,
                     sort_keys=True))


if __name__ == "__main__":
    main()
