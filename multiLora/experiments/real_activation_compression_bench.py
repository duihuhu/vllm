#!/usr/bin/env python3
"""Measure LoRA delta error from compressing real model activations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch


def quantize_int8(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().amax() / 127.0
    if scale == 0:
        return x.clone()
    q = torch.clamp(torch.round(x / scale), -127, 127)
    return (q * scale).to(x.dtype)


def quantize_int4(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().amax() / 7.0
    if scale == 0:
        return x.clone()
    q = torch.clamp(torch.round(x / scale), -7, 7)
    return (q * scale).to(x.dtype)


def rel_error(delta: torch.Tensor, baseline: torch.Tensor) -> float:
    return float(((delta - baseline).float().norm() /
                  (baseline.float().norm() + 1e-12)).item())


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
    return layer_id, parts[-1]


def load_prompt_messages(
    path: str | None,
    max_prompts: int,
) -> list[list[dict[str, str]]]:
    if not path:
        prompts = [
            "Make your favorite animal noise.",
            "Please make an animal sound five times.",
            "What sound should your favorite animal make?",
        ][:max_prompts]
        return [
            [
                {
                    "role": "system",
                    "content": "Follow the instructions to make animal noises",
                },
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]

    messages = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        system = item.get("system", "")
        prompt = item["prompt"]
        msg = []
        if system:
            msg.append({"role": "system", "content": system})
        msg.append({"role": "user", "content": prompt})
        messages.append(msg)
        if len(messages) >= max_prompts:
            break
    return messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-prompts", type=int, default=3)
    parser.add_argument("--prompts")
    parser.add_argument("--output")
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device_map,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        base, args.adapter, local_files_only=True, is_trainable=False)
    model.eval()

    messages = load_prompt_messages(args.prompts, args.max_prompts)

    captured: dict[str, list[torch.Tensor]] = defaultdict(list)
    hooks = []

    def make_hook(name: str):
        def hook(_module, inputs, _output):
            x = inputs[0].detach()
            # Use the last token activation, matching decode critical path.
            captured[name].append(x[:, -1:, :].to("cpu"))
        return hook

    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        for msg in messages:
            encoded = tokenizer.apply_chat_template(
                msg, add_generation_prompt=True, return_tensors="pt")
            if hasattr(encoded, "input_ids"):
                input_ids = encoded.input_ids
            elif isinstance(encoded, dict):
                input_ids = encoded["input_ids"]
            else:
                input_ids = encoded
            input_ids = input_ids.to(model.device)
            model(input_ids=input_ids)

    for hook in hooks:
        hook.remove()

    rows = []
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        if name not in captured:
            continue
        layer_id, module_name = parse_layer_module(name)
        if layer_id is None:
            continue
        adapter_name = next(iter(module.lora_A.keys()))
        lora_a = module.lora_A[adapter_name].weight.detach().to("cpu").float()
        lora_b = module.lora_B[adapter_name].weight.detach().to("cpu").float()
        scaling = float(module.scaling[adapter_name])
        x = torch.cat(captured[name], dim=0).float()

        baseline = (x @ lora_a.T) @ lora_b.T * scaling
        variants = {
            "fp16": x.half().float(),
            "int8": quantize_int8(x),
            "int4": quantize_int4(x),
        }
        for method, xq in variants.items():
            delta = (xq @ lora_a.T) @ lora_b.T * scaling
            bytes_fp16 = x.numel() * 2
            if method == "fp16":
                bytes_payload = bytes_fp16
            elif method == "int8":
                bytes_payload = x.numel()
            else:
                bytes_payload = (x.numel() + 1) // 2
            rows.append({
                "benchmark": "real_activation_compression",
                "layer": layer_id,
                "module": module_name,
                "method": method,
                "activation_bytes": bytes_payload,
                "bytes_reduction_vs_fp16": 1.0 - bytes_payload / bytes_fp16,
                "relative_delta_error": rel_error(delta, baseline),
                "baseline_delta_norm": float(baseline.float().norm().item()),
                "samples": x.shape[0],
            })

    for row in rows:
        print(json.dumps(row, sort_keys=True))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
