#!/usr/bin/env python3
"""Generate a minimal PEFT adapter_config.json from LoRA safetensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open


def infer_standard_lora_config(adapter_dir: Path, base_model: str) -> dict:
    payload = None
    for candidate in ("adapter_model.safetensors", "model.safetensors"):
        path = adapter_dir / candidate
        if path.is_file():
            payload = path
            break
    if payload is None:
        raise FileNotFoundError(f"No standard LoRA payload found under {adapter_dir}")

    target_modules: set[str] = set()
    ranks: set[int] = set()
    with safe_open(str(payload), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if ".lora_A." in key:
                target_modules.add(key.split(".lora_A.", 1)[0].split(".")[-1])
                ranks.add(int(tensor.shape[0]))
            elif ".lora_B." in key:
                target_modules.add(key.split(".lora_B.", 1)[0].split(".")[-1])
                ranks.add(int(tensor.shape[1]))
    if not target_modules:
        raise ValueError(f"{adapter_dir} does not look like a standard LoRA A/B adapter")
    if len(ranks) != 1:
        raise ValueError(f"Expected a single rank in {adapter_dir}, got {sorted(ranks)}")
    rank = next(iter(ranks))
    return {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": None,
        "target_modules": sorted(target_modules),
        "task_type": "FEATURE_EXTRACTION",
        "use_dora": False,
        "use_rslora": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter_dir", type=Path)
    ap.add_argument(
        "--base-model",
        default="/data/models/Tongyi-MAI--Z-Image-Turbo",
    )
    args = ap.parse_args()

    payload = infer_standard_lora_config(args.adapter_dir, args.base_model)
    out_path = args.adapter_dir / "adapter_config.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
