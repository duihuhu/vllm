#!/usr/bin/env python3
"""Convert a diffusers-style LoRA adapter into a vLLM-compatible adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from generate_peft_adapter_config import infer_standard_lora_config


def convert_adapter(src_dir: Path, dst_dir: Path, base_model: str) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    payload = None
    for candidate in ("adapter_model.safetensors", "model.safetensors"):
        path = src_dir / candidate
        if path.is_file():
            payload = path
            break
    if payload is None:
        raise FileNotFoundError(f"No standard LoRA payload found under {src_dir}")

    converted: dict[str, object] = {}
    with safe_open(str(payload), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            new_key = key.replace(".lora_A.default.weight", ".lora_A.weight")
            new_key = new_key.replace(".lora_B.default.weight", ".lora_B.weight")
            converted[new_key] = tensor

    save_file(converted, str(dst_dir / "adapter_model.safetensors"))

    adapter_config = infer_standard_lora_config(src_dir, base_model)
    (dst_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    metadata = {
        "source_adapter_dir": str(src_dir.resolve()),
        "source_payload": payload.name,
        "conversion": "strip_diffusers_default_segment",
    }
    (dst_dir / "configuration.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    readme = src_dir / "README.md"
    if readme.is_file() and not (dst_dir / "README.md").exists():
        (dst_dir / "README.md").symlink_to(readme.resolve())
    return dst_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument(
        "--base-model",
        default="/data/models/Tongyi-MAI--Z-Image-Turbo",
    )
    args = ap.parse_args()
    out_dir = convert_adapter(args.src_dir, args.dst_dir, args.base_model)
    print(out_dir)


if __name__ == "__main__":
    main()
