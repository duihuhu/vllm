#!/usr/bin/env python3
"""Export PEFT LoRA A/B weights into a lightweight manifest plus raw fp16 files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


KEY_RE = re.compile(
    r".*layers\.(?P<layer>\d+)\..*\.(?P<module>[^.]+)\."
    r"lora_(?P<side>[AB])\.weight$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--module-filter", nargs="*")
    parser.add_argument("--layer-filter", type=int, nargs="*")
    return parser.parse_args()


def write_tensor(path: Path, tensor: torch.Tensor) -> dict[str, Any]:
    tensor = tensor.detach().cpu().contiguous().to(torch.float16)
    path.write_bytes(tensor.numpy().tobytes())
    return {
        "dtype": "float16",
        "file": path.name,
        "shape": list(tensor.shape),
    }


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((adapter / "adapter_config.json").read_text())
    lora_alpha = float(config.get("lora_alpha", 1.0))
    rank_default = int(config.get("r", 0))

    module_filter = set(args.module_filter or [])
    layer_filter = set(args.layer_filter or [])
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    with safe_open(adapter / "adapter_model.safetensors",
                   framework="pt", device="cpu") as handle:
        for key in handle.keys():
            match = KEY_RE.match(key)
            if not match:
                continue
            layer = int(match.group("layer"))
            module = match.group("module")
            side = match.group("side")
            if module_filter and module not in module_filter:
                continue
            if layer_filter and layer not in layer_filter:
                continue
            pairs.setdefault((layer, module), {})[side] = handle.get_tensor(key)

    entries: list[dict[str, Any]] = []
    for (layer, module), tensors in sorted(pairs.items()):
        if "A" not in tensors or "B" not in tensors:
            continue
        a = tensors["A"]
        b = tensors["B"]
        rank = int(a.shape[0])
        if rank_default and rank != rank_default:
            raise ValueError(
                f"rank mismatch for layer {layer} {module}: {rank} vs "
                f"config r={rank_default}")
        prefix = f"layer{layer:02d}_{module}"
        a_meta = write_tensor(output_dir / f"{prefix}_A.fp16", a)
        b_meta = write_tensor(output_dir / f"{prefix}_B.fp16", b)
        entries.append({
            "a": a_meta,
            "b": b_meta,
            "in_features": int(a.shape[1]),
            "layer": layer,
            "module": module,
            "out_features": int(b.shape[0]),
            "rank": rank,
            "scaling": lora_alpha / rank,
        })

    manifest = {
        "adapter": str(adapter),
        "entries": entries,
        "lora_alpha": lora_alpha,
        "rank": rank_default,
        "target_modules": config.get("target_modules", []),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")
    print(json.dumps({
        "entries": len(entries),
        "modules": sorted({entry["module"] for entry in entries}),
        "output_dir": str(output_dir),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
