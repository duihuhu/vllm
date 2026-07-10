#!/usr/bin/env python3
"""Export one PEFT LoRA module in the persistent CUDA worker layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from export_fused_qkv_lora_weights import find_weight, load_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def write_fp16(path: Path, tensor: torch.Tensor) -> dict[str, Any]:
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
    config_rank = int(config.get("r", 0))
    state = load_state(adapter)

    a_key, a = find_weight(
        state, layer=args.layer, module=args.module, side="A")
    b_key, b = find_weight(
        state, layer=args.layer, module=args.module, side="B")
    rank = int(a.shape[0])
    if config_rank and rank != config_rank:
        raise ValueError(
            f"rank mismatch for {args.module}: {rank} vs config r={config_rank}")
    if int(b.shape[1]) != rank:
        raise ValueError(
            f"B rank mismatch for {args.module}: B shape {tuple(b.shape)}, "
            f"rank {rank}")

    # PEFT stores A as [rank, in]. The CUDA worker expects [in, rank].
    worker_a = a.T.to(torch.float16)
    worker_b = b.to(torch.float16)
    prefix = f"layer{args.layer:02d}_{args.module}"
    a_meta = write_fp16(output_dir / f"{prefix}_A.fp16", worker_a)
    b_meta = write_fp16(output_dir / f"{prefix}_B.fp16", worker_b)
    manifest = {
        "adapter": str(adapter),
        "a": a_meta,
        "a_key": a_key,
        "b": b_meta,
        "b_key": b_key,
        "in_features": int(worker_a.shape[0]),
        "layer": args.layer,
        "module": args.module,
        "out_features": int(worker_b.shape[0]),
        "rank": rank,
        "scaling": lora_alpha / rank,
    }
    (output_dir / "module_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")
    print(json.dumps({
        "in_features": manifest["in_features"],
        "module": args.module,
        "out_features": manifest["out_features"],
        "output_dir": str(output_dir),
        "rank": rank,
        "scaling": manifest["scaling"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
