#!/usr/bin/env python3
"""Smoke test metadata-driven provider resolution against Jetson CUDA."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9062)
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "multiLora/experiments/"
        "edge_lora_metadata_driven_jetson_smoke_20260628.json",
    )
    args = parser.parse_args()

    provider_module = load_module(
        "edge_lora_provider", ROOT / "vllm/lora/edge_lora_provider.py"
    )

    metadata = {
        "req_0": {
            "chosen_policy": "partial_fp16_k1_b1",
            "chosen_precision": "fp16",
            "layer_names": ["model.layers.0.self_attn.q_proj"],
            "module_names": ["q_proj"],
            "edge_lora_provider": {
                "type": "jetson_cuda",
                "host": args.host,
                "port": args.port,
                "rank": args.rank,
                "block_size": args.block_size,
            },
        }
    }
    provider = provider_module.resolve_edge_lora_residual_provider(metadata, None)

    x = torch.ones(args.rows, args.in_features)
    output = torch.zeros(args.rows, args.out_features)
    start = time.perf_counter()
    residual = provider(layer=None, x=x, output=output, metadata=metadata)
    hooked = output + residual
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    provider.close()

    finite = torch.isfinite(residual).all().item()
    result = {
        "benchmark": "edge_lora_metadata_driven_jetson_smoke",
        "status": "pass"
        if finite and hooked.shape == output.shape
        and not math.isnan(float(residual.sum().item()))
        else "fail",
        "host": args.host,
        "port": args.port,
        "shape": {
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
            "rank": args.rank,
            "block_size": args.block_size,
        },
        "elapsed_ms": elapsed_ms,
        "provider_key": list(provider.config_key),
        "provider_meta": provider.last_meta,
        "residual_shape": list(residual.shape),
        "residual_sum": float(residual.sum().item()),
        "residual_abs_mean": float(residual.abs().mean().item()),
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
