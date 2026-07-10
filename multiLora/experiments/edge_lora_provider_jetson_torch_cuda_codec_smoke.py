#!/usr/bin/env python3
"""Smoke EdgeLoRAResidualProvider torch_cuda codec with Jetson worker."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class DummyBaseLayer:
    prefix = "model.layers.0.self_attn.qkv_proj"


class DummyLayer:
    base_layer = DummyBaseLayer()


def load_provider_module():
    module_path = ROOT / "vllm/lora/edge_lora_provider.py"
    spec = importlib.util.spec_from_file_location("edge_lora_provider", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9200)
    parser.add_argument("--in-features", type=int, default=1024)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--rows", type=int, default=7)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--wire-dtype", default="int4",
                        choices=["fp16", "int8", "int4"])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "multiLora/experiments/"
        "edge_lora_provider_jetson_torch_cuda_codec_smoke_20260628.json",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this smoke")

    module = load_provider_module()
    provider = module.EdgeLoRAResidualProvider(
        host=args.host,
        port=args.port,
        rank=args.rank,
        block_size=args.block_size,
        codec_backend="torch_cuda",
    )

    x = torch.linspace(
        -1.0,
        1.0,
        steps=args.rows * args.in_features,
        device="cuda",
        dtype=torch.float16,
    ).reshape(args.rows, args.in_features)
    output = torch.zeros(
        args.rows,
        args.out_features,
        device="cuda",
        dtype=torch.float16,
    )
    start = time.perf_counter()
    residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata={
            "req": {
                "chosen_precision": args.wire_dtype,
                "layer_names": [DummyBaseLayer.prefix],
            }
        },
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    provider.close()

    finite = torch.isfinite(residual).all().item()
    residual_sum = float(residual.sum().item())
    result = {
        "benchmark": "edge_lora_provider_jetson_torch_cuda_codec_smoke",
        "status": "pass"
        if (
            finite
            and residual.shape == output.shape
            and not math.isnan(residual_sum)
            and (provider.last_meta or {}).get("provider_codec_backend")
            == "torch_cuda"
            and (provider.last_meta or {}).get("request_wire_dtype")
            == args.wire_dtype
        ) else "fail",
        "host": args.host,
        "port": args.port,
        "wire_dtype": args.wire_dtype,
        "shape": {
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
            "rank": args.rank,
            "block_size": args.block_size,
        },
        "elapsed_ms": elapsed_ms,
        "provider_meta": provider.last_meta,
        "residual_device": str(residual.device),
        "residual_shape": list(residual.shape),
        "residual_sum": residual_sum,
        "residual_abs_mean": float(residual.abs().mean().item()),
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
