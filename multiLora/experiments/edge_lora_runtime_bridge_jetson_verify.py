#!/usr/bin/env python3
"""Verify scheduler-decision -> metadata -> provider -> Jetson residual bridge."""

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
    parser.add_argument("--port", type=int, default=9066)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "multiLora/experiments/"
        "edge_lora_runtime_bridge_jetson_verify_20260628.json",
    )
    args = parser.parse_args()

    metadata_module = load_module(
        "edge_lora_metadata_bridge", ROOT / "vllm/lora/edge_lora_metadata.py"
    )
    provider_module = load_module(
        "edge_lora_provider_bridge", ROOT / "vllm/lora/edge_lora_provider.py"
    )

    decisions = {
        "req_0": {
            "adapter_id": 0,
            "chosen_policy": "partial_fp16_qproj_k1_b1",
            "chosen_precision": "fp16",
            "chosen_placement": "partial_k1",
            "active_layers": 1,
            "block_layers": 1,
            "module_names": ["q_proj"],
            "active_layer_ids": [0],
            "remote_ms": 0.0,
            "wire_bytes": args.rows * (args.in_features + args.out_features) * 2,
        }
    }
    materialized = metadata_module.materialize_edge_lora_runtime_metadata(
        decisions,
        total_layers=36,
        provider_config={
            "type": "jetson_cuda",
            "host": args.host,
            "port": args.port,
            "rank": args.rank,
            "block_size": 1,
            "dtype": "fp16",
        },
    )
    target_layer = "model.layers.0.self_attn.q_proj"
    non_target_layer = "model.layers.0.self_attn.k_proj"
    target_matches = metadata_module.should_apply_edge_lora_remote_residual(
        target_layer, materialized)
    non_target_matches = metadata_module.should_apply_edge_lora_remote_residual(
        non_target_layer, materialized)
    provider = provider_module.resolve_edge_lora_residual_provider(
        materialized, None)

    x = torch.ones(args.rows, args.in_features)
    output = torch.zeros(args.rows, args.out_features)
    start = time.perf_counter()
    residual = provider(layer=None, x=x, output=output, metadata=materialized)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    provider.close()

    residual_sum = float(residual.sum().item())
    checks = {
        "target_layer_matches": bool(target_matches),
        "non_target_layer_skipped": not bool(non_target_matches),
        "provider_resolved_from_materialized_metadata": provider is not None,
        "residual_shape_matches_output": tuple(residual.shape) == tuple(output.shape),
        "residual_is_finite": bool(torch.isfinite(residual).all().item()),
        "residual_sum_is_number": not math.isnan(residual_sum),
        "backend_is_real_weight_cuda": (
            provider.last_meta is not None
            and provider.last_meta.get("backend")
            == "cuda_real_weight_fused_xa_cublas_b"
        ),
    }
    result = {
        "benchmark": "edge_lora_runtime_bridge_jetson_verify",
        "date": "2026-06-28",
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "materialized_metadata": materialized,
        "provider_key": list(provider.config_key),
        "provider_meta": provider.last_meta,
        "residual_shape": list(residual.shape),
        "residual_sum": residual_sum,
        "residual_abs_mean": float(residual.abs().mean().item()),
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "Runs outside full vLLM forward to avoid missing pydantic/pytest in the 5090 environment.",
            "Covers scheduler decision materialization, layer targeting, provider resolution, and real Jetson q_proj residual.",
        ],
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

