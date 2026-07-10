#!/usr/bin/env python3
"""Measure row-bucket stale residual cache behavior for varying batch shapes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora/experiments"
STALE_ENV = "VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N"
ASYNC_ENV = "VLLM_EDGE_LORA_ASYNC_REFRESH"
BUCKET_ENV = "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE"
PREWARM_ENV = "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class DummyBaseLayer:
    prefix = "model.layers.0.self_attn.qkv_proj"


class DummyLayer:
    base_layer = DummyBaseLayer()


def load_provider_module():
    module_path = ROOT / "vllm/lora/edge_lora_provider.py"
    spec = importlib.util.spec_from_file_location("edge_lora_provider",
                                                  module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "mean": mean(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_shapes(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def run_once(args: argparse.Namespace, bucket_size: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    provider_module = load_provider_module()
    shapes = parse_shapes(args.rows)
    os.environ[STALE_ENV] = str(args.every_n)
    os.environ[ASYNC_ENV] = "1" if args.async_refresh else "0"
    os.environ[BUCKET_ENV] = str(bucket_size)
    os.environ[PREWARM_ENV] = "1" if args.bucket_prewarm else "0"
    trace_path = args.output.with_name(
        f"{args.output.stem}_bucket{bucket_size}.provider_trace.jsonl")
    if trace_path.exists():
        trace_path.unlink()
    os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(trace_path)
    metadata = {
        "req": {
            "chosen_precision": args.wire_dtype,
            "layer_names": [DummyBaseLayer.prefix],
        }
    }
    provider = provider_module.EdgeLoRAResidualProvider(
        host=args.host,
        port=args.port,
        rank=args.rank,
        block_size=args.block_size,
        dtype=args.wire_dtype,
        codec_backend=args.codec_backend,
        timeout_s=args.timeout_s,
    )
    rows: list[dict[str, Any]] = []
    try:
        for step, row_count in enumerate(shapes):
            x = torch.linspace(
                -1.0,
                1.0,
                steps=row_count * args.in_features,
                device="cuda",
                dtype=torch.float16,
            ).reshape(row_count, args.in_features)
            output = torch.zeros(
                row_count,
                args.out_features,
                device="cuda",
                dtype=torch.float16,
            )
            torch.cuda.synchronize()
            started = time.perf_counter()
            residual = provider(
                layer=DummyLayer(),
                x=x,
                output=output,
                metadata=metadata,
            )
            if residual is None:
                raise RuntimeError("provider returned None")
            output.add_(residual)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            meta = dict(provider.last_meta or {})
            rows.append({
                "step": step,
                "rows": row_count,
                "elapsed_ms": elapsed_ms,
                "stale_residual_reused": bool(
                    meta.get("stale_residual_reused", False)),
                "refresh_reason": meta.get("stale_residual_refresh_reason"),
                "provider_roundtrip_ms": float(
                    meta.get("provider_roundtrip_ms", 0.0) or 0.0),
                "cache_key": meta.get("cache_key"),
                "actual_output_shape": meta.get("actual_output_shape"),
                "request_output_shape": meta.get("request_output_shape"),
                "cache_entries": int(meta.get("cache_entries", 0) or 0),
                "bucket_prewarm_started": bool(
                    meta.get("bucket_prewarm_started", False)),
            })
    finally:
        provider.close()
    real_rows = [row for row in rows if not row["stale_residual_reused"]]
    reuse_rows = [row for row in rows if row["stale_residual_reused"]]
    reasons: dict[str, int] = {}
    for row in rows:
        reason = str(row["refresh_reason"])
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "bucket_size": bucket_size,
        "steps": len(rows),
        "real_provider_calls": len(real_rows),
        "reuse_calls": len(reuse_rows),
        "reuse_ratio": len(reuse_rows) / len(rows) if rows else 0.0,
        "refresh_reasons": reasons,
        "elapsed_ms": stats([float(row["elapsed_ms"]) for row in rows]),
        "provider_roundtrip_ms": stats([
            float(row["provider_roundtrip_ms"]) for row in real_rows
        ]),
        "trace_path": rel(trace_path),
        "rows": rows,
    }


def write_outputs(result: dict[str, Any], output: Path,
                  output_md: Path) -> None:
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Provider Shape Bucket Cache Benchmark（2026-07-01）",
        "",
        "## 配置",
        "",
        "| item | value |",
        "|---|---|",
    ]
    for key, value in result["config"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        "",
        "## 结果",
        "",
        "| bucket | real calls | reuse calls | reuse ratio | step mean | step p95 | provider RTT p95 | reasons |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for run in result["runs"]:
        lines.append(
            f"| {run['bucket_size']} | {run['real_provider_calls']} | "
            f"{run['reuse_calls']} | {run['reuse_ratio']:.3f} | "
            f"{run['elapsed_ms']['mean']:.2f} ms | "
            f"{run['elapsed_ms']['p95']:.2f} ms | "
            f"{run['provider_roundtrip_ms']['p95']:.2f} ms | "
            f"`{json.dumps(run['refresh_reasons'], sort_keys=True)}` |")
    lines.extend([
        "",
        "## 读法",
        "",
        "- `bucket=0` 是严格 shape cache。",
        "- `bucket>0` 会把行数 padding 到 bucket 上界，请求和缓存都按 bucket shape 走，前台返回时再 slice 回真实行数。",
        "- 这是 TPOT 优化实验开关，不是默认策略；质量仍需单独验证。",
        "",
    ])
    output_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9210)
    parser.add_argument("--rows", default="24,32,40,48,72,96,152,104")
    parser.add_argument("--bucket-sizes", default="0,128,256")
    parser.add_argument("--every-n", type=int, default=8)
    parser.add_argument("--async-refresh", action="store_true")
    parser.add_argument("--bucket-prewarm", action="store_true")
    parser.add_argument("--in-features", type=int, default=1024)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--wire-dtype",
                        default="int8",
                        choices=["fp16", "int8", "int4"])
    parser.add_argument("--codec-backend",
                        default="torch_cuda",
                        choices=["python", "torch_cuda"])
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "provider_shape_bucket_cache_benchmark_20260701.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=EXP / "provider_shape_bucket_cache_benchmark_20260701.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bucket_sizes = [
        int(item.strip()) for item in args.bucket_sizes.split(",")
        if item.strip()
    ]
    result = {
        "benchmark": "provider_shape_bucket_cache_benchmark",
        "date": "2026-07-01",
        "config": {
            "rows": args.rows,
            "bucket_sizes": args.bucket_sizes,
            "every_n": args.every_n,
            "async_refresh": args.async_refresh,
            "bucket_prewarm": args.bucket_prewarm,
            "wire_dtype": args.wire_dtype,
            "codec_backend": args.codec_backend,
        },
        "runs": [run_once(args, bucket_size) for bucket_size in bucket_sizes],
    }
    write_outputs(result, args.output, args.output_md)
    print(json.dumps({
        "output": rel(args.output),
        "output_md": rel(args.output_md),
        "runs": [{
            "bucket": run["bucket_size"],
            "real_calls": run["real_provider_calls"],
            "reuse_calls": run["reuse_calls"],
            "reuse_ratio": run["reuse_ratio"],
            "step_p95_ms": run["elapsed_ms"]["p95"],
        } for run in result["runs"]],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
