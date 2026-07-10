#!/usr/bin/env python3
"""Measure provider-side stale residual reuse at token-step granularity."""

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
        return {
            "min": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "min": min(values),
        "mean": mean(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_curve(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    provider_module = load_provider_module()
    every_n_values = [
        int(item.strip()) for item in args.every_n.split(",") if item.strip()
    ]
    base_x = torch.linspace(
        -1.0,
        1.0,
        steps=args.rows * args.in_features,
        device="cuda",
        dtype=torch.float16,
    ).reshape(args.rows, args.in_features)
    metadata = {
        "req": {
            "chosen_precision": args.wire_dtype,
            "layer_names": [DummyBaseLayer.prefix],
        }
    }
    runs: list[dict[str, Any]] = []
    for every_n in every_n_values:
        os.environ[STALE_ENV] = str(every_n)
        os.environ[ASYNC_ENV] = "1" if args.async_refresh else "0"
        trace_path = args.output.with_name(
            f"{args.output.stem}_N{every_n}.provider_trace.jsonl")
        if trace_path.exists():
            trace_path.unlink()
        os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(trace_path)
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
            for warmup_step in range(args.warmup_steps):
                x = base_x + ((-args.warmup_steps + warmup_step) *
                              args.step_delta)
                output = torch.zeros(
                    args.rows,
                    args.out_features,
                    device="cuda",
                    dtype=torch.float16,
                )
                residual = provider(
                    layer=DummyLayer(),
                    x=x,
                    output=output,
                    metadata=metadata,
                )
                if residual is None:
                    raise RuntimeError("provider returned None during warmup")
                output.add_(residual)
                if args.token_compute_ms > 0:
                    time.sleep(args.token_compute_ms / 1000.0)
                torch.cuda.synchronize()
            for step in range(args.steps):
                x = base_x + (step * args.step_delta)
                output = torch.zeros(
                    args.rows,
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
                if args.token_compute_ms > 0:
                    time.sleep(args.token_compute_ms / 1000.0)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                meta = dict(provider.last_meta or {})
                rows.append({
                    "step": step,
                    "elapsed_ms": elapsed_ms,
                    "stale_residual_reused": bool(
                        meta.get("stale_residual_reused", False)),
                    "stale_residual_refresh_reason":
                    meta.get("stale_residual_refresh_reason"),
                    "provider_roundtrip_ms": float(
                        meta.get("provider_roundtrip_ms", 0.0) or 0.0),
                    "request_payload_bytes": int(
                        meta.get("request_payload_bytes", 0) or 0),
                    "response_payload_bytes": int(
                        meta.get("response_payload_bytes", 0) or 0),
                    "activation_payload_bytes": int(
                        meta.get("activation_payload_bytes", 0) or 0),
                    "compute_ms": float(meta.get("compute_ms", 0.0) or 0.0),
                    "async_refresh_enabled": bool(
                        meta.get("async_refresh_enabled", False)),
                    "async_refresh_started": bool(
                        meta.get("async_refresh_started", False)),
                    "async_refresh_pending": bool(
                        meta.get("async_refresh_pending", False)),
                    "async_refresh_background": bool(
                        meta.get("async_refresh_background", False)),
                })
        finally:
            provider.close()

        real_rows = [row for row in rows if not row["stale_residual_reused"]]
        reuse_rows = [row for row in rows if row["stale_residual_reused"]]
        reasons: dict[str, int] = {}
        for row in rows:
            reason = str(row.get("stale_residual_refresh_reason"))
            reasons[reason] = reasons.get(reason, 0) + 1
        run = {
            "every_n": every_n,
            "steps": args.steps,
            "real_provider_calls": len(real_rows),
            "stale_reuse_calls": len(reuse_rows),
            "stale_reuse_ratio": len(reuse_rows) / len(rows) if rows else 0.0,
            "async_refresh_started_calls": sum(
                1 for row in rows if row["async_refresh_started"]),
            "async_refresh_pending_calls": sum(
                1 for row in rows if row["async_refresh_pending"]),
            "refresh_reasons": reasons,
            "elapsed_ms": stats([float(row["elapsed_ms"]) for row in rows]),
            "real_elapsed_ms": stats(
                [float(row["elapsed_ms"]) for row in real_rows]),
            "reuse_elapsed_ms": stats(
                [float(row["elapsed_ms"]) for row in reuse_rows]),
            "provider_roundtrip_ms": stats([
                float(row["provider_roundtrip_ms"]) for row in real_rows
            ]),
            "compute_ms": stats([float(row["compute_ms"])
                                 for row in real_rows]),
            "trace_path": rel(trace_path),
            "rows": rows,
        }
        runs.append(run)
    return {
        "benchmark": "provider_side_token_step_stale_curve",
        "date": "2026-07-01",
        "config": {
            "host": args.host,
            "port": args.port,
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
            "rank": args.rank,
            "block_size": args.block_size,
            "wire_dtype": args.wire_dtype,
            "codec_backend": args.codec_backend,
            "async_refresh": args.async_refresh,
            "token_compute_ms": args.token_compute_ms,
        },
        "runs": runs,
    }


def write_outputs(result: dict[str, Any], output: Path, md_output: Path) -> None:
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Provider-side Token-step Stale Curve（2026-07-01）",
        "",
        "## 目的",
        "",
        "在可控 token-step benchmark 中直接调用 `EdgeLoRAResidualProvider`，"
        "验证 N=1/2/4/8 对真实 Jetson provider RPC 和 TPOT proxy 的影响。",
        "",
        "## 配置",
        "",
        "| item | value |",
        "|---|---|",
    ]
    config = result["config"]
    for key in (
            "host",
            "port",
            "steps",
            "warmup_steps",
            "rows",
            "in_features",
            "out_features",
            "rank",
            "wire_dtype",
            "codec_backend",
            "async_refresh",
            "token_compute_ms",
    ):
        lines.append(f"| {key} | {config[key]} |")
    lines.extend([
        "",
        "## 结果",
        "",
        "| N | real calls | reuse calls | async started | async pending | reuse ratio | step mean | step p95 | real step p95 | reuse step p95 | provider RTT p95 | compute mean |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for run in result["runs"]:
        lines.append(
            f"| {run['every_n']} | {run['real_provider_calls']} | "
            f"{run['stale_reuse_calls']} | "
            f"{run['async_refresh_started_calls']} | "
            f"{run['async_refresh_pending_calls']} | "
            f"{run['stale_reuse_ratio']:.3f} | "
            f"{f2(run['elapsed_ms']['mean'])} ms | "
            f"{f2(run['elapsed_ms']['p95'])} ms | "
            f"{f2(run['real_elapsed_ms']['p95'])} ms | "
            f"{f2(run['reuse_elapsed_ms']['p95'])} ms | "
            f"{f2(run['provider_roundtrip_ms']['p95'])} ms | "
            f"{f2(run['compute_ms']['mean'])} ms |")
    lines.extend([
        "",
        "## 读法",
        "",
        "- `step p95` 是这个 token-step benchmark 的 TPOT proxy。",
        "- `real calls` 是真正发到 Jetson worker 的 socket RPC。",
        "- `reuse calls` 是 provider-side cached residual 复用，理论上不付远程 RTT。",
        "- 这个实验比 OpenAI serving smoke 更接近 token-path TPOT，但仍是 controlled "
        "provider benchmark，不包含完整 vLLM scheduler/quality。",
        "",
    ])
    md_output.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9210)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--every-n", default="1,2,4,8")
    parser.add_argument("--rows", type=int, default=1)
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
    parser.add_argument("--step-delta", type=float, default=0.001)
    parser.add_argument("--async-refresh", action="store_true")
    parser.add_argument("--token-compute-ms", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "provider_side_token_step_stale_curve_20260701.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=EXP / "provider_side_token_step_stale_curve_20260701.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_curve(args)
    write_outputs(result, args.output, args.output_md)
    print(json.dumps({
        "output": rel(args.output),
        "output_md": rel(args.output_md),
        "runs": [{
            "N": run["every_n"],
            "step_p95_ms": run["elapsed_ms"]["p95"],
            "real_provider_calls": run["real_provider_calls"],
            "stale_reuse_calls": run["stale_reuse_calls"],
            "async_refresh_started_calls": run["async_refresh_started_calls"],
            "async_refresh_pending_calls": run["async_refresh_pending_calls"],
            "reuse_ratio": run["stale_reuse_ratio"],
        } for run in result["runs"]],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
