#!/usr/bin/env python3
"""Controlled async-refresh benchmark for provider-side stale residuals."""

from __future__ import annotations

import argparse
import concurrent.futures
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


def rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def refresh_once(
    provider: Any,
    *,
    x: torch.Tensor,
    output: torch.Tensor,
    metadata: dict[str, dict[str, Any]],
) -> tuple[torch.Tensor, dict[str, Any], float]:
    started = time.perf_counter()
    residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata,
    )
    if residual is None:
        raise RuntimeError("provider returned None")
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return residual.detach(), dict(provider.last_meta or {}), elapsed_ms


def make_provider(provider_module: Any, args: argparse.Namespace) -> Any:
    return provider_module.EdgeLoRAResidualProvider(
        host=args.host,
        port=args.port,
        rank=args.rank,
        block_size=args.block_size,
        dtype=args.wire_dtype,
        codec_backend=args.codec_backend,
        timeout_s=args.timeout_s,
    )


def run_one(
    *,
    args: argparse.Namespace,
    provider_module: Any,
    every_n: int,
    base_x: torch.Tensor,
    metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # Keep the provider's built-in stale cache disabled. This benchmark owns the
    # async refresh policy explicitly.
    os.environ["VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N"] = "1"
    provider = make_provider(provider_module, args)
    trace_path = args.output.with_name(
        f"{args.output.stem}_N{every_n}.provider_trace.jsonl")
    if trace_path.exists():
        trace_path.unlink()
    os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(trace_path)

    rows: list[dict[str, Any]] = []
    refresh_rows: list[dict[str, Any]] = []
    pending: concurrent.futures.Future[tuple[torch.Tensor, dict[str, Any],
                                             float]] | None = None
    cached: torch.Tensor | None = None
    cache_version = 0
    last_update_step = -1
    scheduled = 0
    started_refreshes = 0
    skipped_pending = 0
    completed_refreshes = 0

    try:
        initial_output = torch.zeros(
            args.rows,
            args.out_features,
            device="cuda",
            dtype=torch.float16,
        )
        cached, initial_meta, initial_elapsed_ms = refresh_once(
            provider,
            x=base_x,
            output=initial_output,
            metadata=metadata,
        )
        cache_version = 1
        last_update_step = -1
        refresh_rows.append({
            "step": -1,
            "type": "initial_blocking",
            "elapsed_ms": initial_elapsed_ms,
            "provider_roundtrip_ms": float(
                initial_meta.get("provider_roundtrip_ms", 0.0) or 0.0),
            "compute_ms": float(initial_meta.get("compute_ms", 0.0) or 0.0),
        })

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            for step in range(args.steps):
                x = base_x + (step * args.step_delta)

                if pending is not None and pending.done():
                    residual, meta, refresh_elapsed_ms = pending.result()
                    cached = residual
                    cache_version += 1
                    last_update_step = step
                    completed_refreshes += 1
                    refresh_rows.append({
                        "step": step,
                        "type": "async_complete",
                        "elapsed_ms": refresh_elapsed_ms,
                        "provider_roundtrip_ms": float(
                            meta.get("provider_roundtrip_ms", 0.0) or 0.0),
                        "compute_ms": float(meta.get("compute_ms", 0.0) or 0.0),
                    })
                    pending = None

                scheduled_refresh = step % every_n == 0
                refresh_started = False
                refresh_skipped = False
                if scheduled_refresh:
                    scheduled += 1
                    if pending is None:
                        refresh_output = torch.zeros(
                            args.rows,
                            args.out_features,
                            device="cuda",
                            dtype=torch.float16,
                        )
                        pending = executor.submit(
                            refresh_once,
                            provider,
                            x=x.detach(),
                            output=refresh_output,
                            metadata=metadata,
                        )
                        started_refreshes += 1
                        refresh_started = True
                    else:
                        skipped_pending += 1
                        refresh_skipped = True

                if cached is None:
                    raise RuntimeError("missing cached residual")
                output = torch.zeros(
                    args.rows,
                    args.out_features,
                    device="cuda",
                    dtype=torch.float16,
                )
                torch.cuda.synchronize()
                visible_started = time.perf_counter()
                output.add_(cached)
                if args.token_compute_ms > 0:
                    time.sleep(args.token_compute_ms / 1000.0)
                torch.cuda.synchronize()
                visible_ms = (time.perf_counter() - visible_started) * 1000.0
                rows.append({
                    "step": step,
                    "visible_ms": visible_ms,
                    "scheduled_refresh": scheduled_refresh,
                    "refresh_started": refresh_started,
                    "refresh_skipped_pending": refresh_skipped,
                    "pending_after_step": pending is not None,
                    "cache_version": cache_version,
                    "cache_age_steps": (
                        step - last_update_step
                        if last_update_step >= 0 else step + 1),
                })

            if pending is not None:
                residual, meta, refresh_elapsed_ms = pending.result()
                cached = residual
                cache_version += 1
                completed_refreshes += 1
                refresh_rows.append({
                    "step": args.steps,
                    "type": "async_complete_after_loop",
                    "elapsed_ms": refresh_elapsed_ms,
                    "provider_roundtrip_ms": float(
                        meta.get("provider_roundtrip_ms", 0.0) or 0.0),
                    "compute_ms": float(meta.get("compute_ms", 0.0) or 0.0),
                })
                pending = None
    finally:
        provider.close()

    visible = [float(row["visible_ms"]) for row in rows]
    refresh_elapsed = [float(row["elapsed_ms"]) for row in refresh_rows]
    async_refresh_elapsed = [
        float(row["elapsed_ms"]) for row in refresh_rows
        if row["type"] != "initial_blocking"
    ]
    provider_rtt = [float(row["provider_roundtrip_ms"]) for row in refresh_rows]
    cache_age = [float(row["cache_age_steps"]) for row in rows]
    return {
        "every_n": every_n,
        "steps": args.steps,
        "token_compute_ms": args.token_compute_ms,
        "scheduled_refreshes": scheduled,
        "started_refreshes": started_refreshes,
        "completed_refreshes": completed_refreshes,
        "skipped_pending_refreshes": skipped_pending,
        "visible_ms": stats(visible),
        "refresh_elapsed_ms": stats(refresh_elapsed),
        "async_refresh_elapsed_ms": stats(async_refresh_elapsed),
        "provider_roundtrip_ms": stats(provider_rtt),
        "cache_age_steps": stats(cache_age),
        "trace_path": rel(trace_path),
        "rows": rows,
        "refresh_rows": refresh_rows,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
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
    return {
        "benchmark": "async_refresh_token_step",
        "date": "2026-07-01",
        "config": {
            "host": args.host,
            "port": args.port,
            "steps": args.steps,
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
            "rank": args.rank,
            "block_size": args.block_size,
            "wire_dtype": args.wire_dtype,
            "codec_backend": args.codec_backend,
            "token_compute_ms": args.token_compute_ms,
        },
        "runs": [
            run_one(
                args=args,
                provider_module=provider_module,
                every_n=every_n,
                base_x=base_x,
                metadata=metadata,
            )
            for every_n in every_n_values
        ],
    }


def write_outputs(result: dict[str, Any], output: Path, output_md: Path) -> None:
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Async-refresh Token-step Benchmark（2026-07-01）",
        "",
        "## 目的",
        "",
        "验证 scheduled refresh 如果放到后台执行，前台 token path 只消费 cached "
        "residual，TPOT p95 是否能避开真实 Jetson provider RTT。",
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
        "| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for run in result["runs"]:
        lines.append(
            f"| {run['every_n']} | "
            f"{f2(run['visible_ms']['mean'])} ms | "
            f"{f2(run['visible_ms']['p95'])} ms | "
            f"{run['scheduled_refreshes']} | "
            f"{run['started_refreshes']} | "
            f"{run['completed_refreshes']} | "
            f"{run['skipped_pending_refreshes']} | "
            f"{f2(run['async_refresh_elapsed_ms']['p95'])} ms | "
            f"{f2(run['provider_roundtrip_ms']['p95'])} ms | "
            f"{f2(run['cache_age_steps']['p95'])} |")
    lines.extend([
        "",
        "## 读法",
        "",
        "- `visible p95` 是前台 token path 看到的 TPOT proxy。",
        "- `refresh p95` / `provider RTT p95` 是后台真实 Jetson refresh 成本。",
        "- 如果 `skipped pending` 很高，说明 scheduled refresh 间隔小于后台 RTT，"
        "需要更大 N、batch scheduler，或减少 RTT。",
        "",
    ])
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9210)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--every-n", default="4,8,16")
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
    parser.add_argument("--token-compute-ms", type=float, default=8.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "async_refresh_token_step_benchmark_20260701.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=EXP / "async_refresh_token_step_benchmark_20260701.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args)
    write_outputs(result, args.output, args.output_md)
    print(json.dumps({
        "output": rel(args.output),
        "output_md": rel(args.output_md),
        "runs": [{
            "N": run["every_n"],
            "visible_p95_ms": run["visible_ms"]["p95"],
            "started_refreshes": run["started_refreshes"],
            "completed_refreshes": run["completed_refreshes"],
            "skipped_pending_refreshes": run["skipped_pending_refreshes"],
            "refresh_p95_ms": run["async_refresh_elapsed_ms"]["p95"],
        } for run in result["runs"]],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
