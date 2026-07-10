#!/usr/bin/env python3
"""Controlled benchmark for edge LoRA ready-group batch plans."""

from __future__ import annotations

import argparse
import json
import math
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

from vllm.lora.edge_lora_provider import (  # noqa: E402
    EdgeLoRABatchGroupKey,
    EdgeLoRABatchPlan,
    EdgeLoRAReadyGroupAccumulator,
    EdgeLoRAReadyGroupKey,
    EdgeLoRAResidualFuture,
    EdgeLoRAResidualProvider,
)


class DummyBaseLayer:
    prefix = "model.layers.0.self_attn.qkv_proj"


class DummyLayer:
    base_layer = DummyBaseLayer()


class FakeRemoteProvider(EdgeLoRAResidualProvider):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.remote_calls: list[dict[str, Any]] = []

    def ready_group_key(self, **kwargs: Any) -> EdgeLoRAReadyGroupKey:
        request_id = next(iter(kwargs["metadata"]))
        return EdgeLoRAReadyGroupKey(
            group_id=kwargs["group_id"],
            layer_name=kwargs["layer"].base_layer.prefix,
            request_ids=(request_id, ),
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=tuple(kwargs["output"].shape),
            dependency_stage="attention_input",
        )

    def _request_remote_delta(self, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        output_flat = kwargs["output_flat"]
        call = {
            "rows": int(output_flat.shape[0]),
            "input_width": int(kwargs["x_flat"].shape[-1]),
            "output_width": int(output_flat.shape[-1]),
            "wire_dtype": kwargs["wire_dtype"],
            "adapter_identity": kwargs["adapter_identity"],
        }
        self.remote_calls.append(call)
        values = torch.arange(
            output_flat.numel(),
            dtype=output_flat.dtype,
            device=output_flat.device,
        ).reshape_as(output_flat)
        payload_bytes = int(kwargs["x_flat"].numel())
        response_bytes = int(output_flat.numel())
        return values, {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": payload_bytes,
            "response_payload_bytes": response_bytes,
        }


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


def metadata_for(request_id: str) -> dict[str, dict[str, Any]]:
    return {
        request_id: {
            "layer_names": [DummyBaseLayer.prefix],
            "edge_lora_adapter_identity": "adapter_a",
            "wire_dtypes_by_layer": {DummyBaseLayer.prefix: "int8"},
        },
    }


def make_provider(args: argparse.Namespace) -> FakeRemoteProvider:
    return FakeRemoteProvider(
        host="127.0.0.1",
        port=1,
        rank=args.rank,
        dtype="fp16",
    )


def run_per_item(args: argparse.Namespace) -> dict[str, Any]:
    provider = make_provider(args)
    elapsed_ms: list[float] = []
    residual_checks: list[float] = []
    for index in range(args.items):
        request_id = f"req_{index}"
        x = torch.ones(args.rows, args.in_features, dtype=torch.float16)
        output = torch.zeros(args.rows, args.out_features, dtype=torch.float16)
        started = time.perf_counter()
        future = provider.submit_request_scope_residual(
            layer=DummyLayer(),
            x=x,
            output=output,
            metadata=metadata_for(request_id),
        )
        residual = provider.finish_request_scope_residual(future)
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
        residual_checks.append(float(residual.sum().item()) if residual is not None else 0.0)
    return {
        "mode": "per_item",
        "remote_calls": len(provider.remote_calls),
        "remote_rows": [call["rows"] for call in provider.remote_calls],
        "elapsed_ms": stats(elapsed_ms),
        "residual_sums": residual_checks,
    }


def run_batch_plan(args: argparse.Namespace) -> dict[str, Any]:
    provider = make_provider(args)
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=DummyBaseLayer.prefix,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(args.rows, args.out_features),
        dependency_stage="attention_input",
    )
    request_ids = tuple(f"req_{index}" for index in range(args.items))
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(args.rows, args.in_features, dtype=torch.float16),
            "output": torch.zeros(args.rows, args.out_features, dtype=torch.float16),
            "metadata": metadata_for(request_id),
        } for request_id in request_ids),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=DummyBaseLayer.prefix,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(args.rows, args.out_features),
                dependency_stage="attention_input",
            )
            for request_id in request_ids
        ),
    )
    started = time.perf_counter()
    batch_future = provider.submit_batch_plan(plan)
    residuals = provider.finish_batch_plan(batch_future)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "mode": "batch_plan_direct",
        "remote_calls": len(provider.remote_calls),
        "remote_rows": [call["rows"] for call in provider.remote_calls],
        "elapsed_ms": {"mean": elapsed_ms, "p50": elapsed_ms, "p95": elapsed_ms, "p99": elapsed_ms},
        "residual_sums": [
            float(residual.sum().item()) if residual is not None else 0.0
            for residual in residuals
        ],
        "provider_meta": provider.last_meta,
    }


def run_accumulator(args: argparse.Namespace) -> dict[str, Any]:
    provider = make_provider(args)
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=args.items,
    )
    submitted = []
    started = time.perf_counter()
    for index in range(args.items):
        submitted.extend(accumulator.enqueue(
            layer=DummyLayer(),
            x=torch.ones(args.rows, args.in_features, dtype=torch.float16),
            output=torch.zeros(args.rows, args.out_features, dtype=torch.float16),
            metadata=metadata_for(f"req_{index}"),
            group_id="layer0_attn",
        ))
    if not submitted:
        submitted = accumulator.flush_submit()
    results = accumulator.finish(submitted)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    residuals = results[0] if results else ()
    return {
        "mode": "accumulator",
        "remote_calls": len(provider.remote_calls),
        "remote_rows": [call["rows"] for call in provider.remote_calls],
        "elapsed_ms": {"mean": elapsed_ms, "p50": elapsed_ms, "p95": elapsed_ms, "p99": elapsed_ms},
        "residual_sums": [
            float(residual.sum().item()) if residual is not None else 0.0
            for residual in residuals
        ],
        "provider_meta": provider.last_meta,
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Edge LoRA Batch Plan Controlled Benchmark",
        "",
        "This controlled benchmark uses a fake remote provider to compare per-item submit with batch-plan concat/split semantics.",
        "",
        "| mode | remote calls | remote rows | mean elapsed ms | p95 elapsed ms |",
        "|---|---:|---|---:|---:|",
    ]
    for row in result["rows"]:
        elapsed = row["elapsed_ms"]
        lines.append(
            f"| {row['mode']} | {row['remote_calls']} | {row['remote_rows']} | "
            f"{elapsed['mean']:.4f} | {elapsed['p95']:.4f} |")
    lines.extend([
        "",
        "Conclusion:",
        "",
        "- `batch_plan_direct` and `accumulator` should use one remote call for all ready items.",
        "- `per_item` should use one remote call per item.",
        "- This is a contract benchmark, not a Jetson performance measurement.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=4)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--in-features", type=int, default=3)
    parser.add_argument("--out-features", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP / "edge_lora_batch_plan_benchmark_20260704.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=EXP / "edge_lora_batch_plan_benchmark_20260704.md",
    )
    args = parser.parse_args()

    result = {
        "benchmark": "edge_lora_batch_plan_controlled",
        "items": args.items,
        "rows_per_item": args.rows,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "rows": [
            run_per_item(args),
            run_batch_plan(args),
            run_accumulator(args),
        ],
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(result, args.markdown)
    print(json.dumps({
        "output": str(args.output),
        "markdown": str(args.markdown),
        "remote_calls": {
            row["mode"]: row["remote_calls"]
            for row in result["rows"]
        },
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
