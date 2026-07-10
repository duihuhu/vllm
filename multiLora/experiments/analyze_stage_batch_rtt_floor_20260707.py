#!/usr/bin/env python3
"""Analyze edge LoRA stage-batch RTT floor from provider traces."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            rows.append(row)
    return rows


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, int | float):
        return float(value)
    return None


def request_ids(row: dict[str, Any]) -> tuple[str, ...]:
    raw_ids = row.get("request_scope_stage_batch_plan_request_ids")
    if isinstance(raw_ids, list):
        return tuple(str(item) for item in raw_ids)
    return ()


def layer_names(row: dict[str, Any]) -> tuple[str, ...]:
    raw_layers = row.get("request_scope_stage_batch_plan_layer_names")
    if isinstance(raw_layers, list):
        return tuple(str(item) for item in raw_layers)
    layer_name = row.get("layer_name")
    if isinstance(layer_name, str):
        return (layer_name, )
    return ()


def dependency_stage(row: dict[str, Any]) -> str:
    for key in (
        "request_scope_stage_batch_plan_dependency_stage",
        "edge_lora_provider_group_dependency_stage",
    ):
        value = row.get(key)
        if isinstance(value, str):
            return value
    group_id = row.get("edge_lora_provider_group_id")
    if isinstance(group_id, str) and "__" in group_id:
        return group_id.rsplit("__", 1)[-1]
    return "unknown"


def first_layer_short(row: dict[str, Any]) -> str:
    layers = layer_names(row)
    if not layers:
        return "unknown"
    return layers[0].rsplit(".", 1)[-1]


def stats(values: list[float]) -> dict[str, float | None]:
    return {
        "count": float(len(values)),
        "mean": mean(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
        "sum": sum(values) if values else None,
    }


def summarize(rows: list[dict[str, Any]], tcp_floor_ms: float) -> dict[str, Any]:
    provider_rows = [
        row for row in rows
        if isinstance(row.get("provider_roundtrip_ms"), int | float)
    ]
    by_request: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in provider_rows:
        by_request.setdefault(request_ids(row), []).append(row)

    per_request: list[dict[str, Any]] = []
    for ids, req_rows in by_request.items():
        rtts = [float(row["provider_roundtrip_ms"]) for row in req_rows]
        stages = [dependency_stage(row) for row in req_rows]
        unique_stages = sorted(set(stages))
        theoretical_floor = tcp_floor_ms * len(req_rows)
        one_frame_floor = tcp_floor_ms
        per_request.append({
            "request_ids": list(ids),
            "rows": len(req_rows),
            "unique_stage_count": len(unique_stages),
            "unique_stages": unique_stages,
            "sum_roundtrip_ms": sum(rtts),
            "max_roundtrip_ms": max(rtts) if rtts else 0.0,
            "mean_roundtrip_ms": mean(rtts) if rtts else 0.0,
            "tcp_floor_sum_ms": theoretical_floor,
            "tcp_floor_one_frame_ms": one_frame_floor,
            "roundtrip_over_tcp_floor_sum": (
                sum(rtts) / theoretical_floor if theoretical_floor > 0 else None),
            "best_case_saving_if_one_frame_ms": max(
                0.0, theoretical_floor - one_frame_floor),
        })

    per_layer: list[dict[str, Any]] = []
    for row in provider_rows:
        worker_meta = row.get("stage_batch_response_worker_meta")
        if not isinstance(worker_meta, dict):
            worker_meta = {}
        per_layer.append({
            "layer": first_layer_short(row),
            "dependency_stage": dependency_stage(row),
            "request_payload_kib": (
                float(row.get("request_payload_bytes", 0.0)) / 1024.0),
            "response_payload_kib": (
                float(row.get("response_payload_bytes", 0.0)) / 1024.0),
            "provider_roundtrip_ms": float(row["provider_roundtrip_ms"]),
            "provider_wait_ms": numeric(row, "provider_wait_ms"),
            "provider_hidden_fraction": numeric(row,
                                                "provider_hidden_fraction"),
            "proxy_elapsed_ms": numeric(worker_meta, "proxy_elapsed_ms"),
            "local_worker_roundtrip_sum_ms": numeric(
                worker_meta, "local_worker_roundtrip_sum_ms"),
        })

    rtts = [float(row["provider_roundtrip_ms"]) for row in provider_rows]
    waits = [
        value for row in provider_rows
        if (value := numeric(row, "provider_wait_ms")) is not None
    ]
    hidden = [
        value for row in provider_rows
        if (value := numeric(row, "provider_hidden_fraction")) is not None
    ]
    worker = [
        item["local_worker_roundtrip_sum_ms"] for item in per_layer
        if isinstance(item["local_worker_roundtrip_sum_ms"], int | float)
    ]
    payload_in = [item["request_payload_kib"] for item in per_layer]
    payload_out = [item["response_payload_kib"] for item in per_layer]
    return {
        "rows": len(rows),
        "provider_rows": len(provider_rows),
        "tcp_floor_ms": tcp_floor_ms,
        "summary": {
            "provider_roundtrip_ms": stats(rtts),
            "provider_wait_ms": stats(waits),
            "provider_hidden_fraction": stats(hidden),
            "local_worker_roundtrip_sum_ms": stats(worker),
            "request_payload_kib": stats(payload_in),
            "response_payload_kib": stats(payload_out),
        },
        "per_request": per_request,
        "per_layer": per_layer,
        "conclusion": {
            "network_floor_matches_trace": bool(
                rtts and percentile(rtts, 50) is not None
                and abs(float(percentile(rtts, 50)) - tcp_floor_ms)
                <= max(5.0, tcp_floor_ms * 0.25)),
            "dominant_bottleneck": (
                "external_roundtrip_floor"
                if worker and rtts and mean(worker) < mean(rtts) * 0.1
                else "mixed_or_compute"),
            "next_optimization": (
                "reduce_external_roundtrip_count_with_request_scope_coalescing"),
        },
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    summary = result["summary"]
    lines = [
        "# Stage-batch RTT Floor Analysis",
        "",
        f"- provider rows: {result['provider_rows']}",
        f"- measured TCP floor: {result['tcp_floor_ms']:.2f} ms",
        "- dominant bottleneck: "
        f"{result['conclusion']['dominant_bottleneck']}",
        "- next optimization: "
        f"{result['conclusion']['next_optimization']}",
        "",
        "## Summary",
        "",
        "| metric | mean | p50 | p95 | max | sum |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in (
        "provider_roundtrip_ms",
        "provider_wait_ms",
        "provider_hidden_fraction",
        "local_worker_roundtrip_sum_ms",
        "request_payload_kib",
        "response_payload_kib",
    ):
        item = summary[key]

        def fmt(value: float | None) -> str:
            return "" if value is None else f"{value:.2f}"

        lines.append(
            f"| {key} | {fmt(item['mean'])} | {fmt(item['p50'])} | "
            f"{fmt(item['p95'])} | {fmt(item['max'])} | {fmt(item['sum'])} |")
    lines.extend([
        "",
        "## Per Request",
        "",
        "| request | rows | unique stages | sum RTT | TCP floor sum | best one-frame saving |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for item in result["per_request"]:
        request = ",".join(item["request_ids"]) or "unknown"
        lines.append(
            f"| {request} | {item['rows']} | {item['unique_stage_count']} | "
            f"{item['sum_roundtrip_ms']:.2f} | "
            f"{item['tcp_floor_sum_ms']:.2f} | "
            f"{item['best_case_saving_if_one_frame_ms']:.2f} |")
    lines.extend([
        "",
        "## First Rows",
        "",
        "| layer | stage | req KiB | resp KiB | RTT | worker local | hidden |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for item in result["per_layer"][:12]:
        worker = item["local_worker_roundtrip_sum_ms"]
        hidden = item["provider_hidden_fraction"]
        worker_text = f"{worker:.2f}" if isinstance(worker, float) else ""
        hidden_text = f"{hidden:.3f}" if isinstance(hidden, float) else ""
        lines.append(
            f"| {item['layer']} | {item['dependency_stage']} | "
            f"{item['request_payload_kib']:.1f} | "
            f"{item['response_payload_kib']:.1f} | "
            f"{item['provider_roundtrip_ms']:.2f} | "
            f"{worker_text} | {hidden_text} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--tcp-floor-ms", type=float, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()

    result = summarize(load_jsonl(args.trace), args.tcp_floor_ms)
    args.output_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.output_md is not None:
        write_markdown(result, args.output_md)
    print(json.dumps(result["conclusion"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
