#!/usr/bin/env python3
"""Summarize the Gate 1 fused/overlap provider trace."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

DEFAULT_TRACE = EXP / "fused_overlap_provider_trace_20260630.jsonl"
DEFAULT_OUT_JSON = EXP / "fused_overlap_provider_trace_summary_20260630.json"
DEFAULT_OUT_MD = EXP / "fused_overlap_provider_trace_summary_20260630.md"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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


def numeric(row: dict[str, Any], keys: list[str]) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row.get(key, 0) or 0) for row in rows)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", default=str(DEFAULT_TRACE))
    parser.add_argument("--output-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--output-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--threshold-ms", type=float, default=40.0)
    parser.add_argument("--date", default="2026-06-30")
    parser.add_argument("--experiment", default="gate1_provider_trace_summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace = Path(args.trace)
    if not trace.exists():
        raise FileNotFoundError(f"missing trace: {trace}")

    rows = load_jsonl(trace)
    roundtrip_keys = [
        "provider_roundtrip_ms",
        "roundtrip_ms",
        "residual_ms",
        "effective_residual_ms",
    ]
    compute_keys = ["compute_ms", "provider_compute_ms"]
    roundtrip = [
        value for row in rows
        if (value := numeric(row, roundtrip_keys)) is not None
    ]
    compute = [
        value for row in rows
        if (value := numeric(row, compute_keys)) is not None
    ]
    if not roundtrip:
        raise ValueError(
            "trace has no numeric provider roundtrip/residual field; "
            f"accepted keys: {roundtrip_keys}"
        )

    roundtrip_stats = stats(roundtrip)
    compute_stats = stats(compute)
    gate1_pass = roundtrip_stats["p95"] < float(args.threshold_ms)
    result = {
        "date": args.date,
        "experiment": args.experiment,
        "trace": rel(trace),
        "calls": len(roundtrip),
        "rows": len(rows),
        "threshold_ms": float(args.threshold_ms),
        "gate1_pass": gate1_pass,
        "provider_roundtrip_ms": roundtrip_stats,
        "provider_compute_ms": compute_stats,
        "p95_residual_ms": roundtrip_stats["p95"],
        "mean_residual_ms": roundtrip_stats["mean"],
        "payload": {
            "request_payload_bytes": sum_int(rows, "request_payload_bytes"),
            "response_payload_bytes": sum_int(rows, "response_payload_bytes"),
            "activation_payload_bytes": sum_int(rows, "activation_payload_bytes"),
            "delta_bytes": sum_int(rows, "delta_bytes"),
        },
        "accepted_roundtrip_keys": roundtrip_keys,
        "accepted_compute_keys": compute_keys,
        "read_by": [
            "multiLora/experiments/build_next_gate_status_validator_20260630.py",
        ],
    }

    lines = [
        "# Gate 1 Provider Trace Summary（2026-06-30）",
        "",
        "这份 summary 用于判断 fused/co-scheduled provider path 是否通过 Gate 1。Gate 1 的通过条件是 measured p95 residual < 40 ms，不能使用 edge-cost-scale projection。",
        "",
        "## Result",
        "",
        "| item | value |",
        "|---|---:|",
        f"| trace | `{rel(trace)}` |",
        f"| calls | {len(roundtrip)} |",
        f"| threshold | {f2(args.threshold_ms)} ms |",
        f"| gate1 pass | {str(gate1_pass).lower()} |",
        f"| mean residual | {f2(roundtrip_stats['mean'])} ms |",
        f"| p50 residual | {f2(roundtrip_stats['p50'])} ms |",
        f"| p95 residual | {f2(roundtrip_stats['p95'])} ms |",
        f"| p99 residual | {f2(roundtrip_stats['p99'])} ms |",
        "",
        "## Payload",
        "",
        "| item | bytes |",
        "|---|---:|",
        f"| request payload | {result['payload']['request_payload_bytes']} |",
        f"| response payload | {result['payload']['response_payload_bytes']} |",
        f"| activation payload | {result['payload']['activation_payload_bytes']} |",
        f"| delta | {result['payload']['delta_bytes']} |",
        "",
        "## Status",
        "",
        (
            "Gate 1 is passed; the next validator run can consider Gate 2."
            if gate1_pass
            else "Gate 1 is not passed; optimize fused/co-scheduled provider or serving overlap before Gate 4."
        ),
        "",
    ]

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_json": rel(output_json),
        "output_md": rel(output_md),
        "trace": rel(trace),
        "gate1_pass": gate1_pass,
        "p95_residual_ms": roundtrip_stats["p95"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
