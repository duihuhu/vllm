#!/usr/bin/env python3
"""Validate request-scope stage/coalesced overlap provider traces."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


STAGE_EXECUTIONS = {
    "stage_batch_worker",
    "coalesced_proxy_provider",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(),
                                   start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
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


def stage_request_ids(row: dict[str, Any]) -> list[str]:
    raw_ids = row.get("request_scope_stage_batch_plan_request_ids", [])
    if not isinstance(raw_ids, list):
        return []
    return [str(request_id) for request_id in raw_ids]


def stage_worker_meta(row: dict[str, Any]) -> dict[str, Any]:
    raw_meta = row.get("stage_batch_response_worker_meta")
    if isinstance(raw_meta, dict):
        return raw_meta
    raw_response = row.get("stage_batch_worker_response_meta")
    if isinstance(raw_response, dict):
        nested = raw_response.get("worker_meta")
        if isinstance(nested, dict):
            return nested
    return {}


def worker_segment_count(row: dict[str, Any],
                         worker_meta: dict[str, Any]) -> int | None:
    for key in (
        "segment_count",
        "request_scope_stage_batch_response_segment_count",
        "stage_batch_worker_segment_count",
    ):
        value = worker_meta.get(key) if key == "segment_count" else row.get(key)
        if isinstance(value, int):
            return value
    return None


def stage_batch_safe(row: dict[str, Any]) -> bool:
    if row.get("edge_lora_provider_group_stage_batch_safe") is False:
        return False
    stage_count = row.get("edge_lora_provider_group_dependency_stage_count")
    if isinstance(stage_count, int) and stage_count > 1:
        return False
    stages = row.get("edge_lora_provider_group_dependency_stages")
    if isinstance(stages, list) and len({str(stage) for stage in stages}) > 1:
        return False
    return True


def is_quality_safe_worker(row: dict[str, Any]) -> bool:
    worker_meta = stage_worker_meta(row)
    if worker_meta.get("quality_safe") is not True:
        return False
    segment_count = worker_segment_count(row, worker_meta)
    real_weight_segments = worker_meta.get("real_weight_segments")
    if isinstance(segment_count, int) and isinstance(real_weight_segments, int):
        return real_weight_segments >= segment_count
    return False


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    stage_rows = [
        row for row in rows
        if row.get("request_scope_stage_batch_plan") is True
    ]
    execution_rows = [
        row for row in stage_rows
        if row.get("request_scope_stage_batch_plan_execution")
        in STAGE_EXECUTIONS
    ]
    overlap_rows = [
        row for row in execution_rows
        if row.get("request_scope_stage_batch_overlap_future") is True
    ]
    fallback_rows = [
        row for row in stage_rows
        if row.get("provider_fallback") is True
        or row.get("request_scope_stage_batch_fallback_skip_residual") is True
    ]
    cross_request_rows = [
        row for row in execution_rows
        if len(stage_request_ids(row)) > 1
    ]
    unsafe_worker_rows = [
        row for row in execution_rows
        if not is_quality_safe_worker(row)
    ]
    unsafe_dependency_rows = [
        row for row in execution_rows
        if not stage_batch_safe(row)
    ]
    hidden = [
        value for row in overlap_rows
        if (value := numeric(row, "provider_hidden_fraction")) is not None
    ]
    wait_ms = [
        value for row in overlap_rows
        if (value := numeric(row, "provider_wait_ms")) is not None
    ]
    ready_ms = [
        value for row in overlap_rows
        if (value := numeric(row, "provider_ready_ms")) is not None
    ]
    executions = sorted({
        str(row.get("request_scope_stage_batch_plan_execution"))
        for row in execution_rows
    })
    pass_conditions = {
        "has_rows": len(rows) > 0,
        "has_stage_rows": len(stage_rows) >= args.min_stage_rows,
        "has_expected_execution": len(execution_rows) >= args.min_stage_rows,
        "overlap_coverage": (
            len(overlap_rows) >= args.min_stage_rows
            and (len(overlap_rows) / len(execution_rows)
                 if execution_rows else 0.0) >= args.min_overlap_coverage
        ),
        "no_fallback": (
            args.allow_fallback
            or len(fallback_rows) <= args.max_fallback_rows
        ),
        "hidden_fraction": (
            bool(hidden)
            and min(hidden) >= args.min_hidden_fraction
        ),
        "p95_wait_ms": (
            args.max_p95_wait_ms <= 0.0
            or ((p95_wait := percentile(wait_ms, 95)) is not None
                and p95_wait <= args.max_p95_wait_ms)
        ),
        "request_scope_only": (
            args.allow_cross_request_stage
            or len(cross_request_rows) == 0
        ),
        "quality_safe_worker": (
            not args.require_quality_safe_worker
            or len(unsafe_worker_rows) == 0
        ),
        "dependency_stage_safe": (
            args.allow_cross_dependency_stage_batch
            or len(unsafe_dependency_rows) == 0
        ),
    }
    return {
        "trace": str(args.trace),
        "status": "pass" if all(pass_conditions.values()) else "fail",
        "pass_conditions": pass_conditions,
        "thresholds": {
            "min_stage_rows": args.min_stage_rows,
            "min_overlap_coverage": args.min_overlap_coverage,
            "min_hidden_fraction": args.min_hidden_fraction,
            "max_fallback_rows": args.max_fallback_rows,
            "allow_fallback": args.allow_fallback,
            "max_p95_wait_ms": args.max_p95_wait_ms,
            "allow_cross_request_stage": args.allow_cross_request_stage,
            "require_quality_safe_worker": args.require_quality_safe_worker,
            "allow_cross_dependency_stage_batch":
            args.allow_cross_dependency_stage_batch,
        },
        "counts": {
            "rows": len(rows),
            "stage_rows": len(stage_rows),
            "expected_execution_rows": len(execution_rows),
            "overlap_rows": len(overlap_rows),
            "fallback_rows": len(fallback_rows),
            "cross_request_stage_rows": len(cross_request_rows),
            "unsafe_worker_rows": len(unsafe_worker_rows),
            "unsafe_dependency_stage_rows": len(unsafe_dependency_rows),
        },
        "executions": executions,
        "metrics": {
            "overlap_coverage": (
                len(overlap_rows) / len(execution_rows)
                if execution_rows else 0.0
            ),
            "mean_hidden_fraction": mean(hidden) if hidden else None,
            "min_hidden_fraction": min(hidden) if hidden else None,
            "p50_hidden_fraction": percentile(hidden, 50),
            "p95_provider_wait_ms": percentile(wait_ms, 95),
            "p95_provider_ready_ms": percentile(ready_ms, 95),
        },
        "fallback_samples": fallback_rows[:3],
        "cross_request_stage_samples": cross_request_rows[:3],
        "unsafe_worker_samples": unsafe_worker_rows[:3],
        "unsafe_dependency_stage_samples": unsafe_dependency_rows[:3],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-stage-rows", type=int, default=1)
    parser.add_argument("--min-overlap-coverage", type=float, default=1.0)
    parser.add_argument("--min-hidden-fraction", type=float, default=0.5)
    parser.add_argument("--max-fallback-rows", type=int, default=0)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--allow-cross-request-stage", action="store_true")
    parser.add_argument("--allow-cross-dependency-stage-batch",
                        action="store_true")
    parser.add_argument("--require-quality-safe-worker", action="store_true")
    parser.add_argument(
        "--max-p95-wait-ms",
        type=float,
        default=0.0,
        help="Disabled when <=0.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize(load_jsonl(args.trace), args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    raise SystemExit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
