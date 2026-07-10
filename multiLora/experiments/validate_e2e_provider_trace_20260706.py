#!/usr/bin/env python3
"""Validate real E2E edge LoRA provider traces.

This validator is intentionally broader than validate_stage_overlap_trace:
it checks whether the provider path was actually exercised, whether residuals
were request-scope safe, and whether overlap was strong enough to support a
performance claim. Stage-batch/coalesced quality gates remain in the dedicated
stage validator.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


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


def request_ids(row: dict[str, Any]) -> list[str]:
    for key in (
        "request_scope_stage_batch_plan_request_ids",
        "request_ids",
    ):
        raw_ids = row.get(key)
        if isinstance(raw_ids, list):
            return [str(request_id) for request_id in raw_ids]
    cache_scope = row.get("cache_scope")
    if isinstance(cache_scope, str) and cache_scope:
        return cache_scope.split("|")
    return []


def is_provider_event(row: dict[str, Any]) -> bool:
    return (
        "provider_roundtrip_ms" in row
        or bool(row.get("request_scope_grouped_future", False))
        or bool(row.get("request_scope_stage_batch_plan", False))
    )


def is_overlap_event(row: dict[str, Any]) -> bool:
    return (
        bool(row.get("request_scope_overlap_future", False))
        or bool(row.get("request_scope_grouped_future", False))
        or bool(row.get("request_scope_stage_batch_overlap_future", False))
    )


def is_stage_batch_event(row: dict[str, Any]) -> bool:
    return bool(row.get("request_scope_stage_batch_plan", False))


def is_fused_event(row: dict[str, Any]) -> bool:
    return bool(row.get("request_scope_stage_batch_plan_fused", False))


def is_request_scope_safe(row: dict[str, Any]) -> bool:
    if bool(row.get("stale_residual_reused", False)):
        return False
    if bool(row.get("allow_global_cache_scope", False)):
        return False
    if row.get("cache_scope_reuse_allowed") is False:
        return True
    ids = request_ids(row)
    if len(ids) > 1 and not bool(row.get("batch_plan_cross_request", False)):
        return False
    return True


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    provider_rows = [row for row in rows if is_provider_event(row)]
    fallback_rows = [
        row for row in provider_rows
        if bool(row.get("provider_fallback", False))
        or bool(row.get("request_scope_stage_batch_fallback_skip_residual",
                        False))
    ]
    unsafe_scope_rows = [
        row for row in provider_rows
        if not is_request_scope_safe(row)
    ]
    overlap_rows = [row for row in provider_rows if is_overlap_event(row)]
    stage_rows = [row for row in provider_rows if is_stage_batch_event(row)]
    fused_rows = [row for row in provider_rows if is_fused_event(row)]
    roundtrips = [
        value for row in provider_rows
        if (value := numeric(row, "provider_roundtrip_ms")) is not None
    ]
    hidden = [
        value for row in overlap_rows
        if (value := numeric(row, "provider_hidden_fraction")) is not None
    ]
    wait_ms = [
        value for row in overlap_rows
        if (value := numeric(row, "provider_wait_ms")) is not None
    ]
    ports = sorted({
        str(row.get("provider_request_port", row.get("provider_port")))
        for row in provider_rows
        if row.get("provider_request_port", row.get("provider_port")) is not None
    })
    modules = sorted({
        str(row.get("layer_name"))
        for row in provider_rows
        if row.get("layer_name") is not None
    })
    pass_conditions = {
        "has_rows": len(rows) > 0,
        "provider_exercised": len(provider_rows) >= args.min_provider_rows,
        "no_fallback": (
            args.allow_fallback
            or len(fallback_rows) <= args.max_fallback_rows
        ),
        "request_scope_safe": (
            args.allow_unsafe_scope
            or len(unsafe_scope_rows) == 0
        ),
        "overlap_present": (
            not args.require_overlap
            or len(overlap_rows) >= args.min_overlap_rows
        ),
        "overlap_effective": (
            not args.require_effective_overlap
            or (bool(hidden) and min(hidden) >= args.min_hidden_fraction)
        ),
        "fused_present": (
            not args.require_fused
            or len(fused_rows) >= args.min_fused_rows
        ),
        "p95_roundtrip_ms": (
            args.max_p95_roundtrip_ms <= 0.0
            or ((p95_rt := percentile(roundtrips, 95)) is not None
                and p95_rt <= args.max_p95_roundtrip_ms)
        ),
        "p95_wait_ms": (
            args.max_p95_wait_ms <= 0.0
            or ((p95_wait := percentile(wait_ms, 95)) is not None
                and p95_wait <= args.max_p95_wait_ms)
        ),
    }
    return {
        "trace": str(args.trace),
        "status": "pass" if all(pass_conditions.values()) else "fail",
        "pass_conditions": pass_conditions,
        "thresholds": {
            "min_provider_rows": args.min_provider_rows,
            "allow_fallback": args.allow_fallback,
            "max_fallback_rows": args.max_fallback_rows,
            "allow_unsafe_scope": args.allow_unsafe_scope,
            "require_overlap": args.require_overlap,
            "require_effective_overlap": args.require_effective_overlap,
            "min_overlap_rows": args.min_overlap_rows,
            "min_hidden_fraction": args.min_hidden_fraction,
            "require_fused": args.require_fused,
            "min_fused_rows": args.min_fused_rows,
            "max_p95_roundtrip_ms": args.max_p95_roundtrip_ms,
            "max_p95_wait_ms": args.max_p95_wait_ms,
        },
        "counts": {
            "rows": len(rows),
            "provider_rows": len(provider_rows),
            "fallback_rows": len(fallback_rows),
            "unsafe_scope_rows": len(unsafe_scope_rows),
            "overlap_rows": len(overlap_rows),
            "stage_batch_rows": len(stage_rows),
            "fused_rows": len(fused_rows),
            "provider_ports": len(ports),
            "modules": len(modules),
        },
        "metrics": {
            "mean_roundtrip_ms": mean(roundtrips) if roundtrips else None,
            "p95_roundtrip_ms": percentile(roundtrips, 95),
            "max_roundtrip_ms": max(roundtrips) if roundtrips else None,
            "mean_hidden_fraction": mean(hidden) if hidden else None,
            "min_hidden_fraction": min(hidden) if hidden else None,
            "p95_wait_ms": percentile(wait_ms, 95),
        },
        "provider_ports": ports,
        "modules": modules,
        "fallback_samples": fallback_rows[:3],
        "unsafe_scope_samples": unsafe_scope_rows[:3],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-provider-rows", type=int, default=1)
    parser.add_argument("--max-fallback-rows", type=int, default=0)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--allow-unsafe-scope", action="store_true")
    parser.add_argument("--require-overlap", action="store_true")
    parser.add_argument("--require-effective-overlap", action="store_true")
    parser.add_argument("--min-overlap-rows", type=int, default=1)
    parser.add_argument("--min-hidden-fraction", type=float, default=0.5)
    parser.add_argument("--require-fused", action="store_true")
    parser.add_argument("--min-fused-rows", type=int, default=1)
    parser.add_argument("--max-p95-roundtrip-ms", type=float, default=0.0)
    parser.add_argument("--max-p95-wait-ms", type=float, default=0.0)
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
