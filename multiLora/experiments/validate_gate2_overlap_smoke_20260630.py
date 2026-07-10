#!/usr/bin/env python3
"""Validate a minimal measured Gate 2 overlap smoke run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "completed",
    "failed",
    "mean_raw_edge_residual_ttft_ms",
    "p95_raw_edge_residual_ttft_ms",
    "mean_edge_overlap_ttft_hidden_ms",
    "p95_edge_overlap_ttft_hidden_ms",
    "mean_edge_residual_ttft_ms",
    "p95_edge_residual_ttft_ms",
    "mean_raw_edge_residual_tpot_ms",
    "p95_raw_edge_residual_tpot_ms",
    "mean_edge_overlap_tpot_hidden_ms",
    "p95_edge_overlap_tpot_hidden_ms",
    "mean_edge_residual_tpot_ms",
    "p95_edge_residual_tpot_ms",
    "p95_ttft_ms",
    "p95_tpot_ms",
    "p95_e2e_ms",
    "slo_attainment",
    "privacy_exposure",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def close_enough(actual: float, expected: float, tolerance: float) -> bool:
    return abs(actual - expected) <= tolerance


def validate(
    data: dict[str, Any],
    *,
    expected_raw_ms: float,
    expected_visible_ms: float,
    expected_hidden_ms: float,
    tolerance_ms: float,
) -> dict[str, Any]:
    errors: list[str] = []
    rows = data.get("rows", [])
    if len(rows) != 1:
        errors.append(f"expected exactly one smoke row, got {len(rows)}")
        row: dict[str, Any] = {}
    else:
        row = rows[0]

    missing = REQUIRED_FIELDS - set(row)
    if missing:
        errors.append(f"row missing fields: {sorted(missing)}")

    if row:
        if int(row.get("completed", 0)) <= 0:
            errors.append("completed must be positive")
        if int(row.get("failed", 0)) != 0:
            errors.append("failed must be 0")
        for key in [
            "p95_raw_edge_residual_ttft_ms",
            "p95_raw_edge_residual_tpot_ms",
        ]:
            if not close_enough(float(row.get(key, -1.0)),
                                expected_raw_ms, tolerance_ms):
                errors.append(
                    f"{key}={row.get(key)} != expected {expected_raw_ms}"
                )
        for key in [
            "p95_edge_overlap_ttft_hidden_ms",
            "p95_edge_overlap_tpot_hidden_ms",
        ]:
            if not close_enough(float(row.get(key, -1.0)),
                                expected_hidden_ms, tolerance_ms):
                errors.append(
                    f"{key}={row.get(key)} != expected {expected_hidden_ms}"
                )
        for key in [
            "p95_edge_residual_ttft_ms",
            "p95_edge_residual_tpot_ms",
        ]:
            if not close_enough(float(row.get(key, -1.0)),
                                expected_visible_ms, tolerance_ms):
                errors.append(
                    f"{key}={row.get(key)} != expected {expected_visible_ms}"
                )
        if float(row.get("privacy_exposure", 1.0)) != 0.0:
            errors.append("privacy_exposure must be 0.0 for ours_edge_owned")

    return {
        "input": data.get("date", ""),
        "valid": not errors,
        "errors": errors,
        "summary": {
            "completed": row.get("completed"),
            "p95_ttft_ms": row.get("p95_ttft_ms"),
            "p95_tpot_ms": row.get("p95_tpot_ms"),
            "p95_e2e_ms": row.get("p95_e2e_ms"),
            "p95_raw_edge_residual_ttft_ms": row.get(
                "p95_raw_edge_residual_ttft_ms"
            ),
            "p95_edge_overlap_ttft_hidden_ms": row.get(
                "p95_edge_overlap_ttft_hidden_ms"
            ),
            "p95_edge_residual_ttft_ms": row.get(
                "p95_edge_residual_ttft_ms"
            ),
            "slo_attainment": row.get("slo_attainment"),
            "privacy_exposure": row.get("privacy_exposure"),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite_json")
    parser.add_argument("--output")
    parser.add_argument("--expected-raw-ms", type=float, default=57.71158255)
    parser.add_argument("--expected-visible-ms", type=float, default=20.0)
    parser.add_argument("--expected-hidden-ms", type=float, default=37.71158255)
    parser.add_argument("--tolerance-ms", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate(
        load(Path(args.suite_json)),
        expected_raw_ms=args.expected_raw_ms,
        expected_visible_ms=args.expected_visible_ms,
        expected_hidden_ms=args.expected_hidden_ms,
        tolerance_ms=args.tolerance_ms,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
