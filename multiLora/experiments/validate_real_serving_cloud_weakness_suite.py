#!/usr/bin/env python3
"""Validate real-serving cloud weakness suite coverage and metric columns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import math


REQUIRED_ROW_FIELDS = {
    "mode",
    "adapter_count",
    "workload",
    "request_rate",
    "cloud_cache_slots",
    "edge_cache_slots",
    "completed",
    "failed",
    "throughput_req_s",
    "slo_attainment",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_e2e_ms",
    "p95_e2e_ms",
    "p99_e2e_ms",
    "mean_tpot_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "cache_hit_rate",
    "adapter_load_events",
    "edge_adapter_load_events",
    "mean_adapter_load_path_ms",
    "p95_adapter_load_path_ms",
    "mean_edge_residual_ttft_ms",
    "p95_edge_residual_ttft_ms",
    "mean_edge_residual_tpot_ms",
    "p95_edge_residual_tpot_ms",
    "estimated_cloud_total_memory_gib",
    "estimated_edge_adapter_memory_gib",
    "privacy_exposure",
    "source",
}

OVERLAP_ROW_FIELDS = {
    "mean_raw_edge_residual_ttft_ms",
    "p95_raw_edge_residual_ttft_ms",
    "mean_raw_edge_residual_tpot_ms",
    "p95_raw_edge_residual_tpot_ms",
    "mean_edge_overlap_ttft_hidden_ms",
    "p95_edge_overlap_ttft_hidden_ms",
    "mean_edge_overlap_ttft_hidden_fraction",
    "mean_edge_overlap_tpot_hidden_ms",
    "p95_edge_overlap_tpot_hidden_ms",
    "mean_edge_overlap_tpot_hidden_fraction",
}

TPOT_OPT_ROW_FIELDS = {
    "mean_tpot_ms_token_based",
    "p95_tpot_ms_token_based",
    "p99_tpot_ms_token_based",
    "mean_e2e_ms_token_based",
    "p95_e2e_ms_token_based",
    "p99_e2e_ms_token_based",
    "mean_raw_edge_residual_tpot_per_token_ms",
    "p95_raw_edge_residual_tpot_per_token_ms",
    "mean_edge_residual_tpot_per_token_ms",
    "p95_edge_residual_tpot_per_token_ms",
    "mean_edge_tpot_remote_multiplier",
    "p95_edge_tpot_remote_multiplier",
    "mean_generated_token_count",
    "p95_generated_token_count",
    "mean_raw_edge_residual_tpot_per_generated_token_ms",
    "p95_raw_edge_residual_tpot_per_generated_token_ms",
    "mean_edge_residual_tpot_per_generated_token_ms",
    "p95_edge_residual_tpot_per_generated_token_ms",
    "mean_edge_tpot_remote_multiplier_token_based",
    "p95_edge_tpot_remote_multiplier_token_based",
}

FINITE_NUMERIC_FIELDS = {
    "completed",
    "failed",
    "throughput_req_s",
    "slo_attainment",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_e2e_ms",
    "p95_e2e_ms",
    "p99_e2e_ms",
    "mean_tpot_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "mean_tpot_ms_token_based",
    "p95_tpot_ms_token_based",
    "p99_tpot_ms_token_based",
    "mean_e2e_ms_token_based",
    "p95_e2e_ms_token_based",
    "p99_e2e_ms_token_based",
    "mean_edge_residual_ttft_ms",
    "p95_edge_residual_ttft_ms",
    "mean_edge_residual_tpot_ms",
    "p95_edge_residual_tpot_ms",
    "mean_generated_token_count",
    "p95_generated_token_count",
    "mean_edge_tpot_remote_multiplier_token_based",
    "p95_edge_tpot_remote_multiplier_token_based",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_from_matrix(matrix: dict[str, Any]) -> dict[str, int]:
    scenario_count = (
        len(matrix["adapter_counts"])
        * len(matrix["workloads"])
        * len(matrix["request_rates"])
        * len(matrix["cloud_cache_slots"])
        * len(matrix["edge_cache_slots"])
    )
    mode_count = len(matrix["modes"])
    comparison_count = (
        scenario_count
        if {
            "all_cloud_hot",
            "all_cloud_cache_limited",
            "ours_edge_owned",
        }.issubset(set(matrix["modes"]))
        else 0
    )
    return {
        "scenarios": scenario_count,
        "commands": scenario_count * mode_count,
        "modes": mode_count,
        "comparisons": comparison_count,
    }


def validate_dry_run(data: dict[str, Any], *, strict_full_matrix: bool) -> list[str]:
    errors: list[str] = []
    matrix = data.get("matrix")
    if not isinstance(matrix, dict):
        return ["missing matrix metadata"]
    expected = expected_from_matrix(matrix)
    commands = data.get("commands", [])
    if len(commands) != expected["commands"]:
        errors.append(
            f"commands count {len(commands)} != expected {expected['commands']}"
        )
    joined = "\n".join(commands)
    required_fragments = [
        f"--workload {workload}" for workload in matrix["workloads"]
    ]
    required_fragments.extend(
        f"--cloud-cache-slots {slots}"
        for slots in matrix["cloud_cache_slots"]
    )
    required_fragments.extend(
        f"--edge-cache-slots {slots}"
        for slots in matrix["edge_cache_slots"]
    )
    required_fragments.extend(
        f"--mode {mode}" for mode in matrix["modes"]
    )
    if strict_full_matrix:
        required_fragments.extend([
            "--workload zipf",
            "--workload hot_cold",
            "--cloud-cache-slots 2",
            "--cloud-cache-slots 8",
            "--edge-cache-slots 2",
            "--edge-cache-slots 8",
            "_c2_e2_",
            "_c8_e8_",
        ])
    for fragment in required_fragments:
        if fragment not in joined:
            errors.append(f"missing command fragment: {fragment}")
    if data.get("edge_residual_cost_ms", 0.0) <= 0.0:
        errors.append("edge_residual_cost_ms must be positive for target runs")
    return errors


def validate_actual_run(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    matrix = data.get("matrix")
    if not isinstance(matrix, dict):
        return ["missing matrix metadata"]
    expected = expected_from_matrix(matrix)
    rows = data.get("rows", [])
    comparisons = data.get("comparisons", [])
    aggregate = data.get("aggregate", {})
    if len(rows) != expected["commands"]:
        errors.append(f"rows count {len(rows)} != expected {expected['commands']}")
    if len(comparisons) != expected["comparisons"]:
        errors.append(
            f"comparisons count {len(comparisons)} != expected "
            f"{expected['comparisons']}"
        )
    if aggregate.get("scenarios") != expected["comparisons"]:
        errors.append(
            f"aggregate scenarios {aggregate.get('scenarios')} != expected "
            f"{expected['comparisons']}"
        )
    required_fields = set(REQUIRED_ROW_FIELDS)
    if float(data.get("edge_overlap_lead_ms", 0.0)) > 0.0:
        required_fields.update(OVERLAP_ROW_FIELDS)
    if int(data.get("edge_tpot_remote_every_n_tokens", 1)) > 1:
        required_fields.update(TPOT_OPT_ROW_FIELDS)
    for idx, row in enumerate(rows):
        missing = required_fields - set(row)
        if missing:
            errors.append(f"row {idx} missing fields: {sorted(missing)}")
        for field in FINITE_NUMERIC_FIELDS & set(row):
            value = float(row[field])
            if not math.isfinite(value):
                errors.append(f"row {idx} field {field} is not finite: {value}")
        if int(row.get("failed", 0)) != 0:
            errors.append(f"row {idx} failed requests: {row.get('failed')}")
        if int(row.get("completed", 0)) <= 0:
            errors.append(f"row {idx} completed must be positive")
        if float(row.get("throughput_req_s", 0.0)) <= 0.0:
            errors.append(f"row {idx} throughput_req_s must be positive")
        if float(row.get("p95_edge_overlap_ttft_hidden_ms", 0.0)) > float(
            row.get("p95_raw_edge_residual_ttft_ms", 0.0)
        ):
            errors.append(f"row {idx} TTFT hidden exceeds raw residual")
        if float(row.get("p95_edge_overlap_tpot_hidden_ms", 0.0)) > float(
            row.get("p95_raw_edge_residual_tpot_ms", 0.0)
        ):
            errors.append(f"row {idx} TPOT hidden exceeds raw residual")
        tpot_multiplier = float(row.get("p95_edge_tpot_remote_multiplier", 0.0))
        if tpot_multiplier < 0.0 or tpot_multiplier > 1.0:
            errors.append(
                f"row {idx} p95_edge_tpot_remote_multiplier out of range"
            )
        token_tpot_multiplier = float(row.get(
            "p95_edge_tpot_remote_multiplier_token_based",
            tpot_multiplier,
        ))
        if token_tpot_multiplier < 0.0 or token_tpot_multiplier > 1.0:
            errors.append(
                "row "
                f"{idx} p95_edge_tpot_remote_multiplier_token_based out of range"
            )
    return errors


def validate(path: Path, *, strict_full_matrix: bool = False) -> dict[str, Any]:
    data = load_json(path)
    matrix = data.get("matrix", {})
    expected = expected_from_matrix(matrix) if isinstance(matrix, dict) else {}
    errors = (
        validate_dry_run(data, strict_full_matrix=strict_full_matrix)
        if data.get("dry_run")
        else validate_actual_run(data)
    )
    return {
        "input": str(path),
        "dry_run": bool(data.get("dry_run")),
        "expected": expected,
        "actual": {
            "commands": len(data.get("commands", [])),
            "rows": len(data.get("rows", [])),
            "comparisons": len(data.get("comparisons", [])),
        },
        "valid": not errors,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite_json")
    parser.add_argument("--output")
    parser.add_argument("--strict-full-matrix", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate(
        Path(args.suite_json),
        strict_full_matrix=args.strict_full_matrix,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
