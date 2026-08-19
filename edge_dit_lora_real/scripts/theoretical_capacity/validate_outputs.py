#!/usr/bin/env python3
"""Validate required outputs, schema, finite values, and core invariants."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import OUTPUT_ROOT, write_json


REQUIRED = [
    "assumptions.json", "benefit_hypotheses.json", "lora_inventory.csv",
    "memory_measurements.json", "vram_breakdown.json", "lora_cache_capacity.json",
    "vram_value_allocation.json", "cache_workload_trace.jsonl", "cache_benefit.json",
    "offload_communication.json", "throughput_600s.json", "efficiency_gain.json",
    "request_capability_matrix.csv", "cost_energy_10_requests.json",
    "technical_points.md", "summary.json", "report.md",
    "plots/cache_capacity.png", "plots/vram_value.png", "plots/cache_benefit.png",
    "plots/throughput_600s.png", "plots/efficiency_gain.png",
    "plots/cost_energy_10_requests.png",
]


def _walk(value: object, path: str, errors: list[str]) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"non-finite value: {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _walk(item, f"{path}.{key}", errors)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk(item, f"{path}[{index}]", errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors = []
    for name in REQUIRED:
        path = OUTPUT_ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty: {name}")
    json_files = list(OUTPUT_ROOT.glob("*.json"))
    for path in json_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            errors.append(f"invalid JSON {path.name}: {error}")
            continue
        _walk(payload, path.name, errors)
    if (OUTPUT_ROOT / "summary.json").is_file():
        summary = json.loads((OUTPUT_ROOT / "summary.json").read_text())
        for key in ["model", "hardware", "network", "cache_capacity", "offload", "ten_request_accounting", "conclusions"]:
            if key not in summary:
                errors.append(f"summary missing {key}")
        fixed = summary.get("ten_request_accounting", {}).get("pure_cloud", {}).get("billable_gpu_hour_fixed_window")
        if fixed is None or abs(fixed - 2 / 3) > 1e-9:
            errors.append("fixed-window GPU-hour is not 0.666667")
    capacity_path = OUTPUT_ROOT / "lora_cache_capacity.json"
    if capacity_path.is_file():
        capacity = json.loads(capacity_path.read_text())
        for mode, row in capacity.items():
            for stat, number in row["capacities"].items():
                if not isinstance(number, int) or number < 0:
                    errors.append(f"invalid capacity {mode}.{stat}")
        replicated = capacity["rtx5090_cluster_replicated"]["capacities"]
        single = capacity["rtx5090_single"]["capacities"]
        sharded = capacity["rtx5090_cluster_sharded"]["capacities"]
        if replicated != single:
            errors.append("replicated capacity must equal single-GPU distinct capacity")
        if any(sharded[key] != 4 * single[key] for key in single):
            errors.append("sharded capacity must equal 4x single-GPU capacity")
    result = {"status": "passed" if not errors else "failed", "errors": errors, "checked_files": len(REQUIRED)}
    write_json(OUTPUT_ROOT / "validation.json", result)
    summary_path = OUTPUT_ROOT / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        summary["validation"] = result
        write_json(summary_path, summary)
    if errors:
        raise SystemExit("\n".join(errors))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
