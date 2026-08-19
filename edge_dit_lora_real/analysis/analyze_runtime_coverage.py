#!/usr/bin/env python3
"""Summarize real batch, resolution, and tensor-signature coverage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/summary/runtime_coverage_20260813.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _load_result(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def build_report(raw_root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    signature_counts: Counter[str] = Counter()
    signature_sources: dict[str, set[str]] = {}
    actual_batch_counts: Counter[int] = Counter()
    resolution_counts: Counter[str] = Counter()
    scheduler_batch_counts: Counter[int] = Counter()
    remote_signature_counts: Counter[str] = Counter()
    remote_modules: Counter[str] = Counter()
    local_signature_counts: Counter[str] = Counter()
    local_modules: Counter[str] = Counter()
    local_event_count = 0
    failure_counts: Counter[str] = Counter()
    topology_runs: list[dict[str, Any]] = []

    for result_path in sorted(raw_root.rglob("result.json")):
        result = _load_result(result_path)
        if result is None:
            continue
        telemetry_dir = result_path.parent / "telemetry"
        dit_rows = _read_jsonl(telemetry_dir / "dit_events.jsonl")
        lora_rows = _read_jsonl(telemetry_dir / "lora_events.jsonl")
        scheduler_rows = _read_jsonl(telemetry_dir / "scheduler_events.jsonl")
        actual_batches = [
            int(row["actual_batch_size"])
            for row in dit_rows
            if row.get("event") == "dit_step_start"
            and row.get("actual_batch_size") is not None
        ]
        latent_signatures = [
            str((row.get("latents") or {}).get("tensor_signature"))
            for row in dit_rows
            if row.get("event") == "dit_step_start"
            and (row.get("latents") or {}).get("tensor_signature")
        ]
        noise_signatures = [
            str((row.get("noise_pred") or {}).get("tensor_signature"))
            for row in dit_rows
            if row.get("event") == "dit_step_end"
            and (row.get("noise_pred") or {}).get("tensor_signature")
        ]
        runtime_signatures = latent_signatures + noise_signatures
        for signature in runtime_signatures:
            signature_counts[signature] += 1
            signature_sources.setdefault(signature, set()).add(str(result_path))
        for batch in actual_batches:
            actual_batch_counts[batch] += 1
        for row in scheduler_rows:
            if row.get("event") != "scheduler_wave":
                continue
            active = row.get("active_requests")
            if active is not None:
                scheduler_batch_counts[int(active)] += 1
        path_text = str(result_path)
        topology = result.get("topology")
        if isinstance(topology, dict):
            topology_runs.append(
                {
                    "path": path_text,
                    "topology": topology,
                    "success": result.get("all_measured_success", result.get("success")),
                    "failure_stage": result.get("failure_stage"),
                    "completed_replica_ids": result.get("completed_replica_ids", []),
                }
            )
        height = result.get("resolved_config", {}).get("height")
        width = result.get("resolved_config", {}).get("width")
        resolution = f"{height}x{width}" if height and width else "NOT RECORDED"
        resolution_counts[resolution] += 1
        remote_rows = [
            row for row in lora_rows if row.get("event") == "edge_lora_residual"
        ]
        for row in remote_rows:
            tensor = row.get("input_tensor") or {}
            signature = tensor.get("tensor_signature")
            if signature:
                remote_signature_counts[str(signature)] += 1
            module = row.get("module_name")
            if module:
                remote_modules[str(module)] += 1
        local_rows = [
            row
            for row in lora_rows
            if row.get("event") == "lora_batch_slot_applied"
        ]
        local_event_count += len(local_rows)
        for row in local_rows:
            tensor = row.get("input_tensor") or {}
            signature = tensor.get("tensor_signature")
            if signature:
                local_signature_counts[str(signature)] += 1
            module = row.get("module_name")
            if module:
                local_modules[str(module)] += 1
        errors = [
            str(error)
            for measured in result.get("measured_runs", [])
            for error in measured.get("errors", [])
        ]
        for error in errors:
            failure_counts[error.split(":", 1)[0]] += 1
        success = result.get("all_measured_success", result.get("success"))
        results.append(
            {
                "path": path_text,
                "success": success,
                "actual_batch_sizes": sorted(set(actual_batches)),
                "runtime_signature_count": len(set(runtime_signatures)),
                "remote_rpc_event_count": len(remote_rows),
                "local_lora_slot_event_count": len(local_rows),
                "local_lora_activation_signature_count": len(
                    {
                        str((row.get("input_tensor") or {}).get("tensor_signature"))
                        for row in local_rows
                        if (row.get("input_tensor") or {}).get("tensor_signature")
                    }
                ),
                "resolution": resolution,
                "peak_active_requests": result.get("peak_active_requests"),
                "peak_waiting_requests": result.get("peak_waiting_requests"),
                "failure_types": sorted({error.split(":", 1)[0] for error in errors}),
            }
        )

    return {
        "provenance": "[Measured] from existing result.json and telemetry JSONL",
        "status": "MEASURED_COVERAGE_SUMMARY",
        "raw_root": str(raw_root),
        "result_count": len(results),
        "successful_result_count": sum(row["success"] is True for row in results),
        "failed_result_count": sum(row["success"] is False for row in results),
        "runtime_signature_count": len(signature_counts),
        "runtime_signatures": [
            {"signature": key, "event_count": value, "source_count": len(signature_sources[key])}
            for key, value in sorted(signature_counts.items())
        ],
        "remote_runtime_signatures": dict(sorted(remote_signature_counts.items())),
        "remote_runtime_module_count": len(remote_modules),
        "remote_runtime_modules_top": remote_modules.most_common(20),
        "local_lora_slot_event_count": local_event_count,
        "local_lora_activation_signature_count": len(local_signature_counts),
        "local_lora_activation_signatures": dict(sorted(local_signature_counts.items())),
        "local_lora_modules_top": local_modules.most_common(20),
        "local_lora_activation_metadata_note": (
            "Older lora_batch_slot_applied events may omit input_tensor. "
            "Future formal runs emit runtime-derived input and output metadata."
        ),
        "actual_batch_size_event_counts": dict(sorted(actual_batch_counts.items())),
        "scheduler_active_request_event_counts": dict(sorted(scheduler_batch_counts.items())),
        "resolution_result_counts": dict(sorted(resolution_counts.items())),
        "failure_type_counts": dict(sorted(failure_counts.items())),
        "topology_runs": topology_runs,
        "c_peak": {
            "status": "PARTIAL_MEASURED",
            "reason": (
                "A bounded single-GPU client-concurrency run and a DP4 startup-boundary "
                "attempt exist, but no adaptive C_peak matrix or successful multi-GPU "
                "C_peak run exists."
            ),
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "results/raw")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build_report(args.raw_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
