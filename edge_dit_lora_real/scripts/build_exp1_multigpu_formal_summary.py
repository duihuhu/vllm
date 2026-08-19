#!/usr/bin/env python3
"""Build per-topology Exp1 multi-GPU tables and formal burst figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from build_exp1_formal_burst_summary import _gib, _load_result, _plot
from experiment_common import RESULTS_ROOT, write_json


SUMMARY_ROOT = RESULTS_ROOT / "summary"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_result_path(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    result_path = Path(raw_path)
    if result_path.is_file():
        return result_path
    marker = "/edge_dit_lora_real/"
    if marker in raw_path:
        local_path = PROJECT_ROOT / raw_path.split(marker, maxsplit=1)[1]
        if local_path.is_file():
            return local_path
    return result_path


def _row(manifest: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    result_path = _resolve_result_path(cell.get("result_path"))
    result = _load_result(result_path) if result_path else None
    burst = result.get("burst_lifecycle", {}) if result else {}
    topology = result.get("topology") if result else manifest.get("topology", {})
    return {
        "matrix_id": manifest["matrix_id"],
        "topology": topology.get("name"),
        "num_replicas": topology.get("num_replicas"),
        "tensor_parallel_size": topology.get("tensor_parallel_size"),
        "devices": topology.get("devices"),
        "resident_lora_count": cell["resident_lora_count"],
        "configured_max_batch_size": cell[
            "configured_max_batch_size_per_replica"
        ],
        "return_code": cell.get("return_code"),
        "result_path": str(result_path) if result_path else None,
        "all_measured_success": (
            result.get("all_measured_success") if result else False
        ),
        "peak_hbm_per_gpu_gib": _gib(
            result.get("peak_cuda_max_allocated_bytes") if result else None
        ),
        "makespan_ms": burst.get("makespan_ms"),
        "p95_request_latency_ms": burst.get("p95_request_latency_ms"),
        "aggregate_throughput_images_per_s": (
            result.get("throughput_images_per_s") if result else None
        ),
        "completed_request_count": burst.get("completed_request_count", 0),
        "failed_request_count": burst.get("failed_request_count", 0),
        "peak_active_requests": result.get("peak_active_requests") if result else None,
        "peak_waiting_requests": (
            result.get("peak_waiting_requests") if result else None
        ),
        "global_peak_active_requests": (
            result.get("global_peak_active_requests") if result else None
        ),
        "global_peak_waiting_requests": (
            result.get("global_peak_waiting_requests") if result else None
        ),
        "scheduler_wave_count": result.get("scheduler_wave_count") if result else None,
        "swap_in_count": (
            result.get("mixed_lora_gpu_slot_swap_in_count") if result else 0
        ),
        "swap_out_count": (
            result.get("mixed_lora_gpu_slot_swap_out_count") if result else 0
        ),
        "swap_in_latency": (
            result.get("mixed_lora_gpu_slot_swap_in_latency") if result else None
        ),
        "swap_cycle_latency": (
            result.get("mixed_lora_gpu_slot_swap_cycle_latency")
            if result
            else None
        ),
        "cache_add_latency": (
            result.get("mixed_lora_cache_add_latency") if result else None
        ),
        "gpu_preload_latency": (
            result.get("mixed_lora_gpu_preload_latency") if result else None
        ),
        "requested_distinct_lora_count": (
            result.get("mixed_lora_requested_distinct_count")
            if result
            else None
        ),
        "instrumentation_errors": (
            result.get("instrumentation_errors") if result else ["result.json missing"]
        ),
        "error": (
            result.get("mixed_lora_validation_error")
            if result
            else "result.json missing"
        ),
    }


def _write_manifest_summary(manifest_path: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [_row(manifest, cell) for cell in manifest["cells"]]
    output_prefix = SUMMARY_ROOT / f"{manifest['matrix_id']}_summary"
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")
    fieldnames = list(rows[0]) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    topology_name = str(manifest["topology"]["name"])
    figure_paths = {
        "peak_hbm_per_gpu": SUMMARY_ROOT
        / f"{manifest['matrix_id']}_peak_hbm_per_gpu.png",
        "all_cloud_makespan": SUMMARY_ROOT
        / f"{manifest['matrix_id']}_all_cloud_makespan.png",
        "aggregate_throughput": SUMMARY_ROOT
        / f"{manifest['matrix_id']}_aggregate_throughput.png",
    }
    plot_specs = {
        "peak_hbm_per_gpu": (
            "peak_hbm_per_gpu_gib",
            "Peak allocated HBM per GPU (GiB)",
        ),
        "all_cloud_makespan": (
            "makespan_ms",
            "All-Cloud 30-request burst makespan (ms)",
        ),
        "aggregate_throughput": (
            "aggregate_throughput_images_per_s",
            "Aggregate throughput (images/s)",
        ),
    }
    figures: dict[str, str | None] = {}
    for name, (value_key, ylabel) in plot_specs.items():
        if any(
            row["all_measured_success"] and row.get(value_key) is not None
            for row in rows
        ):
            _plot(
                rows,
                value_key,
                ylabel,
                figure_paths[name],
                title=f"{topology_name}: Exp1 formal 30-request all-cloud burst",
            )
            figures[name] = str(figure_paths[name])
        else:
            figures[name] = None
    valid_rows = [row for row in rows if row["all_measured_success"]]
    write_json(
        json_path,
        {
            "manifest": str(manifest_path),
            "topology": manifest["topology"],
            "row_count": len(rows),
            "successful_cell_count": len(valid_rows),
            "failed_or_unvalidated_cell_count": len(rows) - len(valid_rows),
            "rows": rows,
            "figures": figures,
        },
    )
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    for manifest_path in args.manifests:
        print(_write_manifest_summary(manifest_path))


if __name__ == "__main__":
    main()
