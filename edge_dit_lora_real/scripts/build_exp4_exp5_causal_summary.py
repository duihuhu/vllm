#!/usr/bin/env python3
"""Build Exp4 capacity and Exp5 warm/cold causal summaries and figures."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from experiment_common import RESULTS_ROOT, write_json


SUMMARY_ROOT = RESULTS_ROOT / "summary"
PLOTTING_STATUS = "not_attempted"


def _pyplot() -> Any | None:
    """Return pyplot when available without blocking tabular summaries."""
    global PLOTTING_STATUS
    try:
        import matplotlib.pyplot as pyplot
    except ImportError:
        PLOTTING_STATUS = "matplotlib_unavailable"
        return None
    PLOTTING_STATUS = "available"
    return pyplot


def _resolve(path: str | None) -> Path | None:
    if not path:
        return None
    candidate = Path(path)
    prefix = Path("/workspace/edge_dit_lora_real")
    if candidate.is_absolute() and str(candidate).startswith(str(prefix)):
        return Path(str(candidate).replace(str(prefix), "/home/hucc/cyn/vllm/edge_dit_lora_real", 1))
    return candidate


def _load_result(path: str | None) -> dict[str, Any] | None:
    resolved = _resolve(path)
    if resolved is None or not resolved.is_file():
        return None
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _snapshot_values(value: Any) -> list[int]:
    if isinstance(value, dict):
        item = value.get("cuda_max_allocated_bytes")
        return [int(item)] if isinstance(item, (int, float)) else []
    if isinstance(value, list):
        values: list[int] = []
        for child in value:
            values.extend(_snapshot_values(child))
        return values
    return []


def _peak_hbm_gib(result: dict[str, Any]) -> float | None:
    values = _snapshot_values(result.get("after_measured_hbm_by_replica"))
    if not values:
        values = _snapshot_values(result.get("after_measured_hbm"))
    return max(values) / (1024**3) if values else None


def _burst(result: dict[str, Any]) -> dict[str, Any]:
    value = result.get("burst_lifecycle")
    return value if isinstance(value, dict) else {}


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _capacity_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in manifest["cells"]:
        result = _load_result(cell.get("result_path"))
        burst = _burst(result) if result else {}
        rows.append(
            {
                "topology": cell.get("topology"),
                "placement": cell.get("placement"),
                "phase": cell.get("phase"),
                "configured_max_batch_size": cell.get("configured_max_batch_size"),
                "client_concurrency": cell.get("client_concurrency"),
                "return_code": cell.get("return_code"),
                "all_measured_success": bool(result and result.get("all_measured_success") is True),
                "peak_hbm_per_gpu_gib": _peak_hbm_gib(result) if result else None,
                "throughput_images_per_s": result.get("throughput_images_per_s") if result else None,
                "makespan_ms": burst.get("makespan_ms"),
                "p95_request_latency_ms": burst.get("p95_request_latency_ms"),
                "peak_active_requests": result.get("global_peak_active_requests") if result else None,
                "peak_waiting_requests": result.get("global_peak_waiting_requests") if result else None,
                "swap_in_count": result.get("mixed_lora_gpu_slot_swap_in_count", 0) if result else None,
                "result_path": cell.get("result_path"),
            }
        )
    return rows


def _capacity_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["topology"]), str(row["placement"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (topology, placement), group in sorted(groups.items()):
        batches = [
            row for row in group
            if row["phase"] == "batch_search" and row["all_measured_success"]
        ]
        bmax = max((int(row["configured_max_batch_size"]) for row in batches), default=None)
        concurrency = [
            row for row in group
            if row["phase"] == "concurrency_search" and row["all_measured_success"]
        ]
        cpeak = max((int(row["client_concurrency"]) for row in concurrency), default=None)
        selected = next(
            (
                row
                for row in group
                if row["phase"] == "final_selected"
                and row["all_measured_success"]
                and row["configured_max_batch_size"] == bmax
                and row["client_concurrency"] == cpeak
            ),
            None,
        )
        if selected is None:
            selected = next(
                (row for row in concurrency if row["client_concurrency"] == cpeak),
                None,
            )
        if selected is None and bmax is not None:
            selected = next(
                (row for row in batches if row["configured_max_batch_size"] == bmax),
                None,
            )
        summary.append(
            {
                "topology": topology,
                "placement": placement,
                "bmax": bmax,
                "cpeak": cpeak,
                "throughput_images_per_s": selected.get("throughput_images_per_s") if selected else None,
                "p95_request_latency_ms": selected.get("p95_request_latency_ms") if selected else None,
                "peak_hbm_per_gpu_gib": selected.get("peak_hbm_per_gpu_gib") if selected else None,
                "valid_batch_cells": len(batches),
                "valid_concurrency_cells": len(concurrency),
                "status": "MEASURED" if selected else "NOT MEASURED",
            }
        )
    return summary


def _exp5_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in manifest["cells"]:
        result = _load_result(cell.get("result_path"))
        burst = _burst(result) if result else {}
        rows.append(
            {
                "topology": cell.get("topology"),
                "state": cell.get("state"),
                "repeat_index": cell.get("repeat_index"),
                "is_warmup": cell.get("is_warmup"),
                "all_measured_success": bool(result and result.get("all_measured_success") is True),
                "mean_elapsed_ms": result.get("mean_elapsed_ms") if result else None,
                "makespan_ms": burst.get("makespan_ms"),
                "p95_request_latency_ms": burst.get("p95_request_latency_ms"),
                "swap_in_count": result.get("mixed_lora_gpu_slot_swap_in_count", 0) if result else None,
                "swap_out_count": result.get("mixed_lora_gpu_slot_swap_out_count", 0) if result else None,
                "peak_hbm_per_gpu_gib": _peak_hbm_gib(result) if result else None,
                "result_path": cell.get("result_path"),
            }
        )
    return rows


def _exp5_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row["is_warmup"] and row["all_measured_success"]:
            groups[(str(row["topology"]), str(row["state"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (topology, state), group in sorted(groups.items()):
        latency = [float(row["makespan_ms"]) for row in group if row["makespan_ms"] is not None]
        summary.append(
            {
                "topology": topology,
                "state": state,
                "measured_replicates": len(group),
                "median_makespan_ms": statistics.median(latency) if latency else None,
                "mean_makespan_ms": statistics.fmean(latency) if latency else None,
                "median_swap_in_count": statistics.median(
                    [int(row["swap_in_count"] or 0) for row in group]
                ),
                "median_swap_out_count": statistics.median(
                    [int(row["swap_out_count"] or 0) for row in group]
                ),
                "status": "MEASURED" if latency else "NOT MEASURED",
            }
        )
    return summary


def _plot_capacity(rows: list[dict[str, Any]], output: Path) -> bool:
    measured = [row for row in rows if row["status"] == "MEASURED"]
    if not measured:
        return False
    pyplot = _pyplot()
    if pyplot is None:
        return False
    labels = [f"{row['topology']}\n{row['placement']}" for row in measured]
    figure, axes = pyplot.subplots(1, 3, figsize=(14, 4))
    for axis, key, title in zip(
        axes,
        ("bmax", "cpeak", "throughput_images_per_s"),
        ("Stable Bmax", "Stable Cpeak", "Throughput (images/s)"),
    ):
        values = [row[key] if row[key] is not None else 0 for row in measured]
        axis.bar(labels, values)
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=30)
    figure.suptitle("Exp4: Multi-GPU placement capacity comparison")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    pyplot.close(figure)
    return True


def _plot_exp5(rows: list[dict[str, Any]], output: Path) -> bool:
    measured = [row for row in rows if row["status"] == "MEASURED"]
    if not measured:
        return False
    pyplot = _pyplot()
    if pyplot is None:
        return False
    figure, axis = pyplot.subplots(figsize=(10, 5))
    labels = [f"{row['topology']}\n{row['state']}" for row in measured]
    values = [row["median_makespan_ms"] for row in measured]
    axis.bar(labels, values)
    axis.set_ylabel("Median 32-request makespan (ms)")
    axis.set_title("Exp5: Multi-GPU warm/cold/loading-state latency")
    axis.tick_params(axis="x", labelrotation=30)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    pyplot.close(figure)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp4_manifest", type=Path)
    parser.add_argument("exp5_manifest", type=Path)
    args = parser.parse_args()

    exp4 = json.loads(args.exp4_manifest.read_text(encoding="utf-8"))
    exp5 = json.loads(args.exp5_manifest.read_text(encoding="utf-8"))
    prefix = f"{exp4['matrix_id']}_{exp5['matrix_id']}"

    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    capacity_rows = _capacity_rows(exp4)
    capacity_summary = _capacity_summary(capacity_rows)
    exp5_rows = _exp5_rows(exp5)
    exp5_summary = _exp5_summary(exp5_rows)
    _write_rows(SUMMARY_ROOT / f"{prefix}_exp4_cells.csv", capacity_rows)
    _write_rows(SUMMARY_ROOT / f"{prefix}_exp4_summary.csv", capacity_summary)
    _write_rows(SUMMARY_ROOT / f"{prefix}_exp5_cells.csv", exp5_rows)
    _write_rows(SUMMARY_ROOT / f"{prefix}_exp5_summary.csv", exp5_summary)
    capacity_figure = SUMMARY_ROOT / f"{prefix}_exp4_capacity.png"
    exp5_figure = SUMMARY_ROOT / f"{prefix}_exp5_warm_cold_latency.png"
    exp4_capacity_figure_generated = _plot_capacity(
        capacity_summary, capacity_figure
    )
    exp5_latency_figure_generated = _plot_exp5(exp5_summary, exp5_figure)
    write_json(
        SUMMARY_ROOT / f"{prefix}_causal_summary.json",
        {
            "exp4_manifest": str(args.exp4_manifest),
            "exp5_manifest": str(args.exp5_manifest),
            "exp4_capacity_summary": capacity_summary,
            "exp5_latency_summary": exp5_summary,
            "figures": {
                "exp4_capacity": (
                    str(capacity_figure) if exp4_capacity_figure_generated else None
                ),
                "exp5_warm_cold_latency": (
                    str(exp5_figure) if exp5_latency_figure_generated else None
                ),
                "plotting_status": PLOTTING_STATUS,
            },
        },
    )


if __name__ == "__main__":
    main()
