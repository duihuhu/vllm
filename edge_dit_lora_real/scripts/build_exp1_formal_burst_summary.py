#!/usr/bin/env python3
"""Build Exp1 formal-burst tables and the two required six-curve plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from experiment_common import RESULTS_ROOT, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PROJECT_ROOT = Path("/workspace/edge_dit_lora_real")
SUMMARY_ROOT = RESULTS_ROOT / "summary"
SERIES_COLORS = (
    "#4c78a8",
    "#f58518",
    "#e45756",
    "#72b7b2",
    "#59a14f",
    "#edc949",
)


def _gib(value: int | float | None) -> float | None:
    return float(value) / (1024**3) if value is not None else None


def _resolve_result_path(path: Path) -> Path:
    if path.is_file():
        return path
    try:
        return PROJECT_ROOT / path.relative_to(WORKSPACE_PROJECT_ROOT)
    except ValueError:
        return path


def _load_result(path: Path) -> dict[str, Any] | None:
    path = _resolve_result_path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _plot(
    rows: list[dict[str, Any]],
    value_key: str,
    ylabel: str,
    output: Path,
    title: str | None = None,
) -> None:
    width, height = 1800, 1100
    left, top, right, bottom = 175, 135, 75, 240
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    plot_width = width - left - right
    plot_height = height - top - bottom
    counts = sorted({int(row["resident_lora_count"]) for row in rows})
    batch_sizes = [1, 2, 3, 4, 5, 6]
    values = [
        float(row[value_key])
        for row in rows
        if row["all_measured_success"] and row.get(value_key) is not None
    ]
    if not values:
        raise ValueError(f"no successful values available for {value_key}")
    minimum = min(values)
    maximum = max(values)
    margin = max((maximum - minimum) * 0.08, abs(maximum) * 0.01, 0.01)
    y_minimum = minimum - margin
    y_maximum = maximum + margin
    y_span = y_maximum - y_minimum

    def x_coordinate(batch_size: int) -> int:
        return int(left + (batch_size - 1) * plot_width / (len(batch_sizes) - 1))

    def y_coordinate(value: float) -> int:
        return int(top + (y_maximum - value) * plot_height / y_span)

    draw.text(
        (left, 40),
        title or "Exp1 formal 30-request all-cloud burst",
        fill="black",
    )
    draw.text((left, 70), ylabel, fill="black")
    for tick_index in range(6):
        value = y_minimum + tick_index * y_span / 5
        y_value = y_coordinate(value)
        draw.line((left, y_value, width - right, y_value), fill="#d9d9d9", width=1)
        draw.text((30, y_value - 7), f"{value:.3f}", fill="black")
    draw.line((left, top, left, height - bottom), fill="black", width=2)
    draw.line(
        (left, height - bottom, width - right, height - bottom),
        fill="black",
        width=2,
    )
    for batch_size in batch_sizes:
        x_value = x_coordinate(batch_size)
        draw.line(
            (x_value, height - bottom, x_value, height - bottom + 9),
            fill="black",
            width=2,
        )
        draw.text((x_value - 4, height - bottom + 20), str(batch_size), fill="black")
    draw.text(
        (left + plot_width // 2 - 105, height - bottom + 65),
        "Configured max batch size",
        fill="black",
    )

    for color_index, resident_count in enumerate(counts):
        series = sorted(
            (row for row in rows if int(row["resident_lora_count"]) == resident_count),
            key=lambda row: int(row["configured_max_batch_size"]),
        )
        color = SERIES_COLORS[color_index % len(SERIES_COLORS)]
        points: list[tuple[int, int] | None] = []
        for row in series:
            if row["all_measured_success"] and row.get(value_key) is not None:
                points.append(
                    (
                        x_coordinate(int(row["configured_max_batch_size"])),
                        y_coordinate(float(row[value_key])),
                    )
                )
            else:
                points.append(None)
        for previous, current in zip(points, points[1:]):
            if previous is not None and current is not None:
                draw.line((*previous, *current), fill=color, width=4)
        for point in points:
            if point is not None:
                x_value, y_value = point
                draw.ellipse(
                    (x_value - 7, y_value - 7, x_value + 7, y_value + 7),
                    fill=color,
                    outline="black",
                )

    legend_x, legend_y = left, height - 115
    draw.text((legend_x, legend_y - 30), "Resident LoRA types", fill="black")
    for color_index, resident_count in enumerate(counts):
        x_value = legend_x + color_index * 170
        color = SERIES_COLORS[color_index % len(SERIES_COLORS)]
        draw.line((x_value, legend_y, x_value + 35, legend_y), fill=color, width=4)
        draw.ellipse(
            (x_value + 10, legend_y - 7, x_value + 24, legend_y + 7),
            fill=color,
            outline="black",
        )
        draw.text((x_value + 45, legend_y - 7), f"N={resident_count}", fill="black")
    draw.text(
        (left, height - 45),
        "Only validated cells are plotted. Failed cells are omitted, not interpolated.",
        fill="black",
    )
    image.save(output, dpi=(180, 180))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for cell in manifest["cells"]:
        result_path = Path(cell["result_path"]) if cell.get("result_path") else None
        result = _load_result(result_path) if result_path else None
        burst = result.get("burst_lifecycle", {}) if result else {}
        row = {
            "matrix_id": manifest["matrix_id"],
            "source_matrix_id": cell.get("source_matrix_id"),
            "source_manifest": cell.get("source_manifest"),
            "resident_lora_count": cell["resident_lora_count"],
            "configured_max_batch_size": cell["configured_max_batch_size"],
            "return_code": cell["return_code"],
            "result_path": str(result_path) if result_path else None,
            "resolved_result_path": (
                str(_resolve_result_path(result_path)) if result_path else None
            ),
            "all_measured_success": (
                result.get("all_measured_success") if result else False
            ),
            "peak_allocated_gib": _gib(
                result.get("peak_cuda_max_allocated_bytes") if result else None
            ),
            "peak_reserved_gib": _gib(
                (result.get("after_measured_hbm") or {}).get("cuda_max_reserved_bytes")
                if result
                else None
            ),
            "resident_pool_allocated_gib": _gib(
                (result.get("after_resident_pool_hbm") or {}).get(
                    "cuda_allocated_bytes"
                )
                if result
                else None
            ),
            "makespan_ms": burst.get("makespan_ms"),
            "p50_request_latency_ms": burst.get("p50_request_latency_ms"),
            "p95_request_latency_ms": burst.get("p95_request_latency_ms"),
            "p99_request_latency_ms": burst.get("p99_request_latency_ms"),
            "completed_request_count": burst.get("completed_request_count", 0),
            "failed_request_count": burst.get("failed_request_count", 0),
            "peak_active_requests": (
                result.get("peak_active_requests") if result else None
            ),
            "peak_waiting_requests": (
                result.get("peak_waiting_requests") if result else None
            ),
            "scheduler_wave_count": (
                result.get("scheduler_wave_count") if result else None
            ),
            "actual_batch_sizes": result.get("actual_batch_sizes") if result else [],
            "swap_in_count": (
                result.get("mixed_lora_gpu_slot_swap_in_count") if result else 0
            ),
            "swap_out_count": (
                result.get("mixed_lora_gpu_slot_swap_out_count") if result else 0
            ),
            "completion_timestamp_source": (
                (burst.get("measured_trial") or {}).get("completion_timestamp_source")
            ),
            "error": (
                result.get("mixed_lora_validation_error")
                if result
                else "result.json missing"
            ),
        }
        rows.append(row)

    output_prefix = SUMMARY_ROOT / f"{manifest['matrix_id']}_summary"
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")
    fieldnames = list(rows[0]) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    valid_rows = [
        row
        for row in rows
        if row["all_measured_success"] and row["peak_allocated_gib"] is not None
    ]
    hbm_plot = SUMMARY_ROOT / f"{manifest['matrix_id']}_peak_hbm.png"
    latency_plot = SUMMARY_ROOT / f"{manifest['matrix_id']}_all_cloud_latency.png"
    _plot(rows, "peak_allocated_gib", "Peak allocated HBM (GiB)", hbm_plot)
    _plot(
        rows,
        "makespan_ms",
        "All-Cloud 30-request burst makespan (ms)",
        latency_plot,
    )
    write_json(
        json_path,
        {
            "manifest": str(args.manifest),
            "row_count": len(rows),
            "successful_cell_count": len(valid_rows),
            "failed_or_unvalidated_cell_count": len(rows) - len(valid_rows),
            "rows": rows,
            "peak_hbm_plot": str(hbm_plot),
            "all_cloud_latency_plot": str(latency_plot),
        },
    )
    print(json_path)


if __name__ == "__main__":
    main()
