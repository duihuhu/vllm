#!/usr/bin/env python3
"""Build tables and plots for Base-clean versus Warm-LoRA scaling."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def gib(value: Any) -> float | None:
    if value is None:
        return None
    return float(value) / (1024**3)


def snapshot_bytes(snapshot: Any, key: str) -> int | None:
    if not isinstance(snapshot, dict):
        return None
    value = snapshot.get(key)
    return int(value) if value is not None else None


def measured_request_ids(result: dict[str, Any]) -> set[str]:
    lifecycle = result.get("burst_lifecycle") or {}
    trial = lifecycle.get("measured_trial") or {}
    return {
        str(row["runtime_request_id"])
        for row in trial.get("requests", [])
        if row.get("runtime_request_id") is not None
    }


def denoise_metrics(result_path: Path, result: dict[str, Any]) -> tuple[float | None, float | None, int]:
    telemetry_dir = result.get("telemetry_dir")
    if not telemetry_dir:
        telemetry_path = result_path.parent / "telemetry" / "dit_events.jsonl"
    else:
        telemetry_path = Path(telemetry_dir) / "dit_events.jsonl"
        if not telemetry_path.is_file() and "/workspace/edge_dit_lora_real/" in str(telemetry_path):
            telemetry_path = result_path.parents[6] / str(telemetry_path).split("/workspace/edge_dit_lora_real/", 1)[1]
        if not telemetry_path.is_absolute():
            telemetry_path = Path.cwd() / telemetry_path
    if not telemetry_path.is_file():
        return None, None, 0
    ids = measured_request_ids(result)
    cuda_ms: list[float] = []
    host_ms: list[float] = []
    for line in telemetry_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        event = json.loads(line)
        if event.get("event") != "dit_step_end":
            continue
        event_ids = {str(item) for item in event.get("request_ids", [])}
        if ids and not (ids & event_ids):
            continue
        if event.get("denoise_cuda_event_ms") is not None:
            cuda_ms.append(float(event["denoise_cuda_event_ms"]))
        if event.get("denoise_elapsed_ms") is not None:
            host_ms.append(float(event["denoise_elapsed_ms"]))
    return (sum(cuda_ms) if cuda_ms else None, sum(host_ms) if host_ms else None, len(cuda_ms))


def result_path(root: Path, run_id: str, batch: int) -> Path:
    return root / "results" / "raw" / "c_peak" / run_id / "all_cloud" / f"client_{batch}_batch_{batch}" / "result.json"


def collect_row(root: Path, run_id: str, state: str, size: int, batch: int) -> dict[str, Any]:
    path = result_path(root, run_id, batch)
    row: dict[str, Any] = {
        "run_id": run_id,
        "state": state,
        "height": size,
        "width": size,
        "resolution": f"{size}x{size}",
        "requested_batch": batch,
        "result_path": str(path),
        "success": False,
        "actual_batch_max": None,
        "actual_batch_mean": None,
        "actual_batch_values": "",
        "peak_hbm_gib": None,
        "pre_measure_hbm_gib": None,
        "request_peak_increment_gib": None,
        "pool_after_preload_hbm_gib": None,
        "denoise_cuda_ms": None,
        "denoise_host_ms": None,
        "denoise_step_event_count": 0,
        "burst_makespan_ms": None,
        "request_p50_ms": None,
        "throughput_images_per_s": None,
        "error": "result_missing",
    }
    if not path.is_file():
        return row
    result = load_json(path)
    actual = [int(x) for x in result.get("actual_batch_sizes", [])]
    peak = gib(result.get("peak_cuda_max_allocated_bytes"))
    pre = gib(snapshot_bytes(result.get("reset_before_measured_hbm"), "cuda_allocated_bytes"))
    pool = gib(snapshot_bytes(result.get("after_resident_pool_hbm"), "cuda_allocated_bytes"))
    cuda_ms, host_ms, event_count = denoise_metrics(path, result)
    lifecycle = result.get("burst_lifecycle") or {}
    measured = lifecycle.get("measured_trial") or {}
    row.update(
        {
            "success": bool(result.get("all_measured_success")),
            "actual_batch_max": max(actual) if actual else None,
            "actual_batch_mean": sum(actual) / len(actual) if actual else None,
            "actual_batch_values": ",".join(str(x) for x in sorted(set(actual))),
            "peak_hbm_gib": peak,
            "pre_measure_hbm_gib": pre,
            "request_peak_increment_gib": peak - pre if peak is not None and pre is not None else None,
            "pool_after_preload_hbm_gib": pool,
            "denoise_cuda_ms": cuda_ms,
            "denoise_host_ms": host_ms,
            "denoise_step_event_count": event_count,
            "burst_makespan_ms": measured.get("makespan_ms"),
            "request_p50_ms": measured.get("p50_request_latency_ms"),
            "throughput_images_per_s": result.get("throughput_images_per_s"),
            "error": "" if result.get("all_measured_success") else "measurement_failed",
        }
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def num(value: Any) -> float | None:
    return float(value) if value not in (None, "") else None


def build_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["resolution"], int(row["requested_batch"])), {})[row["state"]] = row
    deltas: list[dict[str, Any]] = []
    for (resolution, batch), states in sorted(grouped.items(), key=lambda item: (int(item[0][0].split("x")[0]), item[0][1])):
        base = states.get("base", {})
        warm = states.get("warm", {})
        base_peak = num(base.get("peak_hbm_gib"))
        warm_peak = num(warm.get("peak_hbm_gib"))
        base_compute = num(base.get("denoise_cuda_ms"))
        warm_compute = num(warm.get("denoise_cuda_ms"))
        base_wall = num(base.get("burst_makespan_ms"))
        warm_wall = num(warm.get("burst_makespan_ms"))
        deltas.append({
            "resolution": resolution,
            "requested_batch": batch,
            "base_success": base.get("success", False),
            "warm_success": warm.get("success", False),
            "base_actual_batch_max": base.get("actual_batch_max"),
            "warm_actual_batch_max": warm.get("actual_batch_max"),
            "actual_batch_match": base.get("actual_batch_max") == warm.get("actual_batch_max") == batch,
            "warm_peak_hbm_minus_base_peak_hbm_gib": warm_peak - base_peak if warm_peak is not None and base_peak is not None else None,
            "warm_peak_hbm_ratio": warm_peak / base_peak if warm_peak is not None and base_peak else None,
            "warm_denoise_cuda_minus_base_ms": warm_compute - base_compute if warm_compute is not None and base_compute is not None else None,
            "warm_denoise_cuda_ratio": warm_compute / base_compute if warm_compute is not None and base_compute else None,
            "warm_burst_makespan_minus_base_ms": warm_wall - base_wall if warm_wall is not None and base_wall is not None else None,
            "warm_burst_makespan_ratio": warm_wall / base_wall if warm_wall is not None and base_wall else None,
            "base_result_path": base.get("result_path", ""),
            "warm_result_path": warm.get("result_path", ""),
        })
    return deltas


def make_plots(rows: list[dict[str, Any]], output_dir: Path) -> None:
    import subprocess

    sizes = sorted({int(row["height"]) for row in rows})
    batches = sorted({int(row["requested_batch"]) for row in rows})
    lookup = {
        (row["state"], int(row["height"]), int(row["requested_batch"])): row
        for row in rows
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    def value(row: dict[str, Any], key: str) -> str:
        item = row.get(key)
        return "nan" if item is None else f"{float(item):.8f}"

    def write_plot_data(path: Path, key: str) -> None:
        lines = []
        for batch in batches:
            columns = [str(batch)]
            for size in sizes:
                for state in ("base", "warm"):
                    columns.append(value(lookup[(state, size, batch)], key))
            lines.append(" ".join(columns))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_gnuplot(
        script_path: Path,
        first_data: Path,
        second_data: Path,
        first_title: str,
        second_title: str,
        first_ylabel: str,
        second_ylabel: str,
        output_path: Path,
    ) -> None:
        first_plots = []
        second_plots = []
        column = 2
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for size_index, size in enumerate(sizes):
            for state in ("base", "warm"):
                label = f"{state} {size}x{size}"
                dash = 2 if state == "base" else 1
                point = 5 + size_index
                color = colors[size_index]
                first_plots.append(
                    f"'{first_data}' using 1:{column} with linespoints "
                    f"lw 2 dt {dash} pt {point} lc rgb '{color}' title '{label}'"
                )
                second_plots.append(
                    f"'{second_data}' using 1:{column} with linespoints "
                    f"lw 2 dt {dash} pt {point} lc rgb '{color}' title '{label}'"
                )
                column += 1
        script = f"""
set terminal pngcairo size 1600,650 enhanced font 'Arial,10'
set output '{output_path}'
set datafile separator whitespace
set key outside right top font ',8'
set grid xtics ytics lc rgb '#dddddd'
set xlabel 'Requested batch size'
set xtics ({', '.join(str(batch) for batch in batches)})
set multiplot layout 1,2
set title '{first_title}'
set ylabel '{first_ylabel}'
plot {', '.join(first_plots)}
set title '{second_title}'
set ylabel '{second_ylabel}'
plot {', '.join(second_plots)}
unset multiplot
set output
"""
        script_path.write_text(script, encoding="utf-8")
        subprocess.run(["gnuplot", str(script_path)], check=True)

    hbm_peak_data = output_dir / "lora_vs_base_hbm_peak_20260816.dat"
    hbm_increment_data = output_dir / "lora_vs_base_hbm_increment_20260816.dat"
    write_plot_data(hbm_peak_data, "peak_hbm_gib")
    write_plot_data(hbm_increment_data, "request_peak_increment_gib")
    write_gnuplot(
        output_dir / "lora_vs_base_hbm_20260816.gnuplot",
        hbm_peak_data,
        hbm_increment_data,
        "Measured peak HBM",
        "Measured request peak increment",
        "GiB",
        "GiB above reset-before-measured",
        output_dir / "lora_vs_base_hbm_20260816.png",
    )

    compute_data = output_dir / "lora_vs_base_compute_cuda_20260816.dat"
    wall_data = output_dir / "lora_vs_base_compute_wall_20260816.dat"
    write_plot_data(compute_data, "denoise_cuda_ms")
    write_plot_data(wall_data, "burst_makespan_ms")
    write_gnuplot(
        output_dir / "lora_vs_base_compute_20260816.gnuplot",
        compute_data,
        wall_data,
        "Measured denoise CUDA time",
        "Measured burst wall makespan",
        "ms per measured burst",
        "ms",
        output_dir / "lora_vs_base_compute_20260816.png",
    )


def write_markdown(path: Path, rows: list[dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    lines = [
        "# Base Model vs Warm-LoRA Resource Matrix (2026-08-16)",
        "",
        "[Measured] All-Cloud, single GPU, fresh engine per cell; 8 denoise steps; one warmup and one measured burst.",
        "Base-clean submits only base-model requests with no resident LoRA. Warm-LoRA preloads one resident GPU LoRA and submits only LoRA requests.",
        "",
        "## Matrix Results",
        "",
        "| State | Resolution | Requested B | Actual B max | Success | Peak HBM (GiB) | Pre-measure HBM (GiB) | Request increment (GiB) | Denoise CUDA (ms) | Burst wall (ms) | Throughput (image/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(value: Any) -> str:
            if value is None:
                return "NOT MEASURED"
            if isinstance(value, bool):
                return "yes" if value else "no"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(row["state"], row["resolution"], row["requested_batch"], fmt(row["actual_batch_max"]), fmt(row["success"]), fmt(row["peak_hbm_gib"]), fmt(row["pre_measure_hbm_gib"]), fmt(row["request_peak_increment_gib"]), fmt(row["denoise_cuda_ms"]), fmt(row["burst_makespan_ms"]), fmt(row["throughput_images_per_s"])))
    lines += [
        "",
        "## Warm-LoRA Minus Base",
        "",
        "| Resolution | Requested B | Actual batch matched | HBM delta (GiB) | HBM ratio | Denoise CUDA delta (ms) | Denoise ratio | Burst wall delta (ms) | Burst wall ratio |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in deltas:
        def fmt(value: Any) -> str:
            if value is None:
                return "NOT MEASURED"
            if isinstance(value, bool):
                return "yes" if value else "no"
            return f"{float(value):.3f}" if isinstance(value, (int, float)) else str(value)
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(row["resolution"], row["requested_batch"], fmt(row["actual_batch_match"]), fmt(row["warm_peak_hbm_minus_base_peak_hbm_gib"]), fmt(row["warm_peak_hbm_ratio"]), fmt(row["warm_denoise_cuda_minus_base_ms"]), fmt(row["warm_denoise_cuda_ratio"]), fmt(row["warm_burst_makespan_minus_base_ms"]), fmt(row["warm_burst_makespan_ratio"])))
    lines += [
        "",
        "## Interpretation",
        "",
        "- HBM comparison includes both resident LoRA storage and request-time LoRA tensors, because the requested comparison is Base Model versus Warm-LoRA.",
        "- Denoise CUDA time is the sum of measured `dit_step_end.denoise_cuda_event_ms` events for the measured burst; it is not a theoretical FLOP estimate.",
        "- A valid scaling point requires both states to complete and the actual batch to reach the requested batch. Missing or failed cells remain NOT MEASURED.",
        "- These results isolate local All-Cloud resource effects; they do not measure Edge RPC or communication latency.",
        "",
        "## Raw Data",
        "",
        "- `lora_vs_base_resource_matrix_20260816.csv`",
        "- `lora_vs_base_resource_deltas_20260816.csv`",
        "- `lora_vs_base_hbm_20260816.png`",
        "- `lora_vs_base_compute_20260816.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "results" / "summary"
    sizes = (512, 768, 1024)
    batches = (1, 2, 4)
    rows = []
    for size in sizes:
        for batch in batches:
            for state in ("base", "warm"):
                run_id = f"{args.prefix}_{state}_{size}_b{batch}"
                rows.append(collect_row(root, run_id, state, size, batch))
    deltas = build_deltas(rows)
    write_csv(out / "lora_vs_base_resource_matrix_20260816.csv", rows)
    write_csv(out / "lora_vs_base_resource_deltas_20260816.csv", deltas)
    make_plots(rows, out)
    write_markdown(out / "lora_vs_base_resource_matrix_20260816.md", rows, deltas)
    print(out / "lora_vs_base_resource_matrix_20260816.md")


if __name__ == "__main__":
    main()
