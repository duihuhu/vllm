#!/usr/bin/env python3
"""Summarize Base, Warm-LoRA, and Cold-LoRA resource telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any


GIB = 1024**3


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def result_path(root: Path, run_id: str, batch: int) -> Path:
    return root / "results" / "raw" / "c_peak" / run_id / "all_cloud" / f"client_{batch}_batch_{batch}" / "result.json"


def measured_window(
    result: dict[str, Any],
    *,
    all_waves: bool,
) -> tuple[int | None, int | None, set[str], int]:
    lifecycle = result.get("burst_lifecycle") or {}
    trials = lifecycle.get("trials", []) if all_waves else [
        lifecycle.get("measured_trial") or {}
    ]
    request_ids = {
        str(row["runtime_request_id"])
        for trial in trials
        for row in trial.get("requests", [])
        if row.get("runtime_request_id") is not None
    }
    starts = [
        int(trial["client_submit_monotonic_ns"])
        for trial in trials
        if trial.get("client_submit_monotonic_ns") is not None
    ]
    ends = [
        int(trial["client_return_monotonic_ns"])
        for trial in trials
        if trial.get("client_return_monotonic_ns") is not None
    ]
    return (
        min(starts) if starts else None,
        max(ends) if ends else None,
        request_ids,
        len(trials),
    )


def in_window(event: dict[str, Any], start: int | None, end: int | None) -> bool:
    timestamp = event.get("monotonic_ns")
    if timestamp is None or start is None or end is None:
        return False
    return start <= int(timestamp) <= end


def gib(value: Any) -> float | None:
    return None if value is None else float(value) / GIB


def snapshot_gib(snapshot: Any) -> float | None:
    if not isinstance(snapshot, dict):
        return None
    return gib(snapshot.get("cuda_allocated_bytes"))


def number_stats(samples: list[dict[str, Any]], key: str) -> tuple[float | None, float | None]:
    values = [float(row[key]) for row in samples if row.get(key) is not None]
    if not values:
        return None, None
    return statistics.fmean(values), max(values)


def sampled_energy_j(samples: list[dict[str, Any]]) -> float | None:
    rows = [
        row
        for row in sorted(samples, key=lambda row: int(row["monotonic_ns"]))
        if row.get("power_w") is not None
    ]
    if len(rows) < 2:
        return None
    joules = 0.0
    for left, right in zip(rows, rows[1:]):
        delta_s = (int(right["monotonic_ns"]) - int(left["monotonic_ns"])) / 1e9
        joules += (float(left["power_w"]) + float(right["power_w"])) * delta_s / 2
    return joules


def collect_row(root: Path, prefix: str, state: str, size: int, batch: int) -> dict[str, Any]:
    run_id = f"{prefix}_{state}_{size}_b{batch}"
    path = result_path(root, run_id, batch)
    row: dict[str, Any] = {
        "run_id": run_id,
        "state": state,
        "resolution": f"{size}x{size}",
        "requested_batch": batch,
        "result_path": str(path),
        "success": False,
        "actual_batch_max": None,
        "measured_wave_count": 0,
        "peak_hbm_gib": None,
        "pre_measure_hbm_gib": None,
        "request_peak_increment_gib": None,
        "denoise_cuda_ms": None,
        "burst_wall_ms": None,
        "throughput_images_per_s": None,
        "transformer_core_flops": None,
        "lora_added_flops": None,
        "total_estimated_flops": None,
        "estimated_tflops_per_s": None,
        "gpu_sample_count": 0,
        "gpu_util_avg_pct": None,
        "gpu_util_max_pct": None,
        "power_avg_w": None,
        "power_max_w": None,
        "energy_j": None,
        "sm_clock_avg_mhz": None,
        "sm_clock_max_mhz": None,
        "temperature_max_c": None,
        "gpu_slot_swap_in_count": None,
        "gpu_slot_swap_out_count": None,
        "gpu_slot_swap_in_total_ms": None,
        "gpu_slot_swap_cycle_total_ms": None,
        "lora_cache_add_total_ms": None,
        "error": "result_missing",
    }
    if not path.is_file():
        return row
    result = json.loads(path.read_text(encoding="utf-8"))
    actual = [int(value) for value in result.get("actual_batch_sizes", [])]
    row.update(
        {
            "success": bool(result.get("all_measured_success")),
            "actual_batch_max": max(actual) if actual else None,
            "gpu_slot_swap_in_count": result.get(
                "mixed_lora_gpu_slot_swap_in_count"
            ),
            "gpu_slot_swap_out_count": result.get(
                "mixed_lora_gpu_slot_swap_out_count"
            ),
            "gpu_slot_swap_in_total_ms": (result.get(
                "mixed_lora_gpu_slot_swap_in_latency"
            ) or {}).get("total_ms"),
            "gpu_slot_swap_cycle_total_ms": (result.get(
                "mixed_lora_gpu_slot_swap_cycle_latency"
            ) or {}).get("total_ms"),
            "lora_cache_add_total_ms": (result.get(
                "mixed_lora_cache_add_latency"
            ) or {}).get("total_ms"),
            "error": "" if result.get("all_measured_success") else "measurement_failed",
        }
    )
    if not result.get("all_measured_success"):
        return row
    start, end, request_ids, wave_count = measured_window(
        result, all_waves=state == "cold"
    )
    dit_events = read_jsonl(path.parent / "telemetry" / "dit_events.jsonl")
    lora_events = read_jsonl(path.parent / "telemetry" / "lora_events.jsonl")
    lora_flop_events_source = read_jsonl(
        path.parent / "telemetry" / "lora_compute_breakdown_events.jsonl"
    )
    hardware = [
        event
        for event in read_jsonl(path.parent / "gpu_metrics_host.jsonl")
        if in_window(event, start, end)
    ]
    denoise_events = [
        event
        for event in dit_events
        if event.get("event") == "dit_step_end"
        and request_ids.intersection(str(value) for value in event.get("request_ids", []))
    ]
    core_events = [
        event
        for event in dit_events
        if event.get("event") == "dit_transformer_core_flops"
        and in_window(event, start, end)
    ]
    lora_flop_events = [
        event
        for event in lora_flop_events_source
        if event.get("event") == "lora_compute_flops_step"
        and in_window(event, start, end)
    ]
    denoise_cuda_ms = sum(float(event["denoise_cuda_event_ms"]) for event in denoise_events if event.get("denoise_cuda_event_ms") is not None)
    core_flops = sum(int(event["dense_and_attention_core_flops"]) for event in core_events)
    lora_flops = sum(int(event["total_lora_flops"]) for event in lora_flop_events)
    total_flops = core_flops + lora_flops if core_events else None
    estimated_tflops = (
        total_flops / 1e12 / (denoise_cuda_ms / 1e3)
        if total_flops is not None and denoise_cuda_ms > 0
        else None
    )
    measured = (result.get("burst_lifecycle") or {}).get("measured_trial") or {}
    util_avg, util_max = number_stats(hardware, "gpu_utilization_pct")
    power_avg, power_max = number_stats(hardware, "power_w")
    clock_avg, clock_max = number_stats(hardware, "sm_clock_mhz")
    _, temperature_max = number_stats(hardware, "temperature_c")
    peak_hbm = gib(result.get("peak_cuda_max_allocated_bytes"))
    pre_hbm = snapshot_gib(result.get("reset_before_measured_hbm"))
    row.update(
        {
            "measured_wave_count": wave_count,
            "peak_hbm_gib": peak_hbm,
            "pre_measure_hbm_gib": pre_hbm,
            "request_peak_increment_gib": peak_hbm - pre_hbm if peak_hbm is not None and pre_hbm is not None else None,
            "denoise_cuda_ms": denoise_cuda_ms or None,
            "burst_wall_ms": (end - start) / 1_000_000 if start is not None and end is not None else measured.get("makespan_ms"),
            "throughput_images_per_s": result.get("throughput_images_per_s"),
            "transformer_core_flops": core_flops or None,
            "lora_added_flops": lora_flops,
            "total_estimated_flops": total_flops,
            "estimated_tflops_per_s": estimated_tflops,
            "gpu_sample_count": len(hardware),
            "gpu_util_avg_pct": util_avg,
            "gpu_util_max_pct": util_max,
            "power_avg_w": power_avg,
            "power_max_w": power_max,
            "energy_j": sampled_energy_j(hardware),
            "sm_clock_avg_mhz": clock_avg,
            "sm_clock_max_mhz": clock_max,
            "temperature_max_c": temperature_max,
        }
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(rows[0]) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def optional_difference(left: Any, right: Any) -> float | None:
    return float(left) - float(right) if left not in (None, "") and right not in (None, "") else None


def build_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["resolution"]), int(row["requested_batch"])), {})[str(row["state"])] = row
    deltas = []
    for (resolution, batch), pair in sorted(grouped.items(), key=lambda item: (int(item[0][0].split("x")[0]), item[0][1])):
        base = pair.get("base", {})
        warm = pair.get("warm", {})
        deltas.append(
            {
                "resolution": resolution,
                "requested_batch": batch,
                "base_success": base.get("success", False),
                "warm_success": warm.get("success", False),
                "actual_batch_match": base.get("actual_batch_max") == warm.get("actual_batch_max") == batch,
                "warm_peak_hbm_minus_base_gib": optional_difference(warm.get("peak_hbm_gib"), base.get("peak_hbm_gib")),
                "warm_cuda_minus_base_ms": optional_difference(warm.get("denoise_cuda_ms"), base.get("denoise_cuda_ms")),
                "warm_lora_added_flops": warm.get("lora_added_flops"),
                "warm_power_minus_base_w": optional_difference(warm.get("power_avg_w"), base.get("power_avg_w")),
                "warm_energy_minus_base_j": optional_difference(warm.get("energy_j"), base.get("energy_j")),
                "base_estimated_tflops_per_s": base.get("estimated_tflops_per_s"),
                "warm_estimated_tflops_per_s": warm.get("estimated_tflops_per_s"),
                "base_result_path": base.get("result_path", ""),
                "warm_result_path": warm.get("result_path", ""),
            }
        )
    return deltas


def write_plot_data(path: Path, rows: list[dict[str, Any]], key: str) -> None:
    sizes = sorted({int(str(row["resolution"]).split("x")[0]) for row in rows})
    batches = sorted({int(row["requested_batch"]) for row in rows})
    states = sorted({str(row["state"]) for row in rows})
    lookup = {(str(row["state"]), int(str(row["resolution"]).split("x")[0]), int(row["requested_batch"])): row for row in rows}
    lines = []
    for batch in batches:
        values = [str(batch)]
        for size in sizes:
            for state in states:
                value = lookup[(state, size, batch)].get(key)
                values.append("nan" if value in (None, "") else f"{float(value):.8f}")
        lines.append(" ".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_two_panel_plot(output: Path, first_data: Path, second_data: Path, first_title: str, second_title: str, first_y: str, second_y: str, rows: list[dict[str, Any]]) -> None:
    sizes = sorted({int(str(row["resolution"]).split("x")[0]) for row in rows})
    batches = sorted({int(row["requested_batch"]) for row in rows})
    states = sorted({str(row["state"]) for row in rows})
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    first, second = [], []
    column = 2
    for size_index, size in enumerate(sizes):
        for state in states:
            label = f"{state} {size}x{size}"
            dash = {"base": 2, "warm": 1, "cold": 3}.get(state, 1)
            style = f"with linespoints lw 2 dt {dash} pt {5 + size_index} lc rgb '{colors[size_index]}' title '{label}'"
            first.append(f"'{first_data}' using 1:{column} {style}")
            second.append(f"'{second_data}' using 1:{column} {style}")
            column += 1
    script = output.with_suffix(".gnuplot")
    script.write_text(
        "\n".join(
            [
                "set terminal pngcairo size 1600,650 enhanced font 'Arial,10'",
                f"set output '{output}'",
                "set datafile separator whitespace",
                "set key outside right top font ',8'",
                "set grid xtics ytics lc rgb '#dddddd'",
                "set xlabel 'Requested batch size'",
                f"set xtics ({', '.join(str(value) for value in batches)})",
                "set multiplot layout 1,2",
                f"set title '{first_title}'",
                f"set ylabel '{first_y}'",
                f"plot {', '.join(first)}",
                f"set title '{second_title}'",
                f"set ylabel '{second_y}'",
                f"plot {', '.join(second)}",
                "unset multiplot",
                "set output",
            ]
        ) + "\n",
        encoding="utf-8",
    )
    subprocess.run(["gnuplot", str(script)], check=True)


def markdown_number(value: Any, digits: int = 3) -> str:
    if value in (None, ""):
        return "NOT MEASURED"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def write_markdown(path: Path, rows: list[dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    states = {str(row["state"]) for row in rows}
    if states == {"cold"}:
        title = "Cold-LoRA GPU-Slot-Swap Hardware Resource Matrix"
        protocol_note = (
            "[Measured protocol] Cold uses four CPU-resident adapters and two GPU "
            "slots across two measured waves. Every successful cell verifies real "
            "GPU-slot swap-in/out; it is not comparable one-for-one with the "
            "single-wave Base/Warm timing rows."
        )
    elif "cold" in states:
        title = "Base / Warm-LoRA / Cold-LoRA Hardware Resource Matrix"
        protocol_note = (
            "[Measured protocol] Base/Warm use one measured burst. Cold uses two "
            "waves with four CPU-resident adapters and two GPU slots to force a "
            "real swap. Compare Cold only as a cold-state resource/loading result, "
            "not as a matched one-wave latency delta."
        )
    else:
        title = "Base Model vs Warm-LoRA Hardware Resource Matrix"
        protocol_note = ""
    lines = [
        f"# {title}",
        "",
        "[Measured] All-Cloud single-GPU fresh-engine runs. Hardware samples are collected by host `nvidia-smi` every 100 ms and cropped to the measured burst window.",
        "[Derived from measured shapes] Transformer core FLOPs use actual batch/image/caption/unified token shapes and count QKV/out/FFN GEMMs, QK/AV attention GEMMs, and AdaLN modulation GEMMs. LoRA FLOPs sum actual A GEMM, B GEMM, and residual-add shapes. They exclude normalization, activation, softmax, RoPE, VAE, and text encoder.",
        "[Measured limitation] `utilization.gpu` is NVIDIA driver GPU-active utilization, not CUDA kernel SM occupancy. Power is board power draw; energy is trapezoidal integration of 100 ms samples.",
        protocol_note,
        "",
        "## Per-cell results",
        "",
        "| State | Resolution | B | Success | Actual B | Peak HBM GiB | CUDA ms | Core TFLOP | LoRA TFLOP | Derived TFLOP/s | GPU active avg/max % | Power avg/max W | Energy J | Swap in/out | Cache-add ms | Error |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {state} | {resolution} | {requested_batch} | {success} | {actual} | {hbm} | {cuda} | {core} | {lora} | {tflops} | {util_avg}/{util_max} | {power_avg}/{power_max} | {energy} | {swap_in}/{swap_out} | {cache_add} | {error} |".format(
                state=row["state"],
                resolution=row["resolution"],
                requested_batch=row["requested_batch"],
                success=markdown_number(row["success"]),
                actual=markdown_number(row["actual_batch_max"], 0),
                hbm=markdown_number(row["peak_hbm_gib"]),
                cuda=markdown_number(row["denoise_cuda_ms"]),
                core=markdown_number(None if row["transformer_core_flops"] is None else float(row["transformer_core_flops"]) / 1e12),
                lora=markdown_number(
                    None
                    if row["lora_added_flops"] is None
                    else float(row["lora_added_flops"]) / 1e12
                ),
                tflops=markdown_number(row["estimated_tflops_per_s"]),
                util_avg=markdown_number(row["gpu_util_avg_pct"]),
                util_max=markdown_number(row["gpu_util_max_pct"]),
                power_avg=markdown_number(row["power_avg_w"]),
                power_max=markdown_number(row["power_max_w"]),
                energy=markdown_number(row["energy_j"]),
                swap_in=markdown_number(row["gpu_slot_swap_in_count"], 0),
                swap_out=markdown_number(row["gpu_slot_swap_out_count"], 0),
                cache_add=markdown_number(row["lora_cache_add_total_ms"]),
                error=row["error"] or "",
            )
        )
    if deltas:
        lines += [
            "",
            "## Matched Warm minus Base",
            "",
            "| Resolution | B | Actual batch matched | HBM delta GiB | CUDA delta ms | Warm LoRA TFLOP | Power delta W | Energy delta J | Base/Warm derived TFLOP/s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in deltas:
            lines.append(
                "| {resolution} | {batch} | {match} | {hbm} | {cuda} | {lora} | {power} | {energy} | {base}/{warm} |".format(
                    resolution=row["resolution"],
                    batch=row["requested_batch"],
                    match=markdown_number(row["actual_batch_match"]),
                    hbm=markdown_number(row["warm_peak_hbm_minus_base_gib"]),
                    cuda=markdown_number(row["warm_cuda_minus_base_ms"]),
                    lora=markdown_number(None if row["warm_lora_added_flops"] is None else float(row["warm_lora_added_flops"]) / 1e12),
                    power=markdown_number(row["warm_power_minus_base_w"]),
                    energy=markdown_number(row["warm_energy_minus_base_j"]),
                    base=markdown_number(row["base_estimated_tflops_per_s"]),
                    warm=markdown_number(row["warm_estimated_tflops_per_s"]),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--resolutions", default="512,768,1024")
    parser.add_argument("--batches", default="1,2,4,5,6")
    parser.add_argument("--states", default="base,warm")
    parser.add_argument(
        "--state-prefix",
        action="append",
        default=[],
        metavar="STATE=PREFIX",
        help="Override the raw-result prefix for one state; may be repeated.",
    )
    parser.add_argument("--output-stem")
    args = parser.parse_args()
    root = args.root.resolve()
    stem = args.output_stem or args.prefix
    prefixes = {}
    for item in args.state_prefix:
        state, separator, prefix = item.partition("=")
        if not separator or not state or not prefix:
            parser.error(f"invalid --state-prefix value: {item!r}")
        prefixes[state] = prefix
    rows = [
        collect_row(root, prefixes.get(state, args.prefix), state, size, batch)
        for size in parse_ints(args.resolutions)
        for batch in parse_ints(args.batches)
        for state in [state for state in args.states.split(",") if state]
    ]
    deltas = build_deltas(rows) if {"base", "warm"}.issubset({row["state"] for row in rows}) else []
    output = root / "results" / "summary"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / f"{stem}_matrix.csv", rows)
    write_csv(output / f"{stem}_deltas.csv", deltas)
    write_plot_data(output / f"{stem}_hbm.dat", rows, "peak_hbm_gib")
    write_plot_data(output / f"{stem}_power.dat", rows, "power_avg_w")
    write_two_panel_plot(
        output / f"{stem}_hbm_power.png",
        output / f"{stem}_hbm.dat",
        output / f"{stem}_power.dat",
        "Measured peak HBM",
        "Measured average board power",
        "GiB",
        "W",
        rows,
    )
    write_plot_data(output / f"{stem}_cuda.dat", rows, "denoise_cuda_ms")
    write_plot_data(output / f"{stem}_tflops.dat", rows, "estimated_tflops_per_s")
    write_two_panel_plot(
        output / f"{stem}_cuda_tflops.png",
        output / f"{stem}_cuda.dat",
        output / f"{stem}_tflops.dat",
        "Measured denoise CUDA time",
        "Derived Transformer+LoRA throughput",
        "ms per measured burst",
        "TFLOP/s",
        rows,
    )
    write_markdown(output / f"{stem}.md", rows, deltas)
    print(output / f"{stem}.md")


if __name__ == "__main__":
    main()
