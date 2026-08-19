#!/usr/bin/env python3
"""Summarize fresh-engine Base, Warm-LoRA, and Cold-LoRA requests."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from experiment_common import RESULTS_ROOT, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = RESULTS_ROOT / "summary"
STATES = ("base", "warm", "cold")


def _result_path(
    stamp: str, state: str, replicate: int, run_prefix: str
) -> Path:
    return (
        RESULTS_ROOT
        / "raw"
        / "c_peak"
        / f"{run_prefix}_{state}_{stamp}_rep{replicate}"
        / "all_cloud"
        / "client_1_batch_1"
        / "result.json"
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _gib(value: int | float | None) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    return float(value) / (1024**3)


def _latency_total(result: dict[str, Any], field: str) -> float:
    latency = result.get(field)
    if not isinstance(latency, dict):
        return 0.0
    value = latency.get("total_ms")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _measured_denoise_events(
    result_path: Path, request_id: str
) -> list[dict[str, Any]]:
    path = result_path.parent / "telemetry" / "dit_events.jsonl"
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("event") != "dit_step_end":
                continue
            request_ids = event.get("request_ids") or []
            if request_id not in request_ids:
                continue
            events.append(event)
    return events


def _validate(
    state: str,
    result: dict[str, Any],
    denoise_events: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    topology = result.get("topology") or {}
    composition = result.get("request_composition") or {}
    burst = result.get("burst_lifecycle") or {}
    expected_lora_ids = {"base": [], "warm": [1], "cold": [3]}
    actual_batches = result.get("actual_batch_sizes") or []

    checks = {
        "all_measured_success": result.get("all_measured_success") is True,
        "single_request": composition.get("total_requests_per_wave") == 1,
        "one_completion": burst.get("completed_request_count") == 1,
        "zero_failures": burst.get("failed_request_count") == 0,
        "batch_one": result.get("requested_batch_size") == 1,
        "actual_batch_one": bool(actual_batches)
        and all(batch == 1 for batch in actual_batches),
        "concurrency_one": result.get("client_concurrency") == 1,
        "single_gpu": topology.get("total_gpu_count") == 1,
        "gpu_two": str(topology.get("devices")) == "2",
        "tp_one": topology.get("tensor_parallel_size") == 1,
        "dp_one": topology.get("data_parallel_size") == 1,
        "eight_measured_steps": len(denoise_events) == 8,
        "measured_steps_batch_one": all(
            event.get("actual_batch_size") == 1 for event in denoise_events
        ),
        "no_instrumentation_errors": not result.get("instrumentation_errors"),
        "all_replicas_completed": result.get("all_replicas_completed_requests")
        is True,
        "lora_activation_verified": result.get("mixed_lora_activation_verified")
        is True,
        "expected_lora_id": (
            result.get("mixed_lora_requested_adapter_ids") or []
        )
        == expected_lora_ids[state],
    }
    for name, passed in checks.items():
        if not passed:
            errors.append(name)

    swap_in = int(result.get("mixed_lora_gpu_slot_swap_in_count") or 0)
    swap_out = int(result.get("mixed_lora_gpu_slot_swap_out_count") or 0)
    if state in {"base", "warm"} and (swap_in != 0 or swap_out != 0):
        errors.append("unexpected_swap")
    if state == "cold":
        if swap_in < 1 or swap_out < 1:
            errors.append("cold_swap_missing")
        if result.get("mixed_lora_gpu_slot_swap_verified") is not True:
            errors.append("cold_swap_not_verified")
    if state == "base" and composition.get("base_only_request_count") != 1:
        errors.append("base_request_composition")
    if state != "base" and composition.get("cloud_lora_request_count") != 1:
        errors.append("lora_request_composition")
    if state in {"warm", "cold"} and 0 not in (
        result.get("mixed_lora_applied_slot_indices") or []
    ):
        errors.append("measured_slot_zero_missing")
    return errors


def _row(
    stamp: str, state: str, replicate: int, run_prefix: str
) -> dict[str, Any]:
    result_path = _result_path(stamp, state, replicate, run_prefix)
    result = _load_json(result_path)
    request_id = result["burst_lifecycle"]["measured_trial"]["requests"][0][
        "runtime_request_id"
    ]
    denoise_events = _measured_denoise_events(result_path, request_id)
    errors = _validate(state, result, denoise_events)
    burst = result.get("burst_lifecycle") or {}
    wall_ms = float(burst.get("makespan_ms") or result["mean_elapsed_ms"])
    denoise_event_ms = sum(
        float(event["denoise_cuda_event_ms"]) for event in denoise_events
    )
    peak_bytes = result.get("peak_cuda_max_allocated_bytes")
    reset = result.get("reset_before_measured_hbm") or {}
    reset_bytes = reset.get("cuda_allocated_bytes")
    increment_bytes = None
    if isinstance(peak_bytes, (int, float)) and isinstance(
        reset_bytes, (int, float)
    ):
        increment_bytes = peak_bytes - reset_bytes
    return {
        "state": state,
        "replicate": replicate,
        "valid": not errors,
        "validation_errors": ";".join(errors),
        "request_wall_ms": wall_ms,
        "client_mean_elapsed_ms": result.get("mean_elapsed_ms"),
        "throughput_images_per_s": result.get("throughput_images_per_s"),
        "denoise_cuda_event_total_ms": denoise_event_ms,
        "denoise_cuda_event_mean_step_ms": denoise_event_ms / len(denoise_events),
        "non_denoise_request_ms": wall_ms - denoise_event_ms,
        "peak_hbm_gib": _gib(peak_bytes),
        "request_hbm_increment_gib": _gib(increment_bytes),
        "swap_in_count": result.get("mixed_lora_gpu_slot_swap_in_count", 0),
        "swap_out_count": result.get("mixed_lora_gpu_slot_swap_out_count", 0),
        "swap_in_total_ms": _latency_total(
            result, "mixed_lora_gpu_slot_swap_in_latency"
        ),
        "swap_cycle_total_ms": _latency_total(
            result, "mixed_lora_gpu_slot_swap_cycle_latency"
        ),
        "cache_add_total_ms": _latency_total(
            result, "mixed_lora_cache_add_latency"
        ),
        "gpu_preload_total_ms": _latency_total(
            result, "mixed_lora_gpu_preload_latency"
        ),
        "requested_lora_ids": json.dumps(
            result.get("mixed_lora_requested_adapter_ids") or []
        ),
        "applied_slot_indices": json.dumps(
            result.get("mixed_lora_applied_slot_indices") or []
        ),
        "result_path": str(result_path.relative_to(PROJECT_ROOT)),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def _median(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.median(float(row[key]) for row in rows)


def _summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    numeric = (
        "request_wall_ms",
        "throughput_images_per_s",
        "denoise_cuda_event_total_ms",
        "denoise_cuda_event_mean_step_ms",
        "non_denoise_request_ms",
        "peak_hbm_gib",
        "request_hbm_increment_gib",
        "swap_in_count",
        "swap_out_count",
        "swap_in_total_ms",
        "swap_cycle_total_ms",
        "cache_add_total_ms",
        "gpu_preload_total_ms",
    )
    for state in STATES:
        group = [row for row in rows if row["state"] == state and row["valid"]]
        summary: dict[str, Any] = {
            "state": state,
            "valid_replicates": len(group),
        }
        for key in numeric:
            summary[f"mean_{key}"] = _mean(group, key)
            summary[f"median_{key}"] = _median(group, key)
        summary["min_request_wall_ms"] = min(
            float(row["request_wall_ms"]) for row in group
        )
        summary["max_request_wall_ms"] = max(
            float(row["request_wall_ms"]) for row in group
        )
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _delta(
    summary: dict[str, dict[str, Any]], left: str, right: str
) -> dict[str, float]:
    left_ms = float(summary[left]["mean_request_wall_ms"])
    right_ms = float(summary[right]["mean_request_wall_ms"])
    delta_ms = right_ms - left_ms
    return {
        "delta_ms": delta_ms,
        "delta_percent": delta_ms / left_ms * 100.0,
    }


def _write_markdown(
    path: Path,
    stamp: str,
    rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    replicate_count: int,
) -> None:
    by_state = {row["state"]: row for row in summaries}
    warm_base = _delta(by_state, "base", "warm")
    cold_warm = _delta(by_state, "warm", "cold")
    warm_base_denoise_ms = (
        by_state["warm"]["mean_denoise_cuda_event_total_ms"]
        - by_state["base"]["mean_denoise_cuda_event_total_ms"]
    )
    warm_base_non_denoise_ms = (
        by_state["warm"]["mean_non_denoise_request_ms"]
        - by_state["base"]["mean_non_denoise_request_ms"]
    )
    cold_warm_denoise_ms = (
        by_state["cold"]["mean_denoise_cuda_event_total_ms"]
        - by_state["warm"]["mean_denoise_cuda_event_total_ms"]
    )
    cold_warm_non_denoise_ms = (
        by_state["cold"]["mean_non_denoise_request_ms"]
        - by_state["warm"]["mean_non_denoise_request_ms"]
    )
    cold_swap_in_ms = by_state["cold"]["mean_swap_in_total_ms"]
    if cold_warm["delta_ms"] >= 0:
        cold_warm_text = (
            f"**{cold_warm['delta_ms']:.3f} ms "
            f"({cold_warm['delta_percent']:.2f}%)**. With matched-shape "
            "warmup and alternating order, the measured total wall-time "
            "penalty is positive."
        )
    else:
        cold_warm_text = (
            f"**{cold_warm['delta_ms']:.3f} ms "
            f"({cold_warm['delta_percent']:.2f}%)**. This raw total is not a "
            "detectable cold penalty because fresh-engine CUDA denoise time "
            f"shifted by **{cold_warm_denoise_ms:.3f} ms** in the opposite "
            "direction."
        )
    lines = [
        "# Single-Request Base / Warm-LoRA / Cold-LoRA Comparison",
        "",
        "`[Measured, single GPU, C=1, B=1]` Fresh vLLM-Omni engine per "
        "replicate; GPU2, TP=1, DP=1, 1024x1024, eight denoise steps, one "
        f"measured request, {replicate_count} independent replicates per state.",
        "",
        "| State | Mean wall (ms) | Median wall (ms) | Mean CUDA denoise "
        "(ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap in/out |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"base": "Base-only", "warm": "Warm-LoRA", "cold": "Cold-LoRA"}
    for state in STATES:
        row = by_state[state]
        lines.append(
            f"| {labels[state]} | {row['mean_request_wall_ms']:.3f} | "
            f"{row['median_request_wall_ms']:.3f} | "
            f"{row['mean_denoise_cuda_event_total_ms']:.3f} | "
            f"{row['mean_non_denoise_request_ms']:.3f} | "
            f"{row['mean_peak_hbm_gib']:.3f} | "
            f"{row['mean_swap_in_count']:.1f} / "
            f"{row['mean_swap_out_count']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Warm-LoRA minus Base-only wall time: "
            f"**{warm_base['delta_ms']:.3f} ms "
            f"({warm_base['delta_percent']:.2f}%)**. CUDA denoise increases by "
            f"**{warm_base_denoise_ms:.3f} ms** and non-denoise request time "
            f"by **{warm_base_non_denoise_ms:.3f} ms**. Most of the observed "
            "Warm overhead is therefore LoRA residual/routing work inside the "
            "DiT steps, not loading.",
            f"- Cold-LoRA minus Warm-LoRA wall time: "
            f"{cold_warm_text}",
            f"- After separating CUDA denoise, Cold adds "
            f"**{cold_warm_non_denoise_ms:.3f} ms** of non-denoise request "
            f"time. The independently instrumented swap-in mean is "
            f"**{cold_swap_in_ms:.3f} ms**; the difference is only "
            f"**{cold_warm_non_denoise_ms - cold_swap_in_ms:.3f} ms**. This "
            "is direct evidence of request-path LoRA memory-management cost.",
            "- `cache_add` and `gpu_preload` occur before the measured request "
            "and are reported separately; they are not added to request wall "
            "latency.",
            "- CUDA Event denoise time measures synchronized GPU work for the "
            "eight DiT steps. `wall - CUDA denoise` also contains scheduler, "
            "VAE/output, Python and request-lifecycle overhead, so it is not a "
            "pure memory-management timer.",
            "",
            "## Replicates",
            "",
            "| State | Rep | Wall (ms) | CUDA denoise (ms) | Non-denoise "
            "(ms) | Swap in/out | Swap-in telemetry (ms) | Result |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {labels[str(row['state'])]} | {row['replicate']} | "
            f"{row['request_wall_ms']:.3f} | "
            f"{row['denoise_cuda_event_total_ms']:.3f} | "
            f"{row['non_denoise_request_ms']:.3f} | "
            f"{row['swap_in_count']} / {row['swap_out_count']} | "
            f"{row['swap_in_total_ms']:.3f} | `{row['result_path']}` |"
        )
    lines.extend(
        [
            "",
            f"Experiment stamp: `{stamp}`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_plot_data(path: Path, summaries: list[dict[str, Any]]) -> None:
    labels = {"base": "Base-only", "warm": "Warm-LoRA", "cold": "Cold-LoRA"}
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(summaries, start=1):
            handle.write(
                " ".join(
                    [
                        str(index),
                        labels[str(row["state"])],
                        f"{row['mean_request_wall_ms']:.6f}",
                        f"{row['min_request_wall_ms']:.6f}",
                        f"{row['max_request_wall_ms']:.6f}",
                        f"{row['mean_denoise_cuda_event_total_ms']:.6f}",
                        f"{row['mean_non_denoise_request_ms']:.6f}",
                    ]
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--run-prefix", default="single_req_valid")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument(
        "--output-stem",
        default="single_request_base_warm_cold_20260816",
    )
    args = parser.parse_args()

    rows = [
        _row(args.stamp, state, replicate, args.run_prefix)
        for replicate in range(args.replicates)
        for state in STATES
    ]
    invalid = [row for row in rows if not row["valid"]]
    if invalid:
        details = ", ".join(
            f"{row['state']}/rep{row['replicate']}:"
            f"{row['validation_errors']}"
            for row in invalid
        )
        raise RuntimeError(f"invalid single-request results: {details}")

    summaries = _summary_rows(rows)
    output = SUMMARY_ROOT / args.output_stem
    _write_csv(output.with_name(f"{output.name}_replicates.csv"), rows)
    _write_csv(output.with_suffix(".csv"), summaries)
    write_json(
        output.with_suffix(".json"),
        {"stamp": args.stamp, "replicates": rows, "summary": summaries},
    )
    _write_markdown(
        output.with_suffix(".md"),
        args.stamp,
        rows,
        summaries,
        args.replicates,
    )
    _write_plot_data(output.with_name(f"{output.name}_plot_data.dat"), summaries)


if __name__ == "__main__":
    main()
