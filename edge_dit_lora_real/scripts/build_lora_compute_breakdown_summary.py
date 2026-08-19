#!/usr/bin/env python3
"""Summarize measured Base-only and Warm-LoRA CUDA breakdown telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "results" / "raw" / "c_peak"
SUMMARY_ROOT = ROOT / "results" / "summary"
EXPECTED_STEPS = 8
ATOMIC_LORA_OPERATIONS = (
    "lora_routing_prepare",
    "lora_slot_unique",
    "lora_row_mask",
    "lora_input_gather",
    "lora_a_gemm",
    "lora_b_gemm",
    "lora_output_gather",
    "lora_residual_add",
    "lora_writeback",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


def stdev(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.stdev(values) if len(values) > 1 else 0.0


def measured_request_id(result: dict[str, Any]) -> str:
    trial = result["burst_lifecycle"]["measured_trial"]
    requests = trial["requests"]
    if len(requests) != 1:
        raise ValueError(f"expected one measured request, found {len(requests)}")
    request_id = requests[0].get("runtime_request_id")
    if not request_id:
        raise ValueError("measured request has no runtime_request_id")
    return str(request_id)


def locate_run(run_prefix: str, state: str, replicate: int) -> Path:
    run_id = f"{run_prefix}_{state}_rep{replicate}"
    matches = sorted(RAW_ROOT.glob(f"{run_id}/all_cloud/client_1_batch_1/result.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one result for {run_id}, found {len(matches)}")
    return matches[0]


def filter_request_rows(
    rows: Iterable[dict[str, Any]], request_id: str
) -> list[dict[str, Any]]:
    return [row for row in rows if request_id in row.get("request_ids", [])]


def sum_cuda(rows: Iterable[dict[str, Any]], operation: str) -> float:
    return sum(
        float(row.get("cuda_duration_ms") or 0.0)
        for row in rows
        if row.get("operation") == operation
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_ms(value: float) -> str:
    return f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--allow-partial-operations", action="store_true")
    args = parser.parse_args()

    raw_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    validation_failures: list[str] = []
    for state in ("base", "warm"):
        for replicate in range(args.replicates):
            result_path = locate_run(args.run_prefix, state, replicate)
            result = read_json(result_path)
            request_id = measured_request_id(result)
            telemetry_dir = result_path.parent / "telemetry"
            breakdown_rows = filter_request_rows(
                read_jsonl(telemetry_dir / "lora_compute_breakdown_events.jsonl"),
                request_id,
            )
            dit_rows = filter_request_rows(
                read_jsonl(telemetry_dir / "dit_events.jsonl"), request_id
            )
            denoise_rows = [
                row for row in dit_rows if row.get("event") == "dit_step_end"
            ]
            steps = sorted(
                {
                    tuple(row.get("request_step_indices") or [])
                    for row in breakdown_rows
                }
            )
            if len(denoise_rows) != EXPECTED_STEPS:
                validation_failures.append(
                    f"{state} rep{replicate}: expected {EXPECTED_STEPS} denoise "
                    f"events, found {len(denoise_rows)}"
                )
            if len(steps) != EXPECTED_STEPS:
                validation_failures.append(
                    f"{state} rep{replicate}: expected {EXPECTED_STEPS} breakdown "
                    f"steps, found {len(steps)}"
                )
            if any(row.get("actual_batch_size") != 1 for row in breakdown_rows):
                validation_failures.append(
                    f"{state} rep{replicate}: non-unit actual batch in breakdown"
                )
            operations = {str(row.get("operation")) for row in breakdown_rows}
            lora_operations = {
                "lora_a_gemm",
                "lora_b_gemm",
                "lora_residual_add",
            }
            if state == "base" and operations & lora_operations:
                validation_failures.append(
                    f"base rep{replicate}: unexpected active LoRA operations"
                )
            if (
                state == "warm"
                and not args.allow_partial_operations
                and not lora_operations <= operations
            ):
                validation_failures.append(
                    f"warm rep{replicate}: missing LoRA matrix/residual operations"
                )
            for row in breakdown_rows:
                raw_rows.append(
                    {
                        "state": state,
                        "replicate": replicate,
                        "runtime_request_id": request_id,
                        "result_path": str(result_path.relative_to(ROOT)),
                        **row,
                    }
                )
            denoise_cuda_ms = sum(
                float(row.get("denoise_cuda_event_ms") or 0.0)
                for row in denoise_rows
            )
            request_rows.append(
                {
                    "state": state,
                    "replicate": replicate,
                    "runtime_request_id": request_id,
                    "denoise_cuda_ms": denoise_cuda_ms,
                    "base_gemm_cuda_ms": sum_cuda(breakdown_rows, "base_gemm"),
                    "lora_total_cuda_ms": sum_cuda(breakdown_rows, "lora_total"),
                    "lora_atomic_cuda_ms": sum(
                        sum_cuda(breakdown_rows, operation)
                        for operation in ATOMIC_LORA_OPERATIONS
                    ),
                    "block_cuda_ms": sum_cuda(breakdown_rows, "transformer_block"),
                    "breakdown_event_count": len(breakdown_rows),
                }
            )

    for row in request_rows:
        row["lora_unattributed_cuda_ms"] = (
            row["lora_total_cuda_ms"] - row["lora_atomic_cuda_ms"]
        )

    operation_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    module_groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    block_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in raw_rows:
        duration = float(row.get("cuda_duration_ms") or 0.0)
        state = str(row["state"])
        operation = str(row.get("operation"))
        operation_groups[(state, operation)].append(duration)
        module_name = row.get("module_name")
        if module_name:
            module_groups[(state, str(module_name), operation)].append(duration)
        if operation == "transformer_block" and row.get("block_name"):
            block_groups[(state, str(row["block_name"]))].append(duration)

    operation_rows = [
        {
            "state": state,
            "operation": operation,
            "event_count": len(values),
            "cuda_ms_total_all_replicates": sum(values),
            "cuda_ms_mean_per_replicate": sum(values) / args.replicates,
            "cuda_ms_mean_per_event": mean(values),
            "cuda_ms_stdev_per_event": stdev(values),
        }
        for (state, operation), values in sorted(operation_groups.items())
    ]
    module_rows = [
        {
            "state": state,
            "module_name": module_name,
            "operation": operation,
            "event_count": len(values),
            "cuda_ms_total_all_replicates": sum(values),
            "cuda_ms_mean_per_replicate": sum(values) / args.replicates,
            "cuda_ms_mean_per_event": mean(values),
        }
        for (state, module_name, operation), values in sorted(module_groups.items())
    ]
    block_rows = [
        {
            "state": state,
            "block_name": block_name,
            "event_count": len(values),
            "cuda_ms_total_all_replicates": sum(values),
            "cuda_ms_mean_per_replicate": sum(values) / args.replicates,
            "cuda_ms_mean_per_event": mean(values),
            "cuda_ms_stdev_per_event": stdev(values),
        }
        for (state, block_name), values in sorted(block_groups.items())
    ]

    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    output_prefix = SUMMARY_ROOT / args.run_prefix
    write_csv(output_prefix.with_name(f"{args.run_prefix}_replicates.csv"), request_rows)
    write_csv(output_prefix.with_name(f"{args.run_prefix}_events.csv"), raw_rows)
    write_csv(output_prefix.with_name(f"{args.run_prefix}_by_operation.csv"), operation_rows)
    write_csv(output_prefix.with_name(f"{args.run_prefix}_by_module.csv"), module_rows)
    write_csv(output_prefix.with_name(f"{args.run_prefix}_by_block.csv"), block_rows)

    by_state = {
        state: [row for row in request_rows if row["state"] == state]
        for state in ("base", "warm")
    }
    base_denoise = mean(row["denoise_cuda_ms"] for row in by_state["base"])
    warm_denoise = mean(row["denoise_cuda_ms"] for row in by_state["warm"])
    warm_lora_total = mean(row["lora_total_cuda_ms"] for row in by_state["warm"])
    warm_atomic = mean(row["lora_atomic_cuda_ms"] for row in by_state["warm"])
    warm_unattributed = mean(
        row["lora_unattributed_cuda_ms"] for row in by_state["warm"]
    )
    top_modules = sorted(
        [
            row
            for row in module_rows
            if row["state"] == "warm" and row["operation"] == "lora_total"
        ],
        key=lambda row: float(row["cuda_ms_mean_per_replicate"]),
        reverse=True,
    )[:20]

    lines = [
        "# LoRA Compute Breakdown (CUDA Event)",
        "",
        "## Scope",
        "",
        "- [Measured] GPU single-request control: TP=1, DP=1, B=1, C=1, "
        "1024x1024, 8 denoise steps.",
        "- Base-only and Warm-LoRA both preload the same resident adapter and "
        "therefore execute the same LoRA wrapper modules; Base sends "
        "`lora_request=None`, Warm activates slot 0.",
        "- Each interval uses CUDA Events on the existing denoise compute stream. "
        "No per-operation `synchronize()` is called; all events resolve after "
        "the runner's existing per-step synchronization.",
        "- `lora_total` encloses its sub-operations, so it must not be added to "
        "the atomic rows. Its remainder is reported as unattributed dispatch/" 
        "Python/event gap.",
        "",
        "## Validation",
        "",
        f"- Replicates requested: {args.replicates} per state.",
        f"- Validation failures: {len(validation_failures)}.",
    ]
    lines.extend([f"- {item}" for item in validation_failures] or ["- None."])
    lines.extend(
        [
            "",
            "## Request-Level CUDA Time",
            "",
            "| State | Denoise CUDA (ms) | Base GEMM (ms) | LoRA total (ms) | "
            "Atomic LoRA (ms) | LoRA unattributed (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for state in ("base", "warm"):
        rows = by_state[state]
        lines.append(
            "| "
            f"{state} | {format_ms(mean(row['denoise_cuda_ms'] for row in rows))} "
            f"| {format_ms(mean(row['base_gemm_cuda_ms'] for row in rows))} "
            f"| {format_ms(mean(row['lora_total_cuda_ms'] for row in rows))} "
            f"| {format_ms(mean(row['lora_atomic_cuda_ms'] for row in rows))} "
            f"| {format_ms(mean(row['lora_unattributed_cuda_ms'] for row in rows))} |"
        )
    lines.extend(
        [
            "",
            f"- Warm minus Base denoise CUDA: {format_ms(warm_denoise - base_denoise)} ms.",
            f"- Warm LoRA-path share of Warm-minus-Base: "
            f"{(warm_lora_total / (warm_denoise - base_denoise) * 100.0) if warm_denoise > base_denoise else math.nan:.2f}%.",
            "",
            "## Operation Breakdown (Warm)",
            "",
            "| Operation | Mean CUDA per request (ms) | Events/request | Mean/event (ms) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in operation_rows:
        if row["state"] != "warm":
            continue
        events_per_request = row["event_count"] / args.replicates
        lines.append(
            "| "
            f"{row['operation']} | {format_ms(row['cuda_ms_mean_per_replicate'])} "
            f"| {events_per_request:.0f} | "
            f"{format_ms(row['cuda_ms_mean_per_event'])} |"
        )
    lines.extend(
        [
            "",
            "## Highest-Cost Warm LoRA Modules",
            "",
            "| Module | Mean LoRA total per request (ms) | Events/request |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in top_modules:
        lines.append(
            "| "
            f"{row['module_name']} | "
            f"{format_ms(row['cuda_ms_mean_per_replicate'])} | "
            f"{row['event_count'] / args.replicates:.0f} |"
        )
    lines.extend(
        [
            "",
            "## Raw Outputs",
            "",
            f"- `results/summary/{args.run_prefix}_replicates.csv`",
            f"- `results/summary/{args.run_prefix}_events.csv`",
            f"- `results/summary/{args.run_prefix}_by_operation.csv`",
            f"- `results/summary/{args.run_prefix}_by_module.csv`",
            f"- `results/summary/{args.run_prefix}_by_block.csv`",
        ]
    )
    output_prefix.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(output_prefix.with_suffix(".md"))
    if validation_failures:
        raise SystemExit("breakdown validation failed")


if __name__ == "__main__":
    main()
