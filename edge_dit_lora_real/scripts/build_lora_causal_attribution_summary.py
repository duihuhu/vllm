#!/usr/bin/env python3
"""Summarize controlled LoRA-path causal-attribution telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "results/raw/c_peak"
SUMMARY_ROOT = ROOT / "results/summary"
CASES = (
    "base",
    "route_only",
    "route_gather",
    "compute_no_writeback",
    "warm",
    "warm_host_cached",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def selected_request_id(result: dict[str, Any]) -> str:
    requests = result["burst_lifecycle"]["measured_trial"]["requests"]
    return str(requests[0]["runtime_request_id"])


def run_paths(run_prefix: str, test_case: str) -> list[Path]:
    pattern = f"{run_prefix}_{test_case}_rep*/all_cloud/client_1_batch_1/result.json"
    return sorted(RAW_ROOT.glob(pattern))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-prefix", required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for test_case in CASES:
        for path in run_paths(args.run_prefix, test_case):
            result = read_json(path)
            request_id = selected_request_id(result)
            telemetry = path.parent / "telemetry"
            events = [
                row
                for row in read_jsonl(telemetry / "lora_compute_breakdown_events.jsonl")
                if request_id in row.get("request_ids", [])
            ]
            operation_ms: dict[str, float] = defaultdict(float)
            memory_rows = []
            for event in events:
                if event.get("event") == "lora_compute_breakdown_interval":
                    duration = event.get("cuda_duration_ms")
                    if duration is not None:
                        operation_ms[str(event["operation"])] += float(duration)
                elif event.get("event") == "lora_compute_memory_step":
                    memory_rows.append(event)
            memory_after = [row.get("after", {}) for row in memory_rows]
            rows.append(
                {
                    "case": test_case,
                    "run_id": result["run_id"],
                    "wall_ms": float(result["mean_elapsed_ms"]),
                    "throughput_images_per_s": float(result["throughput_images_per_s"]),
                    "denoise_cuda_ms": sum(
                        float(event.get("denoise_cuda_event_ms", 0.0))
                        for event in read_jsonl(telemetry / "dit_events.jsonl")
                        if request_id in event.get("request_ids", [])
                        and event.get("event") == "dit_step_end"
                    ),
                    "base_gemm_ms": operation_ms["base_gemm"],
                    "lora_total_ms": operation_ms["lora_total"],
                    "routing_ms": operation_ms["lora_routing_prepare"],
                    "slot_unique_ms": operation_ms["lora_slot_unique"],
                    "row_mask_ms": operation_ms["lora_row_mask"],
                    "input_gather_ms": operation_ms["lora_input_gather"],
                    "lora_a_ms": operation_ms["lora_a_gemm"],
                    "lora_b_ms": operation_ms["lora_b_gemm"],
                    "output_gather_ms": operation_ms["lora_output_gather"],
                    "residual_add_ms": operation_ms["lora_residual_add"],
                    "writeback_ms": operation_ms["lora_writeback"],
                    "transformer_ms": operation_ms["zimage_transformer_forward"],
                    "allocator_inactive_split_bytes": max(
                        (int(row.get("inactive_split_bytes.all.current", 0)) for row in memory_after),
                        default=0,
                    ),
                    "allocator_retries": max(
                        (int(row.get("num_alloc_retries", 0)) for row in memory_after),
                        default=0,
                    ),
                    "allocator_sync_all_streams": max(
                        (int(row.get("num_sync_all_streams", 0)) for row in memory_after),
                        default=0,
                    ),
                    "result_path": str(path),
                }
            )

    if not rows:
        raise SystemExit("no attribution result files found")

    fields = list(rows[0])
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    prefix = SUMMARY_ROOT / args.run_prefix
    with prefix.with_name(f"{args.run_prefix}_replicates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["case"]].append(row)
    summary = []
    for test_case in CASES:
        case_rows = grouped.get(test_case, [])
        if not case_rows:
            continue
        item = {"case": test_case, "replicates": len(case_rows)}
        for field in fields:
            if field in {"case", "run_id", "result_path"}:
                continue
            item[field] = mean([float(row[field]) for row in case_rows])
        summary.append(item)
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    columns = (
        "wall_ms",
        "denoise_cuda_ms",
        "base_gemm_ms",
        "routing_ms",
        "slot_unique_ms",
        "input_gather_ms",
        "lora_a_ms",
        "lora_b_ms",
        "residual_add_ms",
        "writeback_ms",
        "allocator_inactive_split_bytes",
        "allocator_retries",
    )
    lines = [
        "# LoRA Causal Attribution",
        "",
        "[Measured] Each row is a controlled execution path. Non-normal paths "
        "are diagnostic and intentionally do not produce a complete LoRA output.",
        "",
        "| Case | Reps | Wall ms | Denoise CUDA ms | Base GEMM ms | Route ms | Unique ms | Input gather ms | A ms | B ms | Residual ms | Writeback ms | Inactive split B | Alloc retries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| " + row["case"] + " | " + str(row["replicates"]) + " | "
            + " | ".join(f"{float(row[column] or 0.0):.3f}" for column in columns)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- `base → route_only` isolates routing preparation and device-to-host slot dedup effects.",
            "- `route_only → route_gather` adds row-mask and indexed gather activity.",
            "- `route_gather → compute_no_writeback` adds LoRA A/B GEMM, output gather, and residual add.",
            "- `compute_no_writeback → warm` adds indexed writeback and propagation of residualized activations into later layers.",
            "- `warm → warm_host_cached` tests whether `torch.unique(...).tolist()` synchronization causes measurable overhead.",
            "- Nonzero allocator retries or increasing inactive split bytes are required before attributing any measured slowdown to allocator fragmentation.",
            "",
            "## Artifacts",
            "",
            f"- Per-replicate rows: `{args.run_prefix}_replicates.csv`.",
            f"- Aggregated JSON: `{args.run_prefix}.json`.",
            "- When `--torch-profiler-trace` is enabled, Chrome traces and operator memory rows are in each run's telemetry directory.",
            "",
        ]
    )
    prefix.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
