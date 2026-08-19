#!/usr/bin/env python3
"""Build corrected B=5 Compute-Offload and Cold-Load estimates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALL_CLOUD = (
    ROOT
    / "results/raw/batch_gate/bmax_mixed_n31_k5_b5_strict_20260813T061000Z"
    / "all_cloud/client_5_batch_5/result.json"
)
DEFAULT_BASE_CONTROL = (
    ROOT
    / "results/raw/batch_gate/bmax_offload_memory_only_20260812T100143Z"
    / "offload_equivalent/batch_5/result.json"
)
DEFAULT_BREAKDOWN = (
    ROOT / "results/summary/lora_compute_breakdown_20260816_smoke2_by_operation.csv"
)
DEFAULT_OUTPUT = (
    ROOT / "results/summary/b5_compute_offload_and_cold_load_estimate_20260817"
)

RETAINED_OPERATIONS = (
    "lora_routing_prepare",
    "lora_slot_unique",
    "lora_row_mask",
    "lora_input_gather",
    "lora_output_gather",
    "lora_residual_add",
    "lora_writeback",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON payload."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_operation_times(path: Path) -> dict[str, float]:
    """Read per-request CUDA times from the fine-grained Warm trace."""
    values: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as input_file:
        for row in csv.DictReader(input_file):
            if row["state"] != "warm":
                continue
            values[row["operation"]] = float(row["cuda_ms_mean_per_replicate"])
    required = {
        "lora_a_gemm",
        "lora_b_gemm",
        "lora_total",
        *RETAINED_OPERATIONS,
    }
    missing = sorted(required.difference(values))
    if missing:
        raise ValueError(f"missing operation rows: {missing}")
    return values


def to_gib(value: float) -> str:
    """Format a millisecond value for a Markdown table."""
    return f"{value:,.3f}"


def throughput(batch_size: int, elapsed_ms: float) -> float:
    """Return images per second for one completed burst."""
    return batch_size / (elapsed_ms / 1_000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-cloud-result", type=Path, default=DEFAULT_ALL_CLOUD)
    parser.add_argument("--base-control-result", type=Path, default=DEFAULT_BASE_CONTROL)
    parser.add_argument("--breakdown-csv", type=Path, default=DEFAULT_BREAKDOWN)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--distinct-adapter-groups", type=int, default=5)
    parser.add_argument("--remote-calls-per-group", type=int, default=1088)
    parser.add_argument("--edge-ab-ms-per-call", type=float, default=2.002)
    parser.add_argument("--comm-ms", type=float, nargs="+", default=[0.2, 2.0])
    parser.add_argument("--cold-load-count", type=int, default=5)
    parser.add_argument("--cold-load-ms-per-lora", type=float, default=665.177)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    all_cloud = read_json(args.all_cloud_result)
    base_control = read_json(args.base_control_result)
    operations = read_operation_times(args.breakdown_csv)

    all_cloud_ms = float(all_cloud["mean_elapsed_ms"])
    base_control_ms = float(base_control["mean_elapsed_ms"])
    all_cloud_throughput = float(all_cloud["throughput_images_per_s"])
    observed_lora_delta_ms = all_cloud_ms - base_control_ms

    a_b_ms = operations["lora_a_gemm"] + operations["lora_b_gemm"]
    retained_named_ms = sum(operations[name] for name in RETAINED_OPERATIONS)
    lora_total_ms = operations["lora_total"]
    unattributed_ms = lora_total_ms - a_b_ms - retained_named_ms
    if unattributed_ms < -0.01:
        raise ValueError("fine-grained operations exceed lora_total")
    unattributed_ms = max(unattributed_ms, 0.0)

    cloud_a_b_credit_ms = observed_lora_delta_ms * a_b_ms / lora_total_ms
    cloud_retained_credit_ms = observed_lora_delta_ms - cloud_a_b_credit_ms
    remote_call_count = args.remote_calls_per_group * args.distinct_adapter_groups
    edge_a_b_ms = remote_call_count * args.edge_ab_ms_per_call

    compute_offload_rows = []
    for comm_ms in args.comm_ms:
        communication_ms = remote_call_count * comm_ms
        elapsed_ms = (
            all_cloud_ms
            - cloud_a_b_credit_ms
            + edge_a_b_ms
            + communication_ms
        )
        rate = throughput(args.batch_size, elapsed_ms)
        compute_offload_rows.append(
            {
                "assumed_t_comm_ms_per_call": comm_ms,
                "communication_ms": communication_ms,
                "elapsed_ms": elapsed_ms,
                "throughput_images_per_s": rate,
                "throughput_change_percent": (
                    (rate / all_cloud_throughput - 1.0) * 100.0
                ),
            }
        )

    cold_load_ms = args.cold_load_count * args.cold_load_ms_per_lora
    all_cloud_cold_elapsed_ms = all_cloud_ms + cold_load_ms
    all_cloud_cold_throughput = throughput(args.batch_size, all_cloud_cold_elapsed_ms)

    payload = {
        "provenance": {
            "all_cloud_b5_result": str(args.all_cloud_result),
            "base_control_b5_result": str(args.base_control_result),
            "fine_breakdown_b1_result": str(args.breakdown_csv),
            "classification": "estimated_from_measured_inputs",
        },
        "workload": {
            "batch_size": args.batch_size,
            "distinct_adapter_groups": args.distinct_adapter_groups,
            "remote_calls_per_group": args.remote_calls_per_group,
            "remote_call_count": remote_call_count,
        },
        "measured_b5_inputs": {
            "all_cloud_warm_elapsed_ms": all_cloud_ms,
            "all_cloud_warm_throughput_images_per_s": all_cloud_throughput,
            "base_only_control_elapsed_ms": base_control_ms,
            "observed_b5_lora_delta_ms": observed_lora_delta_ms,
        },
        "fine_b1_breakdown_ms": {
            "lora_a_plus_b": a_b_ms,
            "retained_named_operations": retained_named_ms,
            "unattributed_within_lora_total": unattributed_ms,
            "lora_total": lora_total_ms,
        },
        "calibrated_b5_all_cloud_lora_delta_ms": {
            "cloud_a_plus_b_credit_removed_by_compute_offload": cloud_a_b_credit_ms,
            "cloud_retained_path": cloud_retained_credit_ms,
        },
        "compute_offload_estimates": compute_offload_rows,
        "all_cloud_cold_load_estimate": {
            "cold_load_count": args.cold_load_count,
            "cold_load_ms_per_lora": args.cold_load_ms_per_lora,
            "added_load_ms": cold_load_ms,
            "elapsed_ms": all_cloud_cold_elapsed_ms,
            "throughput_images_per_s": all_cloud_cold_throughput,
            "throughput_change_percent": (
                (all_cloud_cold_throughput / all_cloud_throughput - 1.0)
                * 100.0
            ),
        },
        "limitations": [
            "The B=5 base control is the historical memory_only Base-only "
            "execution. It is used only to calibrate the observed B=5 LoRA "
            "increment, not as a real offload result.",
            "The B=1 fine-grained CUDA Event trace perturbs Warm execution. "
            "Its operation shares allocate the measured B=5 LoRA increment; "
            "they are not direct B=5 operation measurements.",
            "The 2.002 ms Edge A+B value is a representative per-RPC GEMM "
            "assumption from the prior latency model, not a measured full "
            "136-module B=5 Edge execution.",
            "The Cold-LoRA estimate assumes five serial CPU-to-GPU slot loads. "
            "Concurrent loading, resident slots, and cache state can change it.",
        ],
    }

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output_prefix.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Corrected B=5 Compute-Offload and Cold-Load Estimates",
        "",
        "All results in this document are **[Estimated from Measured inputs]**. "
        "They replace neither a real Cloud-Edge B=5 execution nor a measured "
        "B=5 Cold-LoRA run.",
        "",
        "## Scope",
        "",
        f"- B=5, five concurrent requests, five distinct LoRA adapter groups.",
        f"- Current uncoalesced Cloud hook: `{remote_call_count}` remote calls "
        f"(`{args.remote_calls_per_group}` modules/steps per adapter group × "
        f"`{args.distinct_adapter_groups}` groups).",
        f"- Measured Warm All-Cloud B=5 burst: `{to_gib(all_cloud_ms)} ms`, "
        f"`{all_cloud_throughput:.6f} image/s`.",
        f"- Historical Base-only B=5 control: `{to_gib(base_control_ms)} ms`.",
        f"- Observed B=5 Warm All-Cloud minus Base-only control: "
        f"`{to_gib(observed_lora_delta_ms)} ms`.",
        "",
        "## LoRA Path Allocation",
        "",
        "The fine-grained B=1 CUDA Event trace is used only for the structural "
        "share of the observed B=5 LoRA increment. It is not treated as a direct "
        "B=5 timing measurement because detailed instrumentation perturbs Warm "
        "execution.",
        "",
        "| B=1 fine trace component | CUDA time (ms) | Role after A/B offload |",
        "| --- | ---: | --- |",
        f"| LoRA A+B GEMM | {to_gib(a_b_ms)} | removed from Cloud; added on Edge |",
        f"| Routing / mask / gather / residual / writeback | {to_gib(retained_named_ms)} | remains on Cloud |",
        f"| Other `lora_total` remainder | {to_gib(unattributed_ms)} | conservatively remains on Cloud |",
        f"| `lora_total` | {to_gib(lora_total_ms)} | allocation denominator |",
        "",
        "| Calibrated B=5 Warm-minus-Base increment | Time (ms) |",
        "| --- | ---: |",
        f"| Cloud A+B credit that can be removed | {to_gib(cloud_a_b_credit_ms)} |",
        f"| Retained Cloud path, including unknown remainder | {to_gib(cloud_retained_credit_ms)} |",
        "",
        "## Event 1 — Compute-Offload with Retained Cloud LoRA Path",
        "",
        "Formula:",
        "",
        "```text",
        "T = T_all_cloud_warm",
        "    − calibrated Cloud(A+B)",
        "    + remote_calls × Edge(A+B)",
        "    + remote_calls × T_comm",
        "```",
        "",
        "Cloud routing prepare, slot unique, row mask, input/output gather, "
        "residual add, indexed writeback, and the currently unattributed "
        "`lora_total` remainder are retained. The Edge A+B assumption is "
        f"`{args.edge_ab_ms_per_call:.3f} ms/RPC`.",
        "",
        "| T_comm / RPC (ms) | Edge A+B total (ms) | Comm total (ms) | Estimated B=5 burst (ms) | Estimated throughput (image/s) | vs Warm All-Cloud |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in compute_offload_rows:
        lines.append(
            "| "
            f"{row['assumed_t_comm_ms_per_call']:.3f} | "
            f"{to_gib(edge_a_b_ms)} | {to_gib(row['communication_ms'])} | "
            f"{to_gib(row['elapsed_ms'])} | "
            f"{row['throughput_images_per_s']:.6f} | "
            f"{row['throughput_change_percent']:+.2f}% |"
        )
    lines.extend(
        [
            "",
            "Result: with the current uncoalesced `5440`-RPC design, the estimated "
            "Edge A+B work plus even 0.200 ms per RPC exceeds the calibrated "
            "Cloud A+B credit. This estimate therefore predicts lower, not higher, "
            "B=5 throughput than the measured Warm All-Cloud path.",
            "",
            "## Event 2 — All-Cloud Cold-LoRA Loading",
            "",
            "Formula:",
            "",
            "```text",
            "T = T_all_cloud_warm + cold_load_count × measured GPU slot swap-in",
            "```",
            "",
            f"The measured single-request CPU-cached/GPU-cold swap-in mean is "
            f"`{args.cold_load_ms_per_lora:.3f} ms` per LoRA. This scenario assumes "
            f"all `{args.cold_load_count}` distinct LoRAs must load serially into GPU "
            "slots before their residual work can run.",
            "",
            "| Warm B=5 burst (ms) | Added cold loads (ms) | Estimated cold B=5 burst (ms) | Estimated throughput (image/s) | vs Warm All-Cloud |",
            "| ---: | ---: | ---: | ---: | ---: |",
            f"| {to_gib(all_cloud_ms)} | {to_gib(cold_load_ms)} | "
            f"{to_gib(all_cloud_cold_elapsed_ms)} | "
            f"{all_cloud_cold_throughput:.6f} | "
            f"{(all_cloud_cold_throughput / all_cloud_throughput - 1.0) * 100.0:+.2f}% |",
            "",
            "The original B=5 All-Cloud run has all 31 adapters GPU-resident and "
            "therefore has zero swap-in/out. The Cold-LoRA row is a separate "
            "five-load estimate, not a reinterpretation of that Warm result.",
            "",
            "## Limits",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.append("")
    output_prefix.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
