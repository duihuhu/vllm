#!/usr/bin/env python3
"""Run or print the real-serving all-cloud weakness benchmark matrix."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any


MODES = ["all_cloud_hot", "all_cloud_cache_limited", "ours_edge_owned"]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize_provider_trace(path: Path) -> dict[str, float]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty provider trace: {path}")
    roundtrip_ms = [float(row["provider_roundtrip_ms"]) for row in rows]
    return {
        "calls": float(len(rows)),
        "mean_roundtrip_ms": mean(roundtrip_ms),
        "p50_roundtrip_ms": percentile(roundtrip_ms, 50),
        "p95_roundtrip_ms": percentile(roundtrip_ms, 95),
        "p99_roundtrip_ms": percentile(roundtrip_ms, 99),
    }


def edge_residual_costs(args: argparse.Namespace) -> tuple[float, float, str]:
    if not args.edge_cost_trace_jsonl:
        ttft_ms = float(args.edge_residual_ttft_ms)
        tpot_ms = (
            float(args.edge_residual_tpot_ms)
            if float(args.edge_residual_tpot_ms) > 0.0
            else ttft_ms * float(args.edge_tpot_cost_scale)
        )
        return ttft_ms, tpot_ms, args.edge_cost_source
    trace_path = Path(args.edge_cost_trace_jsonl)
    summary = summarize_provider_trace(trace_path)
    key = f"{args.edge_cost_trace_percentile}_roundtrip_ms"
    if key not in summary:
        raise ValueError(
            f"unknown trace percentile {args.edge_cost_trace_percentile}; "
            f"available: mean, p50, p95, p99"
        )
    ttft_ms = float(summary[key]) * float(args.edge_cost_scale)
    tpot_scale = (
        float(args.edge_tpot_cost_scale)
        if args.edge_tpot_cost_scale is not None
        else float(args.edge_cost_scale)
    )
    tpot_ms = float(summary[key]) * tpot_scale
    source = (
        f"{trace_path.name}:{args.edge_cost_trace_percentile}"
        f"*ttft{args.edge_cost_scale:g}={ttft_ms:.3f}ms"
        f",*tpot{tpot_scale:g}={tpot_ms:.3f}ms"
    )
    return ttft_ms, tpot_ms, source


def scaled_overlap_lead(
    *,
    explicit_ms: float,
    scale: float,
    residual_ms: float,
    flag_name: str,
) -> float:
    if explicit_ms > 0.0:
        return explicit_ms
    if scale <= 0.0:
        return 0.0
    if scale > 1.0:
        raise ValueError(f"{flag_name} must be <= 1.0")
    return residual_ms * scale


def edge_overlap_leads(
    args: argparse.Namespace,
    edge_residual_ttft_ms: float,
    edge_residual_tpot_ms: float,
) -> tuple[float, float, str]:
    ttft_scale = float(args.edge_overlap_scale)
    tpot_scale = (
        float(args.edge_tpot_overlap_scale)
        if args.edge_tpot_overlap_scale is not None
        else ttft_scale
    )
    ttft_lead_ms = scaled_overlap_lead(
        explicit_ms=float(args.edge_overlap_ttft_lead_ms),
        scale=ttft_scale,
        residual_ms=edge_residual_ttft_ms,
        flag_name="--edge-overlap-scale",
    )
    tpot_lead_ms = scaled_overlap_lead(
        explicit_ms=float(args.edge_overlap_tpot_lead_ms),
        scale=tpot_scale,
        residual_ms=edge_residual_tpot_ms,
        flag_name="--edge-tpot-overlap-scale",
    )
    if ttft_lead_ms <= 0.0 and tpot_lead_ms <= 0.0:
        return 0.0, 0.0, args.edge_overlap_source
    source = args.edge_overlap_source or (
        f"ttft_scale={ttft_scale:g},tpot_scale={tpot_scale:g}"
    )
    return (
        ttft_lead_ms,
        tpot_lead_ms,
        f"{source}:ttft={ttft_lead_ms:.3f}ms,tpot={tpot_lead_ms:.3f}ms",
    )


def build_command(
    *,
    args: argparse.Namespace,
    mode: str,
    adapter_count: int,
    workload: str,
    request_rate: float,
    cloud_cache_slots: int,
    edge_cache_slots: int,
    edge_residual_ttft_ms: float,
    edge_residual_tpot_ms: float,
    edge_cost_source: str,
    edge_overlap_ttft_lead_ms: float,
    edge_overlap_tpot_lead_ms: float,
    edge_overlap_source: str,
    output: Path,
) -> list[str]:
    command = [
        sys.executable,
        "multiLora/experiments/multi_adapter_request_rate_benchmark.py",
        "--base-url",
        args.base_url,
        "--base-model",
        args.base_model,
        "--mode",
        mode,
        "--label",
        (
            f"{mode}_{workload}_a{adapter_count}_r{request_rate:g}_"
            f"c{cloud_cache_slots}_e{edge_cache_slots}"
        ),
        "--adapter-manifest",
        args.adapter_manifest,
        "--adapter-count",
        str(adapter_count),
        "--prompts",
        args.prompts,
        "--requests",
        str(args.requests),
        "--request-rate",
        str(request_rate),
        "--workload",
        workload,
        "--zipf-alpha",
        str(args.zipf_alpha),
        "--hot-adapter-fraction",
        str(args.hot_adapter_fraction),
        "--hot-request-fraction",
        str(args.hot_request_fraction),
        "--switch-every-requests",
        str(args.switch_every_requests),
        "--max-tokens",
        str(args.max_tokens),
        "--cloud-cache-slots",
        str(cloud_cache_slots),
        "--edge-cache-slots",
        str(edge_cache_slots),
        "--adapter-mb",
        str(args.adapter_mb),
        "--base-cloud-memory-gib",
        str(args.base_cloud_memory_gib),
        "--ttft-slo-ms",
        str(args.ttft_slo_ms),
        "--tpot-slo-ms",
        str(args.tpot_slo_ms),
        "--max-concurrency",
        str(args.max_concurrency),
        "--output",
        str(output),
    ]
    if args.alias_adapters:
        command.append("--alias-adapters")
    if args.tokenizer:
        command.extend(["--tokenizer", args.tokenizer])
    if args.disable_tokenizer_metrics:
        command.append("--disable-tokenizer-metrics")
    if args.skip_dynamic_lora_api:
        command.append("--skip-dynamic-lora-api")
    if args.include_rows:
        command.append("--include-rows")
    if args.include_system_prompt:
        command.append("--include-system-prompt")
    if args.extra_body_json != "{}":
        command.extend(["--extra-body-json", args.extra_body_json])
    if mode == "ours_edge_owned":
        command.extend(["--model-field", args.ours_model_field])
        if args.ours_model_template:
            command.extend(["--model-template", args.ours_model_template])
        if args.ours_extra_body_json_file:
            command.extend([
                "--extra-body-json-file",
                args.ours_extra_body_json_file,
            ])
        elif args.ours_extra_body_json != "{}":
            command.extend(["--extra-body-json", args.ours_extra_body_json])
        if args.ours_edge_provider_port_by_adapter_json:
            command.extend([
                "--edge-provider-port-by-adapter-json",
                args.ours_edge_provider_port_by_adapter_json,
            ])
        if args.simulate_edge_cache:
            command.append("--simulate-edge-cache")
        if args.edge_prefetch_all:
            command.append("--edge-prefetch-all")
        command.extend(["--edge-adapter-load-ms", str(args.edge_adapter_load_ms)])
        command.extend(["--edge-residual-ttft-ms", str(edge_residual_ttft_ms)])
        command.extend(["--edge-residual-tpot-ms", str(edge_residual_tpot_ms)])
        if edge_cost_source:
            command.extend(["--edge-cost-source", edge_cost_source])
        if edge_overlap_ttft_lead_ms > 0.0:
            command.extend([
                "--edge-overlap-ttft-lead-ms",
                str(edge_overlap_ttft_lead_ms),
            ])
        if edge_overlap_tpot_lead_ms > 0.0:
            command.extend([
                "--edge-overlap-tpot-lead-ms",
                str(edge_overlap_tpot_lead_ms),
            ])
        if edge_overlap_ttft_lead_ms > 0.0 or edge_overlap_tpot_lead_ms > 0.0:
            if edge_overlap_source:
                command.extend(["--edge-overlap-source", edge_overlap_source])
        if args.edge_tpot_remote_every_n_tokens > 1:
            command.extend([
                "--edge-tpot-remote-every-n-tokens",
                str(args.edge_tpot_remote_every_n_tokens),
            ])
        if args.ours_prewarm_adapters_before_measure:
            command.append("--prewarm-adapters-before-measure")
            command.extend([
                "--prewarm-requests-per-adapter",
                str(args.ours_prewarm_requests_per_adapter),
                "--prewarm-concurrency",
                str(args.ours_prewarm_concurrency),
                "--prewarm-max-tokens",
                str(args.ours_prewarm_max_tokens),
                "--prewarm-bucket-rows",
                str(args.ours_prewarm_bucket_rows),
            ])
            if args.ours_include_prewarm_rows:
                command.append("--include-prewarm-rows")
    return command


def display_command(command: list[str]) -> str:
    portable = list(command)
    if portable and portable[0] == sys.executable:
        portable[0] = ".venv/bin/python"
    return " ".join(portable)


def summarize(outputs: list[Path]) -> dict[str, Any]:
    rows = []
    for path in outputs:
        data = load_json(path)
        scenario = data["scenario"]
        summary = data["summary"]
        rows.append({
            "mode": data["mode"],
            "adapter_count": scenario["adapter_count"],
            "workload": scenario["workload"],
            "request_rate": scenario["request_rate"],
            "cloud_cache_slots": scenario["cloud_cache_slots"],
            "edge_cache_slots": scenario["edge_cache_slots"],
            "completed": summary["completed"],
            "failed": summary["failed"],
            "throughput_req_s": summary["throughput_req_s"],
            "slo_attainment": summary["slo_attainment"],
            "p95_ttft_ms": summary["p95_ttft_ms"],
            "p99_ttft_ms": summary["p99_ttft_ms"],
            "mean_e2e_ms": summary["mean_e2e_ms"],
            "p95_e2e_ms": summary["p95_e2e_ms"],
            "p99_e2e_ms": summary["p99_e2e_ms"],
            "mean_e2e_ms_token_based": summary.get(
                "mean_e2e_ms_token_based",
                summary["mean_e2e_ms"],
            ),
            "p95_e2e_ms_token_based": summary.get(
                "p95_e2e_ms_token_based",
                summary["p95_e2e_ms"],
            ),
            "p99_e2e_ms_token_based": summary.get(
                "p99_e2e_ms_token_based",
                summary["p99_e2e_ms"],
            ),
            "mean_tpot_ms": summary["mean_tpot_ms"],
            "p95_tpot_ms": summary["p95_tpot_ms"],
            "p99_tpot_ms": summary["p99_tpot_ms"],
            "mean_tpot_ms_token_based": summary.get(
                "mean_tpot_ms_token_based",
                summary["mean_tpot_ms"],
            ),
            "p95_tpot_ms_token_based": summary.get(
                "p95_tpot_ms_token_based",
                summary["p95_tpot_ms"],
            ),
            "p99_tpot_ms_token_based": summary.get(
                "p99_tpot_ms_token_based",
                summary["p99_tpot_ms"],
            ),
            "cache_hit_rate": summary["cache_hit_rate"],
            "adapter_load_events": summary["adapter_load_events"],
            "edge_adapter_load_events": summary["edge_adapter_load_events"],
            "mean_adapter_load_path_ms": summary["mean_adapter_load_path_ms"],
            "p95_adapter_load_path_ms": summary["p95_adapter_load_path_ms"],
            "mean_edge_residual_ttft_ms": summary["mean_edge_residual_ttft_ms"],
            "p95_edge_residual_ttft_ms": summary["p95_edge_residual_ttft_ms"],
            "mean_edge_residual_tpot_ms": summary["mean_edge_residual_tpot_ms"],
            "p95_edge_residual_tpot_ms": summary["p95_edge_residual_tpot_ms"],
            "mean_raw_edge_residual_ttft_ms": summary.get(
                "mean_raw_edge_residual_ttft_ms",
                summary["mean_edge_residual_ttft_ms"],
            ),
            "p95_raw_edge_residual_ttft_ms": summary.get(
                "p95_raw_edge_residual_ttft_ms",
                summary["p95_edge_residual_ttft_ms"],
            ),
            "mean_raw_edge_residual_tpot_ms": summary.get(
                "mean_raw_edge_residual_tpot_ms",
                summary["mean_edge_residual_tpot_ms"],
            ),
            "p95_raw_edge_residual_tpot_ms": summary.get(
                "p95_raw_edge_residual_tpot_ms",
                summary["p95_edge_residual_tpot_ms"],
            ),
            "mean_raw_edge_residual_tpot_per_token_ms": summary.get(
                "mean_raw_edge_residual_tpot_per_token_ms",
                summary.get("mean_raw_edge_residual_tpot_ms", 0.0),
            ),
            "p95_raw_edge_residual_tpot_per_token_ms": summary.get(
                "p95_raw_edge_residual_tpot_per_token_ms",
                summary.get("p95_raw_edge_residual_tpot_ms", 0.0),
            ),
            "mean_edge_residual_tpot_per_token_ms": summary.get(
                "mean_edge_residual_tpot_per_token_ms",
                summary["mean_edge_residual_tpot_ms"],
            ),
            "p95_edge_residual_tpot_per_token_ms": summary.get(
                "p95_edge_residual_tpot_per_token_ms",
                summary["p95_edge_residual_tpot_ms"],
            ),
            "mean_generated_token_count": summary.get(
                "mean_generated_token_count",
                0.0,
            ),
            "p95_generated_token_count": summary.get(
                "p95_generated_token_count",
                0.0,
            ),
            "mean_raw_edge_residual_tpot_per_generated_token_ms": (
                summary.get(
                    "mean_raw_edge_residual_tpot_per_generated_token_ms",
                    summary.get("mean_raw_edge_residual_tpot_per_token_ms", 0.0),
                )
            ),
            "p95_raw_edge_residual_tpot_per_generated_token_ms": summary.get(
                "p95_raw_edge_residual_tpot_per_generated_token_ms",
                summary.get("p95_raw_edge_residual_tpot_per_token_ms", 0.0),
            ),
            "mean_edge_residual_tpot_per_generated_token_ms": summary.get(
                "mean_edge_residual_tpot_per_generated_token_ms",
                summary.get("mean_edge_residual_tpot_per_token_ms", 0.0),
            ),
            "p95_edge_residual_tpot_per_generated_token_ms": summary.get(
                "p95_edge_residual_tpot_per_generated_token_ms",
                summary.get("p95_edge_residual_tpot_per_token_ms", 0.0),
            ),
            "mean_edge_tpot_remote_multiplier": summary.get(
                "mean_edge_tpot_remote_multiplier",
                0.0,
            ),
            "p95_edge_tpot_remote_multiplier": summary.get(
                "p95_edge_tpot_remote_multiplier",
                0.0,
            ),
            "mean_edge_tpot_remote_multiplier_token_based": summary.get(
                "mean_edge_tpot_remote_multiplier_token_based",
                summary.get("mean_edge_tpot_remote_multiplier", 0.0),
            ),
            "p95_edge_tpot_remote_multiplier_token_based": summary.get(
                "p95_edge_tpot_remote_multiplier_token_based",
                summary.get("p95_edge_tpot_remote_multiplier", 0.0),
            ),
            "mean_edge_overlap_ttft_hidden_ms": summary.get(
                "mean_edge_overlap_ttft_hidden_ms",
                0.0,
            ),
            "p95_edge_overlap_ttft_hidden_ms": summary.get(
                "p95_edge_overlap_ttft_hidden_ms",
                0.0,
            ),
            "mean_edge_overlap_ttft_hidden_fraction": summary.get(
                "mean_edge_overlap_ttft_hidden_fraction",
                0.0,
            ),
            "mean_edge_overlap_tpot_hidden_ms": summary.get(
                "mean_edge_overlap_tpot_hidden_ms",
                0.0,
            ),
            "p95_edge_overlap_tpot_hidden_ms": summary.get(
                "p95_edge_overlap_tpot_hidden_ms",
                0.0,
            ),
            "mean_edge_overlap_tpot_hidden_fraction": summary.get(
                "mean_edge_overlap_tpot_hidden_fraction",
                0.0,
            ),
            "estimated_cloud_total_memory_gib": (
                summary["estimated_cloud_total_memory_gib"]
            ),
            "estimated_edge_adapter_memory_gib": (
                summary["estimated_edge_adapter_memory_gib"]
            ),
            "privacy_exposure": summary["privacy_exposure"],
            "source": str(path),
        })
    grouped: dict[tuple[int, str, float, int, int], dict[str, Any]] = {}
    for row in rows:
        key = (
            int(row["adapter_count"]),
            str(row["workload"]),
            float(row["request_rate"]),
            int(row["cloud_cache_slots"]),
            int(row["edge_cache_slots"]),
        )
        grouped.setdefault(key, {})[row["mode"]] = row
    comparisons = []
    for (
        adapter_count,
        workload,
        request_rate,
        cloud_cache_slots,
        edge_cache_slots,
    ), group in sorted(grouped.items()):
        ours = group.get("ours_edge_owned")
        hot = group.get("all_cloud_hot")
        limited = group.get("all_cloud_cache_limited")
        if ours and hot and limited:
            comparisons.append({
                "adapter_count": adapter_count,
                "workload": workload,
                "request_rate": request_rate,
                "cloud_cache_slots": cloud_cache_slots,
                "edge_cache_slots": edge_cache_slots,
                "ours_p95_delta_vs_hot_cloud_ms": (
                    ours["p95_ttft_ms"] - hot["p95_ttft_ms"]
                ),
                "ours_p95_delta_vs_cache_limited_cloud_ms": (
                    ours["p95_ttft_ms"] - limited["p95_ttft_ms"]
                ),
                "ours_slo_delta_vs_cache_limited_cloud": (
                    ours["slo_attainment"] - limited["slo_attainment"]
                ),
                "cloud_memory_saved_vs_cache_limited_gib": (
                    limited["estimated_cloud_total_memory_gib"]
                    - ours["estimated_cloud_total_memory_gib"]
                ),
                "privacy_exposure_delta": (
                    ours["privacy_exposure"] - limited["privacy_exposure"]
                ),
            })
    return {
        "rows": rows,
        "comparisons": comparisons,
        "aggregate": {
            "scenarios": len(comparisons),
            "mean_ours_p95_delta_vs_hot_cloud_ms": (
                mean(c["ours_p95_delta_vs_hot_cloud_ms"] for c in comparisons)
                if comparisons else 0.0
            ),
            "mean_ours_p95_delta_vs_cache_limited_cloud_ms": (
                mean(
                    c["ours_p95_delta_vs_cache_limited_cloud_ms"]
                    for c in comparisons
                )
                if comparisons else 0.0
            ),
            "ours_p95_wins_vs_cache_limited_cloud": sum(
                1
                for c in comparisons
                if c["ours_p95_delta_vs_cache_limited_cloud_ms"] < 0
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--disable-tokenizer-metrics", action="store_true")
    parser.add_argument("--adapter-manifest", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output-dir", default="multiLora/experiments")
    parser.add_argument("--date", default="20260629")
    parser.add_argument("--adapter-counts", type=int, nargs="+",
                        default=[10, 50, 100])
    parser.add_argument("--workloads", nargs="+", choices=["zipf", "hot_cold"],
                        default=["zipf", "hot_cold"])
    parser.add_argument("--request-rates", type=float, nargs="+",
                        default=[2.0, 4.0, 8.0, 16.0])
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--hot-adapter-fraction", type=float, default=0.2)
    parser.add_argument("--hot-request-fraction", type=float, default=0.8)
    parser.add_argument("--switch-every-requests", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--cloud-cache-slots", type=int, default=8)
    parser.add_argument("--cloud-cache-slot-list", type=int, nargs="+")
    parser.add_argument("--edge-cache-slots", type=int, default=128)
    parser.add_argument("--edge-cache-slot-list", type=int, nargs="+")
    parser.add_argument("--adapter-mb", type=float, default=512.0)
    parser.add_argument("--base-cloud-memory-gib", type=float, default=0.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=120.0)
    parser.add_argument("--max-concurrency", type=int, default=1024)
    parser.add_argument("--alias-adapters", action="store_true")
    parser.add_argument("--skip-dynamic-lora-api", action="store_true")
    parser.add_argument("--include-rows", action="store_true")
    parser.add_argument("--include-system-prompt", action="store_true")
    parser.add_argument("--extra-body-json", default="{}")
    parser.add_argument("--ours-extra-body-json", default="{}")
    parser.add_argument("--ours-extra-body-json-file", default="")
    parser.add_argument("--ours-edge-provider-port-by-adapter-json", default="")
    parser.add_argument("--ours-model-field",
                        choices=["default", "adapter_name", "base_model", "template"],
                        default="base_model")
    parser.add_argument("--ours-model-template", default="{base_model}")
    parser.add_argument("--simulate-edge-cache", action="store_true")
    parser.add_argument("--edge-prefetch-all", action="store_true")
    parser.add_argument("--edge-adapter-load-ms", type=float, default=0.0)
    parser.add_argument("--edge-residual-ttft-ms", type=float, default=0.0)
    parser.add_argument("--edge-residual-tpot-ms", type=float, default=0.0)
    parser.add_argument("--edge-cost-source", default="")
    parser.add_argument("--edge-cost-trace-jsonl")
    parser.add_argument("--edge-cost-trace-percentile",
                        choices=["mean", "p50", "p95", "p99"],
                        default="p95")
    parser.add_argument("--edge-cost-scale", type=float, default=1.0)
    parser.add_argument("--edge-tpot-cost-scale", type=float, default=1.0)
    parser.add_argument("--edge-overlap-ttft-lead-ms", type=float, default=0.0)
    parser.add_argument("--edge-overlap-tpot-lead-ms", type=float, default=0.0)
    parser.add_argument("--edge-overlap-scale", type=float, default=0.0)
    parser.add_argument("--edge-tpot-overlap-scale", type=float)
    parser.add_argument("--edge-overlap-source", default="")
    parser.add_argument("--edge-tpot-remote-every-n-tokens",
                        type=int,
                        default=1)
    parser.add_argument("--ours-prewarm-adapters-before-measure",
                        action="store_true")
    parser.add_argument("--ours-prewarm-requests-per-adapter",
                        type=int,
                        default=1)
    parser.add_argument("--ours-prewarm-concurrency", type=int, default=1)
    parser.add_argument("--ours-prewarm-max-tokens", type=int, default=4)
    parser.add_argument("--ours-prewarm-bucket-rows", type=int, default=0)
    parser.add_argument("--ours-include-prewarm-rows", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cloud_cache_slots_values = args.cloud_cache_slot_list or [
        args.cloud_cache_slots
    ]
    edge_cache_slots_values = args.edge_cache_slot_list or [args.edge_cache_slots]
    edge_residual_ttft_ms, edge_residual_tpot_ms, edge_cost_source = (
        edge_residual_costs(args)
    )
    edge_overlap_ttft_lead_ms, edge_overlap_tpot_lead_ms, edge_overlap_source = (
        edge_overlap_leads(
        args,
        edge_residual_ttft_ms,
        edge_residual_tpot_ms,
        )
    )
    commands: list[list[str]] = []
    outputs: list[Path] = []
    for adapter_count in args.adapter_counts:
        for workload in args.workloads:
            for request_rate in args.request_rates:
                for cloud_cache_slots in cloud_cache_slots_values:
                    for edge_cache_slots in edge_cache_slots_values:
                        for mode in args.modes:
                            output = output_dir / (
                                f"real_serving_{mode}_{workload}_"
                                f"a{adapter_count}_r{request_rate:g}_"
                                f"c{cloud_cache_slots}_e{edge_cache_slots}_"
                                f"{args.date}.json"
                            )
                            command = build_command(
                                args=args,
                                mode=mode,
                                adapter_count=adapter_count,
                                workload=workload,
                                request_rate=request_rate,
                                cloud_cache_slots=cloud_cache_slots,
                                edge_cache_slots=edge_cache_slots,
                                edge_residual_ttft_ms=edge_residual_ttft_ms,
                                edge_residual_tpot_ms=edge_residual_tpot_ms,
                                edge_cost_source=edge_cost_source,
                                edge_overlap_ttft_lead_ms=(
                                    edge_overlap_ttft_lead_ms
                                ),
                                edge_overlap_tpot_lead_ms=(
                                    edge_overlap_tpot_lead_ms
                                ),
                                edge_overlap_source=edge_overlap_source,
                                output=output,
                            )
                            commands.append(command)
                            outputs.append(output)
                            if not args.dry_run:
                                subprocess.run(command, check=True)

    result: dict[str, Any] = {
        "benchmark": "real_serving_cloud_weakness_suite",
        "date": args.date,
        "matrix": {
            "adapter_counts": args.adapter_counts,
            "workloads": args.workloads,
            "request_rates": args.request_rates,
            "cloud_cache_slots": cloud_cache_slots_values,
            "edge_cache_slots": edge_cache_slots_values,
            "modes": args.modes,
            "expected_commands": (
                len(args.adapter_counts)
                * len(args.workloads)
                * len(args.request_rates)
                * len(cloud_cache_slots_values)
                * len(edge_cache_slots_values)
                * len(args.modes)
            ),
        },
        "commands": [display_command(command) for command in commands],
        "dry_run": args.dry_run,
        "edge_residual_cost_ms": edge_residual_ttft_ms,
        "edge_residual_ttft_ms": edge_residual_ttft_ms,
        "edge_residual_tpot_ms": edge_residual_tpot_ms,
        "edge_cost_source": edge_cost_source,
        "edge_overlap_lead_ms": edge_overlap_ttft_lead_ms,
        "edge_overlap_ttft_lead_ms": edge_overlap_ttft_lead_ms,
        "edge_overlap_tpot_lead_ms": edge_overlap_tpot_lead_ms,
        "edge_overlap_source": edge_overlap_source,
        "edge_tpot_remote_every_n_tokens": (
            args.edge_tpot_remote_every_n_tokens
        ),
        "include_system_prompt": args.include_system_prompt,
        "tokenizer": args.tokenizer or args.base_model,
        "tokenizer_metrics_enabled": not args.disable_tokenizer_metrics,
        "cloud_cache_slots": cloud_cache_slots_values,
        "edge_cache_slots": edge_cache_slots_values,
    }
    if not args.dry_run:
        result.update(summarize(outputs))
    summary_path = output_dir / f"real_serving_cloud_weakness_suite_{args.date}.json"
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "dry_run": args.dry_run,
        "commands": len(commands),
        "summary": str(summary_path),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
