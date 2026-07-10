#!/usr/bin/env python3
"""Project the effect of coalescing per-module Edge LoRA RPCs."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
EDGE = EXP / "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_roundtrip_20260629.json"
TRACE = EXP / (
    "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_roundtrip_"
    "20260629.provider_trace.jsonl"
)
GROUPED = EXP / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
LOCAL = EXP / "vllm_local_lora_repeated_generate_qwen3_0p6b_meow_r6_i0p2_20260629.json"
HOTCOLD = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
OUT_JSON = EXP / "coalesced_rpc_projection_20260629.json"
OUT_MD = EXP / "coalesced_rpc_projection_20260629.md"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def grouped_anchor(summary: dict[str, Any], batch: int) -> dict[str, float]:
    row = next(
        item for item in summary["rows"]
        if item["name"] == f"b{batch}_grouped"
    )
    return {
        "mean_roundtrip_ms": float(row["mean_roundtrip_ms"]),
        "p95_roundtrip_ms": float(row["p95_roundtrip_ms"]),
        "mean_compute_ms": float(row["mean_compute_ms"]),
    }


def summarize_values(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values) if values else 0.0,
        "p50_ms": statistics.median(values) if values else 0.0,
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "max_ms": max(values) if values else 0.0,
    }


def main() -> None:
    edge = load_json(EDGE)
    local = load_json(LOCAL)
    grouped = load_json(GROUPED)
    hotcold = load_json(HOTCOLD)
    trace = load_jsonl(TRACE)

    calls_per_round = int(edge["summary"]["expected_provider_calls_per_round"])
    modules_per_step = 4
    steps_per_round = calls_per_round // modules_per_step
    if calls_per_round % modules_per_step:
        raise ValueError("provider calls per round must be divisible by 4")

    b8_anchor = grouped_anchor(grouped, 8)
    b16_anchor = grouped_anchor(grouped, 16)
    round_rows = []
    all_step_rows = []
    for round_id, edge_round in enumerate(edge["round_rows"]):
        chunk = trace[round_id * calls_per_round:(round_id + 1) * calls_per_round]
        current_rpc_sum = sum(float(row["provider_roundtrip_ms"]) for row in chunk)
        step_rows = []
        for step_id in range(steps_per_round):
            step = chunk[
                step_id * modules_per_step:(step_id + 1) * modules_per_step
            ]
            roundtrips = [float(row["provider_roundtrip_ms"]) for row in step]
            compute = [float(row.get("compute_ms", 0.0)) for row in step]
            request_bytes = [int(row.get("request_payload_bytes", 0)) for row in step]
            response_bytes = [
                int(row.get("response_payload_bytes", 0)) for row in step
            ]
            step_row = {
                "round_id": round_id,
                "step_id": step_id,
                "kind": "prefill" if step_id == 0 else "decode",
                "module_calls": len(step),
                "current_rpc_sum_ms": sum(roundtrips),
                "current_rpc_max_ms": max(roundtrips),
                "server_compute_sum_ms": sum(compute),
                "request_payload_sum_bytes": sum(request_bytes),
                "response_payload_sum_bytes": sum(response_bytes),
            }
            step_rows.append(step_row)
            all_step_rows.append(step_row)
        projected_max = sum(row["current_rpc_max_ms"] for row in step_rows)
        projected_b8_mean = steps_per_round * b8_anchor["mean_roundtrip_ms"]
        projected_b8_p95 = steps_per_round * b8_anchor["p95_roundtrip_ms"]
        projected_b16_mean = steps_per_round * b16_anchor["mean_roundtrip_ms"]
        local_elapsed = float(local["round_rows"][round_id]["elapsed_ms"])
        round_rows.append({
            "round_id": round_id,
            "local_generate_ms": local_elapsed,
            "edge_generate_ms": float(edge_round["elapsed_ms"]),
            "current_rpc_sum_ms": current_rpc_sum,
            "projected_step_max_rpc_sum_ms": projected_max,
            "projected_b8_grouped_mean_rpc_sum_ms": projected_b8_mean,
            "projected_b8_grouped_p95_rpc_sum_ms": projected_b8_p95,
            "projected_b16_grouped_mean_rpc_sum_ms": projected_b16_mean,
            "estimated_generate_step_max_ms": (
                local_elapsed + projected_max
            ),
            "estimated_generate_b8_grouped_mean_ms": (
                local_elapsed + projected_b8_mean
            ),
            "estimated_generate_b8_grouped_p95_ms": (
                local_elapsed + projected_b8_p95
            ),
            "estimated_generate_b16_grouped_mean_ms": (
                local_elapsed + projected_b16_mean
            ),
            "steps": step_rows,
        })

    current_edge_generate = [
        float(row["edge_generate_ms"]) for row in round_rows
    ]
    local_generate = [float(row["local_generate_ms"]) for row in round_rows]
    estimated_b8 = [
        float(row["estimated_generate_b8_grouped_mean_ms"])
        for row in round_rows
    ]
    estimated_b8_p95_anchor = [
        float(row["estimated_generate_b8_grouped_p95_ms"])
        for row in round_rows
    ]
    estimated_step_max = [
        float(row["estimated_generate_step_max_ms"]) for row in round_rows
    ]

    serving_rows = {
        row["mode_key"]: row
        for row in hotcold["rows"]
    }
    result = {
        "date": "2026-06-29",
        "experiment": "coalesced_rpc_projection",
        "sources": {
            "edge_repeated": str(EDGE.relative_to(ROOT)),
            "provider_trace": str(TRACE.relative_to(ROOT)),
            "local_repeated": str(LOCAL.relative_to(ROOT)),
            "grouped_anchor": str(GROUPED.relative_to(ROOT)),
            "serving_hotcold": str(HOTCOLD.relative_to(ROOT)),
        },
        "call_structure": {
            "calls_per_round": calls_per_round,
            "modules_per_step": modules_per_step,
            "steps_per_round": steps_per_round,
            "current_calls_per_round": calls_per_round,
            "coalesced_calls_per_round_target": steps_per_round,
            "roundtrip_count_reduction": calls_per_round / steps_per_round,
        },
        "grouped_trace_replay_anchors": {
            "batch8": b8_anchor,
            "batch16": b16_anchor,
        },
        "generate_summary": {
            "local": summarize_values(local_generate),
            "current_edge": summarize_values(current_edge_generate),
            "projected_coalesced_step_max": summarize_values(estimated_step_max),
            "projected_coalesced_b8_grouped_mean_anchor": summarize_values(
                estimated_b8),
            "projected_coalesced_b8_grouped_p95_anchor": summarize_values(
                estimated_b8_p95_anchor),
        },
        "serving_context": {
            "all_cloud_hot_cache_p95_ttft_ms": serving_rows["hot"][
                "p95_ttft_ms"],
            "all_cloud_cache_limited_p95_ttft_ms": serving_rows[
                "cache_limited"]["p95_ttft_ms"],
            "ours_edge_prefetch_p95_ttft_ms_with_b8_grouped_anchor": (
                serving_rows["edge_prefetch"]["p95_ttft_ms"]
            ),
            "ours_edge_cache_limited_p95_ttft_ms_with_b8_grouped_anchor": (
                serving_rows["edge_limited"]["p95_ttft_ms"]
            ),
            "privacy_exposure_ours": serving_rows["edge_prefetch"][
                "privacy_exposure"],
            "privacy_exposure_cloud": serving_rows["hot"]["privacy_exposure"],
        },
        "step_summary": {
            "current_step_rpc_sum": summarize_values([
                float(row["current_rpc_sum_ms"]) for row in all_step_rows
            ]),
            "current_step_rpc_max": summarize_values([
                float(row["current_rpc_max_ms"]) for row in all_step_rows
            ]),
            "server_compute_sum": summarize_values([
                float(row["server_compute_sum_ms"]) for row in all_step_rows
            ]),
            "request_payload_sum_bytes_mean": statistics.mean(
                float(row["request_payload_sum_bytes"]) for row in all_step_rows
            ),
            "response_payload_sum_bytes_mean": statistics.mean(
                float(row["response_payload_sum_bytes"]) for row in all_step_rows
            ),
        },
        "round_rows": round_rows,
        "conclusion": (
            "The real repeated-generate path currently pays 20 provider "
            "round trips per round. A coalesced module RPC protocol would reduce "
            "that to 5 step-level calls for the same layer0 scope. Using the "
            "measured batch=8 grouped CUDA replay mean RTT as an anchor, the "
            "estimated repeated-generate mean falls close to local-LoRA latency "
            "plus about 357 ms of edge residual communication. This is a design "
            "target, not an implemented end-to-end result; cross-module "
            "coalescing still needs a real provider protocol because qkv/o/"
            "gate_up/down have different shapes and ranks."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    gen = result["generate_summary"]
    serving = result["serving_context"]
    lines = [
        "# Coalesced RPC Projection",
        "",
        "This projection uses the real repeated-generate provider trace and asks "
        "what happens if each step's qkv/o/gate_up/down RPCs are coalesced into "
        "one provider operation. It is a design target, not an implemented "
        "end-to-end result.",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| current provider calls / round | {calls_per_round} |",
        f"| coalesced target calls / round | {steps_per_round} |",
        f"| roundtrip count reduction | "
        f"{result['call_structure']['roundtrip_count_reduction']:.1f}x |",
        f"| batch=8 grouped anchor mean RTT | "
        f"{b8_anchor['mean_roundtrip_ms']:.2f} ms |",
        f"| batch=8 grouped anchor p95 RTT | "
        f"{b8_anchor['p95_roundtrip_ms']:.2f} ms |",
        "",
        "## Generate Projection",
        "",
        "| path | mean generate | p95 generate |",
        "|---|---:|---:|",
        f"| local LoRA | {gen['local']['mean_ms']:.2f} ms | "
        f"{gen['local']['p95_ms']:.2f} ms |",
        f"| current edge residual | {gen['current_edge']['mean_ms']:.2f} ms | "
        f"{gen['current_edge']['p95_ms']:.2f} ms |",
        f"| projected coalesced, step max | "
        f"{gen['projected_coalesced_step_max']['mean_ms']:.2f} ms | "
        f"{gen['projected_coalesced_step_max']['p95_ms']:.2f} ms |",
        f"| projected coalesced, b8 grouped mean anchor | "
        f"{gen['projected_coalesced_b8_grouped_mean_anchor']['mean_ms']:.2f} ms | "
        f"{gen['projected_coalesced_b8_grouped_mean_anchor']['p95_ms']:.2f} ms |",
        f"| projected coalesced, b8 grouped p95 anchor | "
        f"{gen['projected_coalesced_b8_grouped_p95_anchor']['mean_ms']:.2f} ms | "
        f"{gen['projected_coalesced_b8_grouped_p95_anchor']['p95_ms']:.2f} ms |",
        "",
        "## Serving Context",
        "",
        "| mode | p95 TTFT | privacy exposure |",
        "|---|---:|---:|",
        f"| all-cloud hot-cache | "
        f"{serving['all_cloud_hot_cache_p95_ttft_ms']:.2f} ms | "
        f"{serving['privacy_exposure_cloud']:.1f} |",
        f"| all-cloud cache-limited | "
        f"{serving['all_cloud_cache_limited_p95_ttft_ms']:.2f} ms | "
        f"{serving['privacy_exposure_cloud']:.1f} |",
        f"| ours edge prefetch, b8 grouped anchor | "
        f"{serving['ours_edge_prefetch_p95_ttft_ms_with_b8_grouped_anchor']:.2f} ms | "
        f"{serving['privacy_exposure_ours']:.1f} |",
        f"| ours edge cache-limited, b8 grouped anchor | "
        f"{serving['ours_edge_cache_limited_p95_ttft_ms_with_b8_grouped_anchor']:.2f} ms | "
        f"{serving['privacy_exposure_ours']:.1f} |",
        "",
        "## Conclusion",
        "",
        result["conclusion"],
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "current_edge_mean_ms": gen["current_edge"]["mean_ms"],
        "projected_b8_grouped_mean_ms": gen[
            "projected_coalesced_b8_grouped_mean_anchor"]["mean_ms"],
        "roundtrip_count_reduction": result["call_structure"][
            "roundtrip_count_reduction"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
