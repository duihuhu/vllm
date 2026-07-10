"""Summarize hot/cold all-cloud baselines with online residual evidence."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

TRACE = EXP / (
    "vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_"
    "codec_multi_request_smoke_qwen3_0p6b_meow_20260629.provider_trace.jsonl"
)
SMOKE = EXP / (
    "vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_"
    "codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json"
)
EDGE_CACHE = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
OUT_JSON = EXP / (
    "real_serving_hotcold_a100_r10_online_residual_evidence_20260629.json"
)
OUT_MD = EXP / (
    "real_serving_hotcold_a100_r10_online_residual_evidence_20260629.md"
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def fmt(value: float) -> str:
    return f"{value:.2f}"


def main() -> None:
    smoke = load_json(SMOKE)
    edge_cache = load_json(EDGE_CACHE)
    trace_rows = [
        json.loads(line)
        for line in TRACE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    compute_ms = [float(row["compute_ms"]) for row in trace_rows]
    encode_ms = [float(row["encode_ms"]) for row in trace_rows]
    decode_ms = [float(row["decode_ms"]) for row in trace_rows]
    activation_bytes = [int(row["activation_payload_bytes"]) for row in trace_rows]
    delta_bytes = [int(row["delta_bytes"]) for row in trace_rows]
    step_chunks = [trace_rows[i:i + 4] for i in range(0, len(trace_rows), 4)]
    step_stats = []
    for step_id, chunk in enumerate(step_chunks):
        step_stats.append({
            "step_id": step_id,
            "kind": "prefill" if step_id == 0 else "decode",
            "module_count": len(chunk),
            "compute_ms": sum(float(row["compute_ms"]) for row in chunk),
            "encode_ms": sum(float(row["encode_ms"]) for row in chunk),
            "decode_ms": sum(float(row["decode_ms"]) for row in chunk),
            "activation_bytes": sum(
                int(row["activation_payload_bytes"]) for row in chunk),
            "delta_bytes": sum(int(row["delta_bytes"]) for row in chunk),
        })

    online_trace_summary = {
        "status": smoke["status"],
        "num_prompts": smoke["num_prompts"],
        "max_tokens": smoke["max_tokens"],
        "provider_trace_rows": len(trace_rows),
        "expected_provider_meta_count": smoke["expected_provider_meta_count"],
        "calls_by_layer": smoke["calls_by_layer"],
        "wire_dtypes_seen_by_layer": smoke["wire_dtypes_seen_by_layer"],
        "codec_backends_by_layer": smoke["codec_backends_by_layer"],
        "unique_backends": smoke["unique_backends"],
        "total_server_compute_ms": sum(compute_ms),
        "mean_provider_call_compute_ms": statistics.mean(compute_ms),
        "p95_provider_call_compute_ms": percentile(compute_ms, 95),
        "total_server_encode_ms": sum(encode_ms),
        "total_server_decode_ms": sum(decode_ms),
        "total_activation_bytes": sum(activation_bytes),
        "total_delta_bytes": sum(delta_bytes),
        "prefill_four_module_compute_ms": step_stats[0]["compute_ms"],
        "decode_four_module_compute_ms_mean": statistics.mean(
            row["compute_ms"] for row in step_stats[1:]),
        "decode_four_module_compute_ms_p95": percentile(
            [row["compute_ms"] for row in step_stats[1:]], 95),
        "step_stats": step_stats,
    }

    selected_modes = [
        "all-cloud hot-cache",
        "all-cloud cache-limited",
        "ours edge prefetch-all",
        "ours edge cache-limited",
    ]
    rows = [
        row for row in edge_cache["rows"]
        if row.get("mode") in selected_modes
    ]

    result = {
        "date": "2026-06-29",
        "experiment": "hotcold_a100_online_residual_evidence_bridge",
        "goal": (
            "Connect all-cloud weak-scenario serving results with the real "
            "online Jetson residual smoke, without claiming full request-rate "
            "hybrid serving is complete."
        ),
        "baseline_source": str(EDGE_CACHE.relative_to(ROOT)),
        "online_smoke_source": str(SMOKE.relative_to(ROOT)),
        "online_trace_source": str(TRACE.relative_to(ROOT)),
        "rows": rows,
        "online_trace_summary": online_trace_summary,
        "requirement_status": [
            {
                "requirement": "10/50/100 adapter all-cloud weak scenarios",
                "status": "covered_for_serving_baselines",
                "evidence": (
                    "Zipf sweeps for 10/50/100 and hot/cold 100-adapter "
                    "serving summaries exist."
                ),
            },
            {
                "requirement": "cloud LoRA cache limit",
                "status": "covered",
                "evidence": "all-cloud cache-limited rows use cloud_cache_slots=8.",
            },
            {
                "requirement": "our edge cache/prefetch",
                "status": "measured_cost_simulation",
                "evidence": (
                    "edge prefetch-all and edge cache-limited rows inject "
                    "measured optimized residual and Jetson adapter-load costs."
                ),
            },
            {
                "requirement": "real online Jetson residual path",
                "status": "covered_as_smoke_not_request_rate",
                "evidence": (
                    "vLLM forward produced 20 provider-side trace rows for "
                    "batched prefill + 4 decode steps over four layer0 modules."
                ),
            },
            {
                "requirement": "full our request-rate benchmark with real residual",
                "status": "remaining",
                "evidence": (
                    "Current request-rate ours rows are placeholder/cost-injection; "
                    "persistent multi-connection residual serving is still needed."
                ),
            },
        ],
        "claim_boundary": (
            "The current evidence supports that our design can approach or beat "
            "all-cloud in 100-adapter hot/cold weak scenarios under measured-cost "
            "edge residual/cache assumptions, and that the real online residual "
            "path works at smoke scale. It does not yet prove full request-rate "
            "hybrid serving with real residual workers."
        ),
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Hot/Cold 100-Adapter Online Residual Evidence Bridge",
        "",
        "这份文件把三类证据放在一起：真实 all-cloud 弱点场景、ours "
        "edge cache/cost 对比，以及真实 online Jetson residual smoke。它的目的"
        "是收紧 claim 边界，而不是把 smoke 包装成完整 request-rate serving。",
        "",
        "## Serving Baseline",
        "",
        "| mode | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cloud LoRAs | "
        "edge LoRAs | cloud memory | edge memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {fmt(row['p95_ttft_ms'])} ms | "
            f"{fmt(row['p99_ttft_ms'])} ms | {fmt(row['p95_tpot_ms'])} ms | "
            f"{row['slo_attainment'] * 100:.1f}% | "
            f"{row['cloud_resident_loras']} | {row['edge_resident_loras']} | "
            f"{fmt(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{fmt(row['estimated_edge_adapter_memory_gib'])} GiB | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## Online Residual Smoke",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| status | {online_trace_summary['status']} |",
        f"| prompts | {online_trace_summary['num_prompts']} |",
        f"| max decode tokens | {online_trace_summary['max_tokens']} |",
        f"| provider trace rows | {online_trace_summary['provider_trace_rows']} |",
        f"| expected provider calls | "
        f"{online_trace_summary['expected_provider_meta_count']} |",
        f"| total server compute | "
        f"{fmt(online_trace_summary['total_server_compute_ms'])} ms |",
        f"| prefill four-module compute | "
        f"{fmt(online_trace_summary['prefill_four_module_compute_ms'])} ms |",
        f"| mean decode four-module compute | "
        f"{fmt(online_trace_summary['decode_four_module_compute_ms_mean'])} ms |",
        f"| p95 decode four-module compute | "
        f"{fmt(online_trace_summary['decode_four_module_compute_ms_p95'])} ms |",
        f"| total activation bytes | "
        f"{online_trace_summary['total_activation_bytes']} |",
        f"| total delta bytes | {online_trace_summary['total_delta_bytes']} |",
        "",
        "20 次 provider call 来自 `(1 prefill + 4 decode) * 4 modules`。"
        "这证明真实 vLLM forward 已经通过 scheduler-owned metadata 调到 "
        "Jetson CUDA real-weight workers，并且 mixed wire/torch_cuda codec 生效。",
        "",
        "## Claim Boundary",
        "",
        result["claim_boundary"],
        "",
        "## Requirement Status",
        "",
        "| requirement | status | evidence |",
        "|---|---|---|",
    ])
    for item in result["requirement_status"]:
        lines.append(
            f"| {item['requirement']} | {item['status']} | {item['evidence']} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "online_status": online_trace_summary["status"],
        "provider_trace_rows": online_trace_summary["provider_trace_rows"],
        "total_server_compute_ms": online_trace_summary[
            "total_server_compute_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
