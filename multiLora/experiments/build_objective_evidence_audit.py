#!/usr/bin/env python3
"""Build an objective-level evidence audit for the cloud-weakness goal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
A10 = EXP / "real_serving_a10_request_rate_sweep_summary_20260629.json"
A50_A100 = EXP / "real_serving_a50_a100_request_rate_sweep_summary_20260629.json"
HOTCOLD = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
SUITE = EXP / "cloud_weakness_vs_ours_suite_summary_20260629.json"
ONLINE = EXP / "real_serving_hotcold_a100_r10_online_residual_evidence_20260629.json"
COALESCED = EXP / "remote_lora_cxx_coalesced_worker_probe_summary_20260629.json"
MAIN_TABLE = EXP / "weak_scenario_main_proof_table_20260629.md"
OUT_JSON = EXP / "objective_evidence_audit_20260629.json"
OUT_MD = EXP / "objective_evidence_audit_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rows_by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode_key"]): row for row in rows}


def fmt(value: float) -> str:
    return f"{value:.2f}"


def main() -> None:
    a10 = load(A10)
    a50_a100 = load(A50_A100)
    hotcold = load(HOTCOLD)
    suite = load(SUITE)
    online = load(ONLINE)
    coalesced = load(COALESCED)

    adapter_counts = sorted({
        int(row.get("adapter_count", a10["adapter_count"]))
        for row in a10["rows"] + a50_a100["rows"]
    })
    request_rates = sorted({
        float(row["request_rate"])
        for row in a10["rows"] + a50_a100["rows"]
    })
    hotcold_modes = rows_by_mode(hotcold["rows"])
    edge_prefetch = hotcold_modes["edge_prefetch"]
    edge_limited = hotcold_modes["edge_limited"]
    cloud_hot = hotcold_modes["hot"]
    cloud_limited = hotcold_modes["cache_limited"]

    suite_cases = {case["case"]: case for case in suite["cases"]}
    optimized_100 = suite_cases["optimized_target_cloudw4_cloudload100"]
    optimized_500 = suite_cases["optimized_target_cloudw4_cloudload500"]
    current_500 = suite_cases["current_measured_cloudw4_cloudload500"]

    requirements = [
        {
            "requirement": "多 adapter 数量 10/50/100",
            "status": "covered_by_real_serving_and_trace_suite",
            "evidence": (
                f"real serving covers adapter_counts={adapter_counts}; "
                "trace suite covers 10/50/100 x 4 arrival rates."
            ),
            "boundary": (
                "real serving adapters are logical aliases over three downloaded "
                "Qwen3 animal LoRAs; not a distinct-adapter quality benchmark."
            ),
        },
        {
            "requirement": "adapter 请求分布 Zipf / hot-cold",
            "status": "covered",
            "evidence": (
                f"Zipf alpha={a50_a100['zipf_alpha']} in request-rate sweeps; "
                f"hot-cold covered by {HOTCOLD.name}."
            ),
            "boundary": "hot-cold only has real serving summary for A100/R10.",
        },
        {
            "requirement": "并发请求 request-rate sweep",
            "status": "covered_by_real_serving_and_trace_suite",
            "evidence": (
                f"real serving rates={request_rates}; trace suite rates="
                f"{suite['scenario_matrix']['arrival_rates']}."
            ),
            "boundary": (
                "real serving rates are 2/6/10 for A10 and 6/10 for A50/A100; "
                "trace suite extends to 16."
            ),
        },
        {
            "requirement": "cloud LoRA cache 限制",
            "status": "covered",
            "evidence": (
                "real serving uses slots=2 for A10 and slots=8 for A50/A100; "
                f"hot-cold A100 cache-limited cloud hit rate="
                f"{cloud_limited['cache_hit_rate']:.3f}, load events="
                f"{cloud_limited['adapter_load_events']}."
            ),
            "boundary": "cloud cache load path measured through current vLLM APIs.",
        },
        {
            "requirement": "our edge cache/prefetch",
            "status": "covered_as_cost_injection_simulation",
            "evidence": (
                f"edge prefetch p95 TTFT={fmt(edge_prefetch['p95_ttft_ms'])} ms, "
                f"edge cache-limited p95 TTFT={fmt(edge_limited['p95_ttft_ms'])} ms; "
                f"edge memory={edge_prefetch['estimated_edge_adapter_memory_gib']} GiB "
                "for 100 resident adapters."
            ),
            "boundary": (
                "edge cache/prefetch rows are simulated from measured cost anchors "
                "while requests still use cloud base-model serving."
            ),
        },
        {
            "requirement": "指标 TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy",
            "status": "covered_in_summaries",
            "evidence": (
                "real serving rows include p95/p99 TTFT, p95/p99 TPOT, "
                "throughput_req_s, SLO attainment, cache/load events, memory, "
                "and privacy_exposure."
            ),
            "boundary": (
                "energy/power is not yet included in the objective table; quality "
                "metrics are handled by separate LoRA quality ablations."
            ),
        },
        {
            "requirement": "our 接近或超过 all-cloud",
            "status": "partially_proven_for_weak_scenarios",
            "evidence": (
                "A100 hot-cold edge prefetch p95 TTFT is "
                f"{fmt(edge_prefetch['p95_ttft_ms'])} ms vs all-cloud hot-cache "
                f"{fmt(cloud_hot['p95_ttft_ms'])} ms and cache-limited "
                f"{fmt(cloud_limited['p95_ttft_ms'])} ms; privacy exposure "
                "drops from 1.0 to 0.0. Trace suite optimized target wins p95 "
                f"against cache-limited cloud in {optimized_100['p95_wins_vs_cache_limited_cloud']}/"
                f"{optimized_100['scenarios']} scenarios under 100 ms cloud load, "
                f"and {optimized_500['p95_wins_vs_cache_limited_cloud']}/"
                f"{optimized_500['scenarios']} under 500 ms cloud load."
            ),
            "boundary": (
                "Final production proof is not complete: real online Jetson residual "
                "serving has passed smoke/repeated-generate, but full 10/50/100 "
                "request-rate serving still uses placeholder/cost-injection rows."
            ),
        },
    ]

    result = {
        "date": "2026-06-29",
        "experiment": "objective_evidence_audit",
        "objective": (
            "Use partial/mixed/cache/batch scheduling to make edge-owned LoRA "
            "serving approach all-cloud hot-cache performance, and match or "
            "exceed all-cloud under cache-limited, large-catalog, hot/cold "
            "adapter-switching scenarios while preserving edge adapter privacy "
            "and deployment ownership."
        ),
        "sources": {
            "a10_zipf_real_serving": str(A10.relative_to(ROOT)),
            "a50_a100_zipf_real_serving": str(A50_A100.relative_to(ROOT)),
            "a100_hotcold_edge_cache": str(HOTCOLD.relative_to(ROOT)),
            "trace_suite": str(SUITE.relative_to(ROOT)),
            "online_residual_bridge": str(ONLINE.relative_to(ROOT)),
            "cxx_coalesced_probe": str(COALESCED.relative_to(ROOT)),
            "weak_scenario_main_table": str(MAIN_TABLE.relative_to(ROOT)),
        },
        "headline_numbers": {
            "hotcold_a100_all_cloud_hot_p95_ttft_ms": cloud_hot["p95_ttft_ms"],
            "hotcold_a100_cache_limited_p95_ttft_ms": cloud_limited[
                "p95_ttft_ms"],
            "hotcold_a100_ours_prefetch_p95_ttft_ms": edge_prefetch[
                "p95_ttft_ms"],
            "hotcold_a100_ours_limited_p95_ttft_ms": edge_limited[
                "p95_ttft_ms"],
            "hotcold_a100_ours_prefetch_slo": edge_prefetch["slo_attainment"],
            "hotcold_a100_cloud_hot_slo": cloud_hot["slo_attainment"],
            "privacy_exposure_cloud": cloud_hot["privacy_exposure"],
            "privacy_exposure_ours": edge_prefetch["privacy_exposure"],
            "trace_optimized_cloudload100_p95_wins": optimized_100[
                "p95_wins_vs_cache_limited_cloud"],
            "trace_optimized_cloudload500_p95_wins": optimized_500[
                "p95_wins_vs_cache_limited_cloud"],
            "trace_scenarios": optimized_100["scenarios"],
            "current_measured_cloudload500_p95_wins": current_500[
                "p95_wins_vs_cache_limited_cloud"],
        },
        "requirements": requirements,
        "current_blocker": (
            "The claim is strong for designed cloud-weakness baselines and "
            "cost-anchored edge cache/prefetch, but not yet final for full "
            "production real-residual request-rate serving. Recent worker probes "
            "show naive parallel/proxy/C++ coalescing do not improve latency, so "
            "the next proof path should prioritize serving-level cache/batch "
            "scheduler evaluation with grouped-cost anchors or a deeper fused "
            "resident worker."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Objective Evidence Audit",
        "",
        "目标：通过 partial/mixed/cache/batch scheduler 逼近 all-cloud hot-cache，并在 cache-limited、large-catalog、hot/cold switching 等 all-cloud 弱点场景中达到或超过 all-cloud，同时保留 edge-owned adapter 的隐私和部署优势。",
        "",
        "## Headline",
        "",
        "| scenario | all-cloud hot-cache | all-cloud cache-limited | ours edge prefetch | ours edge limited |",
        "|---|---:|---:|---:|---:|",
        f"| A100 hot-cold p95 TTFT | {fmt(cloud_hot['p95_ttft_ms'])} ms | "
        f"{fmt(cloud_limited['p95_ttft_ms'])} ms | "
        f"{fmt(edge_prefetch['p95_ttft_ms'])} ms | "
        f"{fmt(edge_limited['p95_ttft_ms'])} ms |",
        f"| A100 hot-cold p99 TTFT | {fmt(cloud_hot['p99_ttft_ms'])} ms | "
        f"{fmt(cloud_limited['p99_ttft_ms'])} ms | "
        f"{fmt(edge_prefetch['p99_ttft_ms'])} ms | "
        f"{fmt(edge_limited['p99_ttft_ms'])} ms |",
        f"| SLO attainment | {cloud_hot['slo_attainment']:.3f} | "
        f"{cloud_limited['slo_attainment']:.3f} | "
        f"{edge_prefetch['slo_attainment']:.3f} | "
        f"{edge_limited['slo_attainment']:.3f} |",
        f"| privacy exposure | {cloud_hot['privacy_exposure']:.1f} | "
        f"{cloud_limited['privacy_exposure']:.1f} | "
        f"{edge_prefetch['privacy_exposure']:.1f} | "
        f"{edge_limited['privacy_exposure']:.1f} |",
        "",
        "## Requirement Audit",
        "",
        "| requirement | status | evidence | boundary |",
        "|---|---|---|---|",
    ]
    for item in requirements:
        lines.append(
            f"| {item['requirement']} | {item['status']} | "
            f"{item['evidence']} | {item['boundary']} |"
        )
    lines.extend([
        "",
        "## Paper-Facing Table",
        "",
        f"Main proof table: `{MAIN_TABLE.relative_to(ROOT)}`.",
        "",
        "## Current Blocker",
        "",
        result["current_blocker"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "requirements": len(requirements),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
