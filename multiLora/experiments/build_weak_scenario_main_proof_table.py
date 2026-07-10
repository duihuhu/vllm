#!/usr/bin/env python3
"""Build a paper-facing main proof table for cloud-weakness scenarios."""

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
AUDIT = EXP / "objective_evidence_audit_20260629.json"
OUT_JSON = EXP / "weak_scenario_main_proof_table_20260629.json"
OUT_MD = EXP / "weak_scenario_main_proof_table_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mode_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode_key"]): row for row in rows}


def fmt(value: float) -> str:
    return f"{value:.2f}"


def summarize_zipf_rows(data: dict[str, Any], adapter_count: int,
                        request_rate: float) -> dict[str, Any]:
    rows = [
        row for row in data["rows"]
        if int(row.get("adapter_count", adapter_count)) == adapter_count
        and float(row["request_rate"]) == request_rate
    ]
    by_mode = {str(row.get("mode_key", row["mode"])): row for row in rows}
    hot = by_mode.get("hot") or next(row for row in rows if "hot-cache" in row["mode"])
    limited = by_mode.get("cache_limited") or next(
        row for row in rows if "cache-limited" in row["mode"])
    ours = by_mode.get("ours_placeholder") or next(
        row for row in rows if "ours" in row["mode"])
    return {
        "scenario": f"Zipf A{adapter_count} R{request_rate:g}",
        "evidence_type": "real serving, ours placeholder",
        "all_cloud_hot_p95_ttft_ms": hot["p95_ttft_ms"],
        "all_cloud_limited_p95_ttft_ms": limited["p95_ttft_ms"],
        "ours_p95_ttft_ms": ours["p95_ttft_ms"],
        "ours_vs_limited_delta_ms": (
            ours["p95_ttft_ms"] - limited["p95_ttft_ms"]
        ),
        "ours_vs_hot_delta_ms": ours["p95_ttft_ms"] - hot["p95_ttft_ms"],
        "slo_hot": hot["slo_attainment"],
        "slo_limited": limited["slo_attainment"],
        "slo_ours": ours["slo_attainment"],
        "cloud_loras_hot": hot["cloud_resident_loras"],
        "cloud_loras_limited": limited["cloud_resident_loras"],
        "cloud_loras_ours": ours["cloud_resident_loras"],
        "privacy_hot": hot["privacy_exposure"],
        "privacy_ours": ours["privacy_exposure"],
        "boundary": (
            "Ours is base-serving placeholder; useful for cloud-resident-LoRA "
            "and cache stress, not final real residual serving."
        ),
    }


def main() -> None:
    a10 = load(A10)
    a50_a100 = load(A50_A100)
    hotcold = load(HOTCOLD)
    suite = load(SUITE)
    audit = load(AUDIT)

    hotcold_rows = mode_rows(hotcold["rows"])
    hot = hotcold_rows["hot"]
    limited = hotcold_rows["cache_limited"]
    edge_prefetch = hotcold_rows["edge_prefetch"]
    edge_limited = hotcold_rows["edge_limited"]

    proof_rows = [
        summarize_zipf_rows(a10, 10, 10.0),
        summarize_zipf_rows(a50_a100, 50, 10.0),
        summarize_zipf_rows(a50_a100, 100, 10.0),
        {
            "scenario": "Hot-cold A100 R10 edge prefetch",
            "evidence_type": "real serving + cost-anchored edge simulation",
            "all_cloud_hot_p95_ttft_ms": hot["p95_ttft_ms"],
            "all_cloud_limited_p95_ttft_ms": limited["p95_ttft_ms"],
            "ours_p95_ttft_ms": edge_prefetch["p95_ttft_ms"],
            "ours_vs_limited_delta_ms": (
                edge_prefetch["p95_ttft_ms"] - limited["p95_ttft_ms"]
            ),
            "ours_vs_hot_delta_ms": (
                edge_prefetch["p95_ttft_ms"] - hot["p95_ttft_ms"]
            ),
            "slo_hot": hot["slo_attainment"],
            "slo_limited": limited["slo_attainment"],
            "slo_ours": edge_prefetch["slo_attainment"],
            "cloud_loras_hot": hot["cloud_resident_loras"],
            "cloud_loras_limited": limited["cloud_resident_loras"],
            "cloud_loras_ours": edge_prefetch["cloud_resident_loras"],
            "edge_loras_ours": edge_prefetch["edge_resident_loras"],
            "privacy_hot": hot["privacy_exposure"],
            "privacy_ours": edge_prefetch["privacy_exposure"],
            "boundary": hotcold["caveat"],
        },
        {
            "scenario": "Hot-cold A100 R10 edge limited",
            "evidence_type": "real serving + cost-anchored edge simulation",
            "all_cloud_hot_p95_ttft_ms": hot["p95_ttft_ms"],
            "all_cloud_limited_p95_ttft_ms": limited["p95_ttft_ms"],
            "ours_p95_ttft_ms": edge_limited["p95_ttft_ms"],
            "ours_vs_limited_delta_ms": (
                edge_limited["p95_ttft_ms"] - limited["p95_ttft_ms"]
            ),
            "ours_vs_hot_delta_ms": edge_limited["p95_ttft_ms"] - hot[
                "p95_ttft_ms"],
            "slo_hot": hot["slo_attainment"],
            "slo_limited": limited["slo_attainment"],
            "slo_ours": edge_limited["slo_attainment"],
            "cloud_loras_hot": hot["cloud_resident_loras"],
            "cloud_loras_limited": limited["cloud_resident_loras"],
            "cloud_loras_ours": edge_limited["cloud_resident_loras"],
            "edge_loras_ours": edge_limited["edge_resident_loras"],
            "privacy_hot": hot["privacy_exposure"],
            "privacy_ours": edge_limited["privacy_exposure"],
            "boundary": hotcold["caveat"],
        },
    ]

    suite_rows = []
    for case in suite["cases"]:
        if case["our_mode"] != "optimized_target":
            continue
        suite_rows.append({
            "case": case["case"],
            "evidence_type": "trace-level proxy suite",
            "scenarios": case["scenarios"],
            "p95_wins_vs_cache_limited": case[
                "p95_wins_vs_cache_limited_cloud"],
            "slo_wins_vs_cache_limited": case[
                "slo_wins_vs_cache_limited_cloud"],
            "mean_p95_delta_vs_cache_limited_ms": case[
                "mean_p95_delta_vs_cache_limited_cloud_ms"],
            "worst_p95_delta_vs_cache_limited_ms": case[
                "worst_p95_delta_vs_cache_limited_cloud_ms"],
            "privacy_delta": case["privacy_exposure_delta"],
            "boundary": suite["caveat"],
        })

    result = {
        "date": "2026-06-29",
        "experiment": "weak_scenario_main_proof_table",
        "sources": {
            "a10_zipf": str(A10.relative_to(ROOT)),
            "a50_a100_zipf": str(A50_A100.relative_to(ROOT)),
            "hotcold_edge_cache": str(HOTCOLD.relative_to(ROOT)),
            "trace_suite": str(SUITE.relative_to(ROOT)),
            "objective_audit": str(AUDIT.relative_to(ROOT)),
        },
        "main_rows": proof_rows,
        "trace_suite_rows": suite_rows,
        "audit_status": audit["requirements"][-1]["status"],
        "takeaway": (
            "The strongest paper-facing claim today is that, under designed "
            "cloud-weakness scenarios, cost-anchored edge-owned adapter caching "
            "plus partial/mixed/cache/batch scheduling can approach all-cloud "
            "hot-cache performance and beat cache-limited all-cloud while "
            "eliminating cloud adapter privacy exposure. The remaining gap is "
            "full production real-residual request-rate serving."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Weak-Scenario Main Proof Table",
        "",
        "这张表面向论文/汇报主结果：把真实 serving、cost-anchored ours、trace-level suite 分开标注，避免把 projection 写成 production proof。",
        "",
        "## Main Rows",
        "",
        "| scenario | evidence | cloud hot p95 | cloud limited p95 | ours p95 | delta vs limited | SLO hot/limited/ours | cloud LoRAs hot/limited/ours | privacy cloud/ours | boundary |",
        "|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for row in proof_rows:
        lines.append(
            f"| {row['scenario']} | {row['evidence_type']} | "
            f"{fmt(row['all_cloud_hot_p95_ttft_ms'])} | "
            f"{fmt(row['all_cloud_limited_p95_ttft_ms'])} | "
            f"{fmt(row['ours_p95_ttft_ms'])} | "
            f"{fmt(row['ours_vs_limited_delta_ms'])} | "
            f"{row['slo_hot']:.3f}/{row['slo_limited']:.3f}/{row['slo_ours']:.3f} | "
            f"{row['cloud_loras_hot']}/{row['cloud_loras_limited']}/{row['cloud_loras_ours']} | "
            f"{row['privacy_hot']:.1f}/{row['privacy_ours']:.1f} | "
            f"{row['boundary']} |"
        )
    lines.extend([
        "",
        "## Trace-Level Suite",
        "",
        "| case | evidence | p95 wins | SLO wins | mean p95 delta | worst p95 delta | privacy delta | boundary |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in suite_rows:
        lines.append(
            f"| {row['case']} | {row['evidence_type']} | "
            f"{row['p95_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{row['slo_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{fmt(row['mean_p95_delta_vs_cache_limited_ms'])} | "
            f"{fmt(row['worst_p95_delta_vs_cache_limited_ms'])} | "
            f"{row['privacy_delta']:.1f} | {row['boundary']} |"
        )
    lines.extend([
        "",
        "## Takeaway",
        "",
        result["takeaway"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "main_rows": len(proof_rows),
        "trace_rows": len(suite_rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
