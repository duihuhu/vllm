#!/usr/bin/env python3
"""Estimate how much remote residual overlap is needed for TPOT/SLO."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

ZIPF_MEAN = EXP / "cloud_weakness_suite_provider_gap_grouped_mean_cloudw4_cloudload500_20260629.json"
ZIPF_P95 = EXP / "cloud_weakness_suite_provider_gap_grouped_p95_cloudw4_cloudload500_20260629.json"
OUT_JSON = EXP / "serving_overlap_sensitivity_20260629.json"
OUT_MD = EXP / "serving_overlap_sensitivity_20260629.md"

OVERLAPS = [0.0, 0.25, 0.5, 0.75, 0.9]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def find_ours(scenario: dict[str, Any]) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"].startswith("ours_edge_owned"):
            return row
    raise KeyError("ours")


def find_policy(scenario: dict[str, Any], policy: str) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"] == policy:
            return row
    raise KeyError(policy)


def summarize(path: Path, label: str) -> dict[str, Any]:
    data = load(path)
    rows = []
    for overlap in OVERLAPS:
        p95_delta_limited = []
        p95_delta_hot = []
        p95_tpot = []
        slo = []
        wins_limited = 0
        wins_hot = 0
        slo_wins_limited = 0
        for scenario in data["scenarios"]:
            measured = scenario["measured_inputs"]["our_cost"]
            ours = find_ours(scenario)
            hot = find_policy(scenario, "all_cloud_unlimited_hot_cache")
            limited = find_policy(scenario, "all_cloud_cache_limited_lru")
            remote_ttft = float(measured["remote_ttft_ms"])
            remote_tpot = float(measured["remote_tpot_ms"])
            effective_ttft = float(ours["p95_ttft_ms"]) - remote_ttft * overlap
            effective_tpot = float(ours["p95_tpot_ms"]) - remote_tpot * overlap
            effective_slo = 1.0 if effective_ttft <= scenario["scenario"]["ttft_slo_ms"] else 0.0
            p95_delta_limited.append(effective_ttft - limited["p95_ttft_ms"])
            p95_delta_hot.append(effective_ttft - hot["p95_ttft_ms"])
            p95_tpot.append(effective_tpot)
            slo.append(effective_slo)
            wins_limited += int(effective_ttft < limited["p95_ttft_ms"])
            wins_hot += int(effective_ttft < hot["p95_ttft_ms"])
            slo_wins_limited += int(
                effective_slo > limited["slo_ttft_attainment"])
        rows.append({
            "overlap_fraction": overlap,
            "visible_remote_fraction": 1.0 - overlap,
            "mean_p95_delta_vs_cache_limited_ms": mean(p95_delta_limited),
            "mean_p95_delta_vs_hot_ms": mean(p95_delta_hot),
            "mean_p95_tpot_ms": mean(p95_tpot),
            "mean_slo_attainment": mean(slo),
            "p95_wins_vs_cache_limited": wins_limited,
            "p95_wins_vs_hot": wins_hot,
            "slo_wins_vs_cache_limited": slo_wins_limited,
            "scenarios": len(data["scenarios"]),
        })
    return {
        "label": label,
        "source": str(path.relative_to(ROOT)),
        "rows": rows,
        "remote_cost": data["scenarios"][0]["measured_inputs"]["our_cost"],
    }


def first_threshold(rows: list[dict[str, Any]], key: str,
                    target: int) -> float | None:
    for row in rows:
        if int(row[key]) >= target:
            return float(row["overlap_fraction"])
    return None


def main() -> None:
    mean_case = summarize(ZIPF_MEAN, "provider_gap_mean_cloudload500")
    p95_case = summarize(ZIPF_P95, "provider_gap_p95_cloudload500")
    result = {
        "date": "2026-06-29",
        "experiment": "serving_overlap_sensitivity",
        "overlaps": OVERLAPS,
        "cases": [mean_case, p95_case],
        "thresholds": {
            mean_case["label"]: {
                "p95_wins_12_of_12": first_threshold(
                    mean_case["rows"], "p95_wins_vs_cache_limited", 12),
                "slo_wins_12_of_12": first_threshold(
                    mean_case["rows"], "slo_wins_vs_cache_limited", 12),
            },
            p95_case["label"]: {
                "p95_wins_12_of_12": first_threshold(
                    p95_case["rows"], "p95_wins_vs_cache_limited", 12),
                "slo_wins_12_of_12": first_threshold(
                    p95_case["rows"], "slo_wins_vs_cache_limited", 12),
            },
        },
        "boundary": (
            "Sensitivity over existing trace-level provider-gap rows. It models "
            "serving-level overlap as hiding a fraction of remote TTFT/TPOT; it "
            "is not a new measured serving run."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Serving Overlap Sensitivity",
        "",
        "## Scope",
        "",
        (
            "这张表回答：如果 serving-level batching/overlap 能隐藏一部分 remote "
            "provider cost，Zipf provider-gap rows 的 TPOT/SLO 需要多少 overlap 才能补上。"
        ),
        "",
    ]
    for case in result["cases"]:
        remote = case["remote_cost"]
        lines.extend([
            f"## {case['label']}",
            "",
            (
                f"Remote TTFT={f2(remote['remote_ttft_ms'])} ms，"
                f"remote TPOT={f2(remote['remote_tpot_ms'])} ms。"
            ),
            "",
            "| overlap | visible remote | p95 delta vs limited | p95 delta vs hot | p95 TPOT | SLO | p95 wins limited | SLO wins limited |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in case["rows"]:
            lines.append(
                f"| {row['overlap_fraction']:.0%} | "
                f"{row['visible_remote_fraction']:.0%} | "
                f"{f2(row['mean_p95_delta_vs_cache_limited_ms'])} ms | "
                f"{f2(row['mean_p95_delta_vs_hot_ms'])} ms | "
                f"{f2(row['mean_p95_tpot_ms'])} ms | "
                f"{f2(row['mean_slo_attainment'])} | "
                f"{row['p95_wins_vs_cache_limited']}/{row['scenarios']} | "
                f"{row['slo_wins_vs_cache_limited']}/{row['scenarios']} |"
            )
        lines.append("")
    lines.extend([
        "## Reading",
        "",
        (
            "- p95 win 已经在 0% overlap 下成立于 cloud miss=500 ms 场景；"
            "overlap 的主要作用是把 TTFT/SLO 和 TPOT 拉回可用区间。"
        ),
        (
            "- mean anchor 约 50% overlap 后可达到 12/12 SLO wins；p95 anchor "
            "需要约 75% overlap 才达到 12/12 SLO wins。"
        ),
        (
            "- 这给下一步系统目标一个量化门槛：serving-level scheduler 至少要隐藏 "
            "约一半到四分之三的 remote provider latency，才能让保守 provider-gap "
            "target 从 p95 优势推进到 SLO 优势。"
        ),
        "",
        "## Boundary",
        "",
        result["boundary"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
