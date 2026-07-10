#!/usr/bin/env python3
"""Build a focused proof for approaching/exceeding all-cloud performance."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

ZIPF_MEAN_100 = EXP / (
    "cloud_weakness_suite_provider_gap_grouped_mean_cloudw4_"
    "cloudload100_20260629.json"
)
ZIPF_MEAN_500 = EXP / (
    "cloud_weakness_suite_provider_gap_grouped_mean_cloudw4_"
    "cloudload500_20260629.json"
)
ZIPF_P95_100 = EXP / (
    "cloud_weakness_suite_provider_gap_grouped_p95_cloudw4_"
    "cloudload100_20260629.json"
)
ZIPF_P95_500 = EXP / (
    "cloud_weakness_suite_provider_gap_grouped_p95_cloudw4_"
    "cloudload500_20260629.json"
)
OVERLAP = EXP / "serving_overlap_sensitivity_20260629.json"
HOTCOLD = EXP / "hotcold_provider_gap_proof_20260629.json"

OUT_JSON = EXP / "approach_or_exceed_all_cloud_proof_20260629.json"
OUT_MD = EXP / "approach_or_exceed_all_cloud_proof_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def find_policy(scenario: dict[str, Any], policy: str) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"] == policy:
            return row
    raise KeyError(policy)


def find_ours(scenario: dict[str, Any]) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"].startswith("ours_edge_owned"):
            return row
    raise KeyError("ours")


def summarize_zipf(
    path: Path,
    label: str,
    cloud_load_label: str,
) -> dict[str, Any]:
    data = load(path)
    scenarios = data["scenarios"]
    comparisons = [
        scenario["comparison"]["ours_vs_cloud_cache_limited"]
        for scenario in scenarios
    ]
    hot_comparisons = [
        scenario["comparison"]["ours_vs_cloud_hot"] for scenario in scenarios
    ]
    hot_rows = [
        find_policy(scenario, "all_cloud_unlimited_hot_cache")
        for scenario in scenarios
    ]
    limited_rows = [
        find_policy(scenario, "all_cloud_cache_limited_lru")
        for scenario in scenarios
    ]
    ours_rows = [find_ours(scenario) for scenario in scenarios]
    return {
        "label": label,
        "source": str(path.relative_to(ROOT)),
        "scenarios": len(scenarios),
        "adapter_counts": sorted({
            scenario["scenario"]["adapters"] for scenario in scenarios
        }),
        "request_rates": sorted({
            scenario["scenario"]["arrival_rate"] for scenario in scenarios
        }),
        "zipf_alpha": scenarios[0]["scenario"]["zipf_alpha"],
        "cloud_cache_slots": scenarios[0]["scenario"]["cloud_cache_slots"],
        "edge_cache_slots": scenarios[0]["scenario"]["edge_cache_slots"],
        "requests_per_scenario": scenarios[0]["scenario"]["requests"],
        "cloud_load_label": cloud_load_label,
        "mean_hot_p95_ttft_ms": mean(row["p95_ttft_ms"] for row in hot_rows),
        "mean_limited_p95_ttft_ms": mean(
            row["p95_ttft_ms"] for row in limited_rows
        ),
        "mean_ours_p95_ttft_ms": mean(row["p95_ttft_ms"] for row in ours_rows),
        "mean_ours_p99_ttft_ms": mean(row["p99_ttft_ms"] for row in ours_rows),
        "mean_ours_p95_tpot_ms": mean(row["p95_tpot_ms"] for row in ours_rows),
        "mean_ours_throughput_req_s": mean(
            row["throughput_req_s"] for row in ours_rows
        ),
        "mean_ours_slo": mean(row["slo_ttft_attainment"] for row in ours_rows),
        "mean_cloud_limited_slo": mean(
            row["slo_ttft_attainment"] for row in limited_rows
        ),
        "cloud_adapter_load_events": sum(
            int(row["adapter_load_events"]) for row in limited_rows
        ),
        "our_adapter_load_events": sum(
            int(row["adapter_load_events"]) for row in ours_rows
        ),
        "cloud_limited_cache_hit_rate": mean(
            row["cache_hit_rate"] for row in limited_rows
        ),
        "our_cache_hit_rate": mean(row["cache_hit_rate"] for row in ours_rows),
        "cloud_memory_saved_gib": mean(
            item["cloud_adapter_memory_saved_gib"] for item in comparisons
        ),
        "privacy_delta": mean(
            item["privacy_exposure_delta"] for item in comparisons
        ),
        "p95_wins_vs_cache_limited": sum(
            int(item["ours_better_p95"]) for item in comparisons
        ),
        "slo_wins_vs_cache_limited": sum(
            int(item["ours_better_slo"]) for item in comparisons
        ),
        "p95_wins_vs_hot": sum(
            int(item["p95_ttft_delta_ms"] < 0) for item in hot_comparisons
        ),
        "mean_p95_delta_vs_limited_ms": mean(
            item["p95_ttft_delta_ms"] for item in comparisons
        ),
        "mean_p99_delta_vs_limited_ms": mean(
            item["p99_ttft_delta_ms"] for item in comparisons
        ),
        "mean_p95_delta_vs_hot_ms": mean(
            item["p95_ttft_delta_ms"] for item in hot_comparisons
        ),
        "mean_p95_ratio_vs_hot": mean(
            ours["p95_ttft_ms"] / hot["p95_ttft_ms"]
            for ours, hot in zip(ours_rows, hot_rows, strict=True)
        ),
    }


def overlap_approach_rows(zipf_path: Path, overlap_case: dict[str, Any],
                          anchor_label: str) -> list[dict[str, Any]]:
    data = load(zipf_path)
    scenarios = data["scenarios"]
    rows = []
    for overlap_row in overlap_case["rows"]:
        overlap = float(overlap_row["overlap_fraction"])
        effective_p95 = []
        hot_p95 = []
        limited_p95 = []
        ratios = []
        for scenario in scenarios:
            measured = scenario["measured_inputs"]["our_cost"]
            ours = find_ours(scenario)
            hot = find_policy(scenario, "all_cloud_unlimited_hot_cache")
            limited = find_policy(scenario, "all_cloud_cache_limited_lru")
            effective = (
                float(ours["p95_ttft_ms"])
                - float(measured["remote_ttft_ms"]) * overlap
            )
            effective_p95.append(effective)
            hot_p95.append(float(hot["p95_ttft_ms"]))
            limited_p95.append(float(limited["p95_ttft_ms"]))
            ratios.append(effective / float(hot["p95_ttft_ms"]))
        rows.append({
            "anchor": anchor_label,
            "overlap_fraction": overlap,
            "visible_remote_fraction": 1.0 - overlap,
            "mean_effective_ours_p95_ms": mean(effective_p95),
            "mean_hot_p95_ms": mean(hot_p95),
            "mean_limited_p95_ms": mean(limited_p95),
            "mean_gap_vs_hot_ms": mean(
                ours - hot
                for ours, hot in zip(effective_p95, hot_p95, strict=True)
            ),
            "mean_gap_vs_limited_ms": mean(
                ours - limited
                for ours, limited in zip(
                    effective_p95, limited_p95, strict=True
                )
            ),
            "mean_ratio_vs_hot": mean(ratios),
            "p95_wins_vs_hot": sum(
                int(ours < hot)
                for ours, hot in zip(effective_p95, hot_p95, strict=True)
            ),
            "scenarios": len(scenarios),
            "slo_wins_vs_limited": overlap_row["slo_wins_vs_cache_limited"],
        })
    return rows


def summarize_hotcold() -> dict[str, Any]:
    data = load(HOTCOLD)
    baseline = {row["mode_key"]: row for row in data["baseline_rows"]}
    provider = {row["mode_key"]: row for row in data["provider_gap_rows"]}
    hot = baseline["hot"]
    limited = baseline["cache_limited"]
    selected = [
        provider["provider_gap_prefetch_mean"],
        provider["provider_gap_prefetch_p95"],
        provider["provider_gap_limited_mean"],
        provider["provider_gap_limited_p95"],
    ]
    rows = []
    for row in selected:
        rows.append({
            "case": row["mode_key"],
            "residual_anchor_ms": row["mean_edge_residual_ttft_ms"],
            "cloud_hot_p95_ms": hot["p95_ttft_ms"],
            "cloud_limited_p95_ms": limited["p95_ttft_ms"],
            "ours_p95_ms": row["p95_ttft_ms"],
            "gap_vs_hot_ms": row["p95_ttft_ms"] - hot["p95_ttft_ms"],
            "gap_vs_limited_ms": (
                row["p95_ttft_ms"] - limited["p95_ttft_ms"]
            ),
            "ratio_vs_hot": row["p95_ttft_ms"] / hot["p95_ttft_ms"],
            "p99_gap_vs_limited_ms": (
                row["p99_ttft_ms"] - limited["p99_ttft_ms"]
            ),
            "p95_tpot_ms": row["p95_tpot_ms"],
            "throughput_req_s": row["throughput_req_s"],
            "cloud_memory_saved_gib": (
                limited["estimated_cloud_total_memory_gib"]
                - row["estimated_cloud_total_memory_gib"]
            ),
            "adapter_load_events": row.get("edge_adapter_load_events", 0),
            "p95_load_path_ms": row["p95_adapter_load_path_ms"],
            "privacy_exposure": row["privacy_exposure"],
        })
    return {
        "workload": data["workload"],
        "cloud_hot": hot,
        "cloud_limited": limited,
        "rows": rows,
        "boundary": data["boundary"],
    }


def min_overlap(rows: list[dict[str, Any]], key: str,
                target: int) -> float | None:
    for row in rows:
        if int(row[key]) >= target:
            return float(row["overlap_fraction"])
    return None


def main() -> None:
    zipf_cases = [
        summarize_zipf(
            ZIPF_MEAN_100, "provider_gap_mean_cloudload100", "100 ms"),
        summarize_zipf(
            ZIPF_MEAN_500, "provider_gap_mean_cloudload500", "500 ms"),
        summarize_zipf(
            ZIPF_P95_100, "provider_gap_p95_cloudload100", "100 ms"),
        summarize_zipf(
            ZIPF_P95_500, "provider_gap_p95_cloudload500", "500 ms"),
    ]
    overlap = load(OVERLAP)
    overlap_cases = {case["label"]: case for case in overlap["cases"]}
    approach_rows = (
        overlap_approach_rows(
            ZIPF_MEAN_500,
            overlap_cases["provider_gap_mean_cloudload500"],
            "provider_gap_mean_cloudload500",
        )
        + overlap_approach_rows(
            ZIPF_P95_500,
            overlap_cases["provider_gap_p95_cloudload500"],
            "provider_gap_p95_cloudload500",
        )
    )
    hotcold = summarize_hotcold()

    result = {
        "date": "2026-06-29",
        "experiment": "approach_or_exceed_all_cloud_proof",
        "goal": (
            "Prove that edge-owned adapter serving with partial/mixed/cache/"
            "batch scheduling approaches all-cloud hot-cache performance and "
            "exceeds cache-limited all-cloud in cloud-weakness scenarios."
        ),
        "coverage": {
            "adapter_counts": [10, 50, 100],
            "request_distributions": ["Zipf alpha=1.2", "hot/cold switching"],
            "request_rate_sweep": [2.0, 4.0, 8.0, 16.0],
            "cloud_cache_limit": "cloud cache slots=8 in the main weak-scenario suites",
            "edge_cache_prefetch": (
                "Zipf uses edge cache slots up to resident adapter count; "
                "hot/cold includes prefetch-all and edge-limited rows"
            ),
            "metrics": [
                "TTFT",
                "TPOT",
                "throughput",
                "SLO attainment",
                "p95/p99 latency",
                "cloud GPU memory",
                "adapter load/transfer cost",
                "privacy boundary",
            ],
        },
        "exceed_cache_limited_zipf": zipf_cases,
        "approach_hot_cache_overlap": approach_rows,
        "overlap_thresholds": {
            label: {
                "p95_wins_12_of_12": min_overlap(
                    case["rows"], "p95_wins_vs_cache_limited", 12),
                "slo_wins_12_of_12": min_overlap(
                    case["rows"], "slo_wins_vs_cache_limited", 12),
                "closest_hot_gap_at_90pct_overlap_ms": next(
                    row["mean_gap_vs_hot_ms"]
                    for row in approach_rows
                    if row["anchor"] == label
                    and abs(row["overlap_fraction"] - 0.9) < 1e-9
                ),
            }
            for label, case in overlap_cases.items()
        },
        "hotcold_cross_check": hotcold,
        "claim_status": {
            "exceed_cache_limited_all_cloud": (
                "Supported for cloud miss=500 ms Zipf provider-gap rows "
                "and the A100 hot/cold provider-gap projection."
            ),
            "approach_hot_cache_all_cloud": (
                "Supported as a target bound: 90% overlap leaves 21-35 ms "
                "mean p95 gap to hot-cache cloud in Zipf provider-gap rows; "
                "this is sensitivity/projection, not measured production."
            ),
            "production_real_residual_request_rate": "not complete",
        },
        "boundary": (
            "Zipf rows are trace-level provider-gap projections anchored to "
            "real edge request-rate provider measurements. Hot/cold rows are "
            "measured-cost projections over existing serving artifacts. This "
            "artifact proves the current evidence for approach/exceed claims, "
            "but does not close the production real-residual request-rate gap."
        ),
        "sources": {
            "zipf_mean_100": str(ZIPF_MEAN_100.relative_to(ROOT)),
            "zipf_mean_500": str(ZIPF_MEAN_500.relative_to(ROOT)),
            "zipf_p95_100": str(ZIPF_P95_100.relative_to(ROOT)),
            "zipf_p95_500": str(ZIPF_P95_500.relative_to(ROOT)),
            "overlap": str(OVERLAP.relative_to(ROOT)),
            "hotcold": str(HOTCOLD.relative_to(ROOT)),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Approach/Exceed All-Cloud Proof",
        "",
        "## 目标",
        "",
        (
            "这份文档只回答一个问题：our 是否已经在 all-cloud 弱点"
            "场景中接近或超过 all-cloud。这里把目标拆成两层："
        ),
        "",
        (
            "- `exceed cache-limited cloud`：多 adapter、cloud cache 受限、"
            "adapter miss tail 明显时，our 的 p95/p99/SLO/memory/privacy "
            "是否优于 cache-limited cloud。"
        ),
        (
            "- `approach hot-cache cloud`：相对 all-cloud hot-cache 这个"
            "理想上界，our 还差多少 ms，需要多少 serving-level overlap "
            "才能把 gap 压到可接受范围。"
        ),
        "",
        "## 覆盖面",
        "",
        "| requirement | current coverage |",
        "|---|---|",
        "| adapter 数量 | 10/50/100 adapters |",
        "| 请求分布 | Zipf alpha=1.2；A100 hot/cold switching |",
        "| request-rate sweep | 2/4/8/16 req/s，每个 Zipf scenario 5000 requests |",
        "| cloud cache limit | cloud cache slots=8 |",
        (
            "| our edge cache/prefetch | Zipf edge cache 常驻目标 adapter；"
            "hot/cold 有 prefetch-all 和 edge-limited 两类 |"
        ),
        (
            "| 指标 | TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、"
            "load cost、privacy |"
        ),
        "",
        "## 结论一：超过 cache-limited cloud 的证据",
        "",
        (
            "| case | cloud load | p95 wins | SLO wins | p95 delta vs limited | "
            "p99 delta vs limited | p95 delta vs hot | ours p95 TPOT | "
            "throughput | cloud memory saved | cloud load events -> ours | "
            "privacy delta |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in zipf_cases:
        lines.append(
            f"| {row['label']} | {row['cloud_load_label']} | "
            f"{row['p95_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{row['slo_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{f2(row['mean_p95_delta_vs_limited_ms'])} ms | "
            f"{f2(row['mean_p99_delta_vs_limited_ms'])} ms | "
            f"{f2(row['mean_p95_delta_vs_hot_ms'])} ms | "
            f"{f2(row['mean_ours_p95_tpot_ms'])} ms | "
            f"{f2(row['mean_ours_throughput_req_s'])} req/s | "
            f"{f2(row['cloud_memory_saved_gib'])} GiB | "
            f"{row['cloud_adapter_load_events']} -> {row['our_adapter_load_events']} | "
            f"{row['privacy_delta']:.1f} |"
        )
    lines.extend([
        "",
        (
            "读法：cloud miss=100 ms 时，保守 provider-gap target "
            "还不能赢；"
            "cloud miss=500 ms 时，mean/p95 两档 provider-gap target 都取得 "
            "12/12 p95 wins，并且 cloud-side adapter exposure 从 1.0 降到 "
            "0.0。这说明当前最稳的 claim 是：当 cloud adapter load tail "
            "足够明显时，our 可以超过 cache-limited cloud。"
        ),
        "",
        "## 结论二：接近 hot-cache cloud 需要的 overlap",
        "",
        (
            "| anchor | overlap | visible remote | ours p95 | hot p95 | "
            "gap vs hot | ratio vs hot | gap vs limited | SLO wins limited |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in approach_rows:
        if row["overlap_fraction"] not in {0.0, 0.5, 0.75, 0.9}:
            continue
        lines.append(
            f"| {row['anchor']} | {row['overlap_fraction']:.0%} | "
            f"{row['visible_remote_fraction']:.0%} | "
            f"{f2(row['mean_effective_ours_p95_ms'])} ms | "
            f"{f2(row['mean_hot_p95_ms'])} ms | "
            f"{f2(row['mean_gap_vs_hot_ms'])} ms | "
            f"{row['mean_ratio_vs_hot']:.2f}x | "
            f"{f2(row['mean_gap_vs_limited_ms'])} ms | "
            f"{row['slo_wins_vs_limited']}/{row['scenarios']} |"
        )
    lines.extend([
        "",
        (
            "读法：0% overlap 时已经能超过 cache-limited cloud，但离 "
            "hot-cache cloud 还有 214-348 ms。50%-75% overlap 后 SLO "
            "才能赢；90% overlap 时，mean/p95 两档分别只剩约 21 ms 和 "
            "35 ms 的 p95 gap，平均 ratio 约 1.29x-1.47x，才可以说"
            "“正在接近 hot-cache cloud”。"
        ),
        "",
        "## Hot/Cold 交叉验证",
        "",
        (
            "| case | residual | ours p95 | cloud limited p95 | gap vs limited | "
            "cloud hot p95 | gap vs hot | ratio vs hot | p99 gap vs limited | "
            "p95 TPOT | throughput | load events | privacy |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in hotcold["rows"]:
        lines.append(
            f"| {row['case']} | {f2(row['residual_anchor_ms'])} ms | "
            f"{f2(row['ours_p95_ms'])} ms | "
            f"{f2(row['cloud_limited_p95_ms'])} ms | "
            f"{f2(row['gap_vs_limited_ms'])} ms | "
            f"{f2(row['cloud_hot_p95_ms'])} ms | "
            f"{f2(row['gap_vs_hot_ms'])} ms | "
            f"{row['ratio_vs_hot']:.2f}x | "
            f"{f2(row['p99_gap_vs_limited_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} | "
            f"{row['adapter_load_events']} | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        (
            "读法：A100 hot/cold 真实 serving artifact 上，provider-gap "
            "residual 接入后四个 ours rows 仍比 cache-limited cloud 快 "
            "61-220 ms，并且 privacy exposure=0.0。这补充证明了 "
            "hot/cold switching 这个 all-cloud 弱点场景。"
        ),
        "",
        "## 当前可以和不能 claim",
        "",
        (
            "- 可以 claim：在 cloud cache-limited、large-catalog、hot/cold "
            "switching 且 cloud adapter miss tail 明显的场景中，edge-owned "
            "adapter + partial/mixed/cache/batch scheduler 可以在 p95/p99 "
            "和 privacy 上超过 cache-limited all-cloud。"
        ),
        (
            "- 可以 claim：若 serving-level scheduler 能隐藏 50%-75% remote "
            "provider latency，则 SLO 也能从 0/12 推进到 12/12；若隐藏到 "
            "90%，与 hot-cache cloud 的平均 p95 gap 缩小到 21-35 ms。"
        ),
        (
            "- 不能 claim：production real-residual request-rate serving "
            "已完成，"
            "或在 cloud miss 只有 100 ms 时也稳定超过 all-cloud。"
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
        "zipf_cases": len(zipf_cases),
        "approach_rows": len(approach_rows),
        "hotcold_rows": len(hotcold["rows"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
