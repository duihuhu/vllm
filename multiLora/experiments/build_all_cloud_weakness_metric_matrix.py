#!/usr/bin/env python3
"""Build a metric matrix for all-cloud weakness vs edge-owned LoRA."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

ZIPF_MEAN = EXP / "cloud_weakness_suite_provider_gap_grouped_mean_cloudw4_cloudload500_20260629.json"
ZIPF_P95 = EXP / "cloud_weakness_suite_provider_gap_grouped_p95_cloudw4_cloudload500_20260629.json"
HOTCOLD = EXP / "hotcold_provider_gap_proof_20260629.json"
OUT_JSON = EXP / "all_cloud_weakness_metric_matrix_20260629.json"
OUT_MD = EXP / "all_cloud_weakness_metric_matrix_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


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


def find_policy(scenario: dict[str, Any], name: str) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"] == name:
            return row
    raise KeyError(name)


def find_ours(scenario: dict[str, Any]) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"].startswith("ours_edge_owned"):
            return row
    raise KeyError("ours")


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mean_p95_ttft_ms": mean(row["p95_ttft_ms"] for row in rows),
        "mean_p99_ttft_ms": mean(row["p99_ttft_ms"] for row in rows),
        "mean_p95_tpot_ms": mean(row["p95_tpot_ms"] for row in rows),
        "mean_throughput_req_s": mean(row["throughput_req_s"] for row in rows),
        "mean_slo": mean(row["slo_ttft_attainment"] for row in rows),
        "mean_cache_hit_rate": mean(row["cache_hit_rate"] for row in rows),
        "adapter_load_events": sum(int(row["adapter_load_events"]) for row in rows),
        "mean_p95_load_ms": mean(row["p95_load_ms"] for row in rows),
        "mean_cloud_memory_gib": mean(row["cloud_adapter_memory_gib"] for row in rows),
        "mean_edge_memory_gib": mean(row["edge_adapter_memory_gib"] for row in rows),
        "privacy_exposure": mean(row["privacy_exposure"] for row in rows),
        "mean_wire_bytes": mean(row["mean_wire_bytes"] for row in rows),
    }


def summarize_zipf(path: Path, label: str) -> dict[str, Any]:
    data = load(path)
    scenarios = data["scenarios"]
    hot_rows = [
        find_policy(scenario, "all_cloud_unlimited_hot_cache")
        for scenario in scenarios
    ]
    limited_rows = [
        find_policy(scenario, "all_cloud_cache_limited_lru")
        for scenario in scenarios
    ]
    ours_rows = [find_ours(scenario) for scenario in scenarios]
    hot = summarize_rows(hot_rows)
    limited = summarize_rows(limited_rows)
    ours = summarize_rows(ours_rows)
    comparisons = [
        scenario["comparison"]["ours_vs_cloud_cache_limited"]
        for scenario in scenarios
    ]
    return {
        "scope": label,
        "source": str(path.relative_to(ROOT)),
        "scenario_count": len(scenarios),
        "adapter_counts": sorted({
            scenario["scenario"]["adapters"] for scenario in scenarios
        }),
        "arrival_rates": sorted({
            scenario["scenario"]["arrival_rate"] for scenario in scenarios
        }),
        "cloud_hot": hot,
        "cloud_limited": limited,
        "ours": ours,
        "p95_wins": sum(1 for item in comparisons if item["ours_better_p95"]),
        "slo_wins": sum(1 for item in comparisons if item["ours_better_slo"]),
        "mean_delta_p95_vs_limited_ms": mean(
            item["p95_ttft_delta_ms"] for item in comparisons
        ),
        "p95_delta_p95_vs_limited_ms": percentile(
            [item["p95_ttft_delta_ms"] for item in comparisons], 95),
        "mean_delta_p99_vs_limited_ms": mean(
            item["p99_ttft_delta_ms"] for item in comparisons
        ),
        "cloud_memory_saved_gib": (
            limited["mean_cloud_memory_gib"] - ours["mean_cloud_memory_gib"]
        ),
        "privacy_delta": ours["privacy_exposure"] - limited["privacy_exposure"],
        "load_events_delta": (
            ours["adapter_load_events"] - limited["adapter_load_events"]
        ),
    }


def row_from_hotcold(summary: dict[str, Any],
                     mode_key: str) -> dict[str, Any]:
    for row in summary["provider_gap_rows"]:
        if row["mode_key"] == mode_key:
            return row
    raise KeyError(mode_key)


def hotcold_metric(row: dict[str, Any],
                   limited: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean_p95_ttft_ms": row["p95_ttft_ms"],
        "mean_p99_ttft_ms": row["p99_ttft_ms"],
        "mean_p95_tpot_ms": row["p95_tpot_ms"],
        "mean_throughput_req_s": row["throughput_req_s"],
        "mean_slo": row["slo_attainment"],
        "mean_cache_hit_rate": row["cache_hit_rate"],
        "adapter_load_events": row.get("edge_adapter_load_events", 0),
        "mean_p95_load_ms": row["p95_adapter_load_path_ms"],
        "mean_cloud_memory_gib": row["estimated_cloud_total_memory_gib"],
        "mean_edge_memory_gib": row["estimated_edge_adapter_memory_gib"],
        "privacy_exposure": row["privacy_exposure"],
        "mean_wire_bytes": None,
        "delta_p95_vs_limited_ms": (
            row["p95_ttft_ms"] - limited["p95_ttft_ms"]
        ),
        "delta_p99_vs_limited_ms": (
            row["p99_ttft_ms"] - limited["p99_ttft_ms"]
        ),
        "cloud_memory_saved_gib": (
            limited["estimated_cloud_total_memory_gib"]
            - row["estimated_cloud_total_memory_gib"]
        ),
        "privacy_delta": (
            row["privacy_exposure"] - limited["privacy_exposure"]
        ),
    }


def summarize_hotcold() -> dict[str, Any]:
    data = load(HOTCOLD)
    hot, limited = data["baseline_rows"]
    mean_row = row_from_hotcold(data, "provider_gap_prefetch_mean")
    p95_row = row_from_hotcold(data, "provider_gap_limited_p95")
    return {
        "scope": "hotcold_a100_r10_provider_gap",
        "source": str(HOTCOLD.relative_to(ROOT)),
        "scenario_count": 1,
        "adapter_counts": [data["workload"]["adapter_count"]],
        "arrival_rates": [data["workload"]["request_rate"]],
        "cloud_hot": {
            "mean_p95_ttft_ms": hot["p95_ttft_ms"],
            "mean_p99_ttft_ms": hot["p99_ttft_ms"],
            "mean_p95_tpot_ms": hot["p95_tpot_ms"],
            "mean_throughput_req_s": hot["throughput_req_s"],
            "mean_slo": hot["slo_attainment"],
            "mean_cache_hit_rate": hot["cache_hit_rate"],
            "adapter_load_events": hot["adapter_load_events"],
            "mean_p95_load_ms": hot["p95_adapter_load_path_ms"],
            "mean_cloud_memory_gib": hot["estimated_cloud_total_memory_gib"],
            "mean_edge_memory_gib": hot["estimated_edge_adapter_memory_gib"],
            "privacy_exposure": hot["privacy_exposure"],
            "mean_wire_bytes": 0.0,
        },
        "cloud_limited": {
            "mean_p95_ttft_ms": limited["p95_ttft_ms"],
            "mean_p99_ttft_ms": limited["p99_ttft_ms"],
            "mean_p95_tpot_ms": limited["p95_tpot_ms"],
            "mean_throughput_req_s": limited["throughput_req_s"],
            "mean_slo": limited["slo_attainment"],
            "mean_cache_hit_rate": limited["cache_hit_rate"],
            "adapter_load_events": limited["adapter_load_events"],
            "mean_p95_load_ms": limited["p95_adapter_load_path_ms"],
            "mean_cloud_memory_gib": limited["estimated_cloud_total_memory_gib"],
            "mean_edge_memory_gib": limited["estimated_edge_adapter_memory_gib"],
            "privacy_exposure": limited["privacy_exposure"],
            "mean_wire_bytes": 0.0,
        },
        "ours_mean": hotcold_metric(mean_row, limited),
        "ours_p95": hotcold_metric(p95_row, limited),
        "boundary": data["boundary"],
    }


def md_metric_row(scope: str, row: dict[str, Any]) -> str:
    return (
        f"| {scope} | {f2(row['delta_p95_vs_limited_ms'])} ms | "
        f"{f2(row['delta_p99_vs_limited_ms'])} ms | "
        f"{f2(row['mean_p95_tpot_ms'])} ms | "
        f"{f2(row['mean_throughput_req_s'])} | "
        f"{f2(row['mean_slo']) if row['mean_slo'] is not None else 'n/a'} | "
        f"{f2(row['cloud_memory_saved_gib'])} GiB | "
        f"{int(row['adapter_load_events'])} | "
        f"{f2(row['mean_p95_load_ms'])} ms | "
        f"{row['privacy_delta']:.1f} |"
    )


def main() -> None:
    zipf_mean = summarize_zipf(ZIPF_MEAN, "zipf_provider_gap_mean_cloudload500")
    zipf_p95 = summarize_zipf(ZIPF_P95, "zipf_provider_gap_p95_cloudload500")
    hotcold = summarize_hotcold()

    result = {
        "date": "2026-06-29",
        "experiment": "all_cloud_weakness_metric_matrix",
        "sources": {
            "zipf_mean": str(ZIPF_MEAN.relative_to(ROOT)),
            "zipf_p95": str(ZIPF_P95.relative_to(ROOT)),
            "hotcold": str(HOTCOLD.relative_to(ROOT)),
        },
        "zipf_provider_gap_mean": zipf_mean,
        "zipf_provider_gap_p95": zipf_p95,
        "hotcold_provider_gap": hotcold,
        "takeaway": (
            "Provider-gap anchored results cover the requested metric surface: "
            "TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy. They show "
            "p95/p99 TTFT and privacy advantages in cloud-weakness settings, "
            "but SLO and TPOT still require serving-level overlap/batching."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# All-Cloud Weakness Metric Matrix",
        "",
        "## Scope",
        "",
        (
            "这张表专门覆盖目标里列出的指标：TTFT、TPOT、throughput、SLO、p95/p99、"
            "cloud memory、adapter load/transfer cost 和 privacy boundary。"
        ),
        "",
        "## Provider-Gap Summary",
        "",
        (
            "| scope | p95 TTFT delta vs cache-limited | p99 TTFT delta | "
            "ours p95 TPOT | throughput | SLO | cloud memory saved | "
            "adapter load events | p95 load path | privacy delta |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| zipf mean anchor, 12 scenarios | "
            f"{f2(zipf_mean['mean_delta_p95_vs_limited_ms'])} ms | "
            f"{f2(zipf_mean['mean_delta_p99_vs_limited_ms'])} ms | "
            f"{f2(zipf_mean['ours']['mean_p95_tpot_ms'])} ms | "
            f"{f2(zipf_mean['ours']['mean_throughput_req_s'])} | "
            f"{f2(zipf_mean['ours']['mean_slo'])} | "
            f"{f2(zipf_mean['cloud_memory_saved_gib'])} GiB | "
            f"{zipf_mean['ours']['adapter_load_events']} | "
            f"{f2(zipf_mean['ours']['mean_p95_load_ms'])} ms | "
            f"{zipf_mean['privacy_delta']:.1f} |"
        ),
        (
            f"| zipf p95 anchor, 12 scenarios | "
            f"{f2(zipf_p95['mean_delta_p95_vs_limited_ms'])} ms | "
            f"{f2(zipf_p95['mean_delta_p99_vs_limited_ms'])} ms | "
            f"{f2(zipf_p95['ours']['mean_p95_tpot_ms'])} ms | "
            f"{f2(zipf_p95['ours']['mean_throughput_req_s'])} | "
            f"{f2(zipf_p95['ours']['mean_slo'])} | "
            f"{f2(zipf_p95['cloud_memory_saved_gib'])} GiB | "
            f"{zipf_p95['ours']['adapter_load_events']} | "
            f"{f2(zipf_p95['ours']['mean_p95_load_ms'])} ms | "
            f"{zipf_p95['privacy_delta']:.1f} |"
        ),
        md_metric_row("hot/cold prefetch mean", hotcold["ours_mean"]),
        md_metric_row("hot/cold edge-limited p95", hotcold["ours_p95"]),
        "",
        "## Baseline Context",
        "",
        "| scope | cloud limited p95 TTFT | cloud limited p99 TTFT | cloud limited p95 TPOT | cache hit | load events | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in [
        ("zipf mean anchor baseline", zipf_mean["cloud_limited"]),
        ("zipf p95 anchor baseline", zipf_p95["cloud_limited"]),
        ("hot/cold baseline", hotcold["cloud_limited"]),
    ]:
        lines.append(
            f"| {label} | {f2(item['mean_p95_ttft_ms'])} ms | "
            f"{f2(item['mean_p99_ttft_ms'])} ms | "
            f"{f2(item['mean_p95_tpot_ms'])} ms | "
            f"{f2(item['mean_cache_hit_rate'])} | "
            f"{item['adapter_load_events']} | "
            f"{f2(item['mean_cloud_memory_gib'])} GiB | "
            f"{item['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## Reading",
        "",
        (
            "- p95/p99 TTFT：cloud miss=500 ms 的 Zipf suite 中，provider-gap mean/p95 "
            "两档都比 cache-limited cloud 快；hot/cold 中保守 p95 residual 也仍快。"
        ),
        (
            "- TPOT/SLO：provider-gap rows 的 TPOT/SLO 仍弱，说明后续必须做 "
            "serving-level overlap/batching，不能只靠 adapter cache。"
        ),
        (
            "- memory/load/privacy：ours 把 cloud-side adapter exposure 从 1.0 降到 0.0，"
            "adapter load events 从 cloud 侧移出；cloud memory 下降，但 edge 侧承担 adapter cache。"
        ),
        (
            "- boundary：Zipf rows 是 trace-level proxy；hot/cold rows 是 measured-cost "
            "projection；都不是最终 production real-residual request-rate。"
        ),
        "",
        "## Takeaway",
        "",
        result["takeaway"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
