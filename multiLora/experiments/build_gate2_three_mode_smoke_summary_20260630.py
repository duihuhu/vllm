#!/usr/bin/env python3
"""Summarize the measured Gate 2 three-mode smoke comparison."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

INPUT = EXP / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke.json"
VALIDATION = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke_validation.json"
)
OUT_JSON = EXP / "gate2_overlap_8016_three_mode_smoke_summary_20260630.json"
OUT_MD = EXP / "gate2_overlap_8016_three_mode_smoke_summary_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def row_by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode"]): row for row in rows}


def main() -> None:
    data = load(INPUT)
    validation = load(VALIDATION)
    rows = data["rows"]
    by_mode = row_by_mode(rows)
    ours = by_mode["ours_edge_owned"]
    hot = by_mode["all_cloud_hot"]
    limited = by_mode["all_cloud_cache_limited"]
    comparison = data["comparisons"][0]

    result = {
        "date": "2026-06-30",
        "experiment": "gate2_overlap_8016_three_mode_smoke_summary",
        "source": rel(INPUT),
        "validation": validation,
        "scenario": data["matrix"],
        "comparison": comparison,
        "mode_metrics": {
            mode: {
                key: row[key]
                for key in [
                    "p95_ttft_ms",
                    "p95_tpot_ms",
                    "p95_e2e_ms",
                    "throughput_req_s",
                    "slo_attainment",
                    "estimated_cloud_total_memory_gib",
                    "estimated_edge_adapter_memory_gib",
                    "privacy_exposure",
                ]
            }
            for mode, row in by_mode.items()
        },
        "overlap_metrics": {
            "p95_raw_edge_residual_ttft_ms": ours[
                "p95_raw_edge_residual_ttft_ms"
            ],
            "p95_edge_overlap_ttft_hidden_ms": ours[
                "p95_edge_overlap_ttft_hidden_ms"
            ],
            "p95_edge_residual_ttft_ms": ours[
                "p95_edge_residual_ttft_ms"
            ],
        },
        "interpretation": [
            (
                "This is a measured three-mode serving comparison, so it proves "
                "the comparison pipeline, dynamic LoRA baseline, edge-owned mode, "
                "and overlap metrics can all be collected in one suite."
            ),
            (
                "It is intentionally small: 8 adapters, Zipf, 2 req/s, 4 requests. "
                "Because this is not an all-cloud weak scenario, it must not be "
                "used as the final performance-win claim."
            ),
            (
                "In this light-load smoke, ours beats all-cloud hot-cache on "
                "p95 TTFT but loses to cache-limited cloud by 11.52 ms; memory "
                "and privacy benefits already appear."
            ),
        ],
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Gate 2 Three-Mode Smoke Summary（2026-06-30）",
        "",
        "## Scope",
        "",
        (
            "这是一个 measured serving 三模式 smoke：`all_cloud_hot`、"
            "`all_cloud_cache_limited`、`ours_edge_owned` 在同一场景下运行。"
            "它验证三模式比较链路，不作为最终 all-cloud weak-scenario win。"
        ),
        "",
        "## Scenario",
        "",
        "| item | value |",
        "|---|---:|",
        f"| adapter count | {data['matrix']['adapter_counts'][0]} |",
        f"| workload | {data['matrix']['workloads'][0]} |",
        f"| request rate | {data['matrix']['request_rates'][0]} req/s |",
        f"| requests per mode | {rows[0]['completed']} |",
        f"| cloud cache slots | {data['matrix']['cloud_cache_slots'][0]} |",
        f"| edge cache slots | {data['matrix']['edge_cache_slots'][0]} |",
        f"| validation | {validation['valid']} |",
        "",
        "## Metrics",
        "",
        "| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ["all_cloud_hot", "all_cloud_cache_limited", "ours_edge_owned"]:
        row = by_mode[mode]
        lines.append(
            f"| {mode} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | {f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{f2(row['privacy_exposure'])} |"
        )
    lines.extend([
        "",
        "## Comparison",
        "",
        "| comparison | delta |",
        "|---|---:|",
        (
            "| ours p95 TTFT vs hot-cache | "
            f"{f2(comparison['ours_p95_delta_vs_hot_cloud_ms'])} ms |"
        ),
        (
            "| ours p95 TTFT vs cache-limited | "
            f"{f2(comparison['ours_p95_delta_vs_cache_limited_cloud_ms'])} ms |"
        ),
        (
            "| cloud memory saved vs cache-limited | "
            f"{f2(comparison['cloud_memory_saved_vs_cache_limited_gib'])} GiB |"
        ),
        (
            "| privacy exposure delta | "
            f"{f2(comparison['privacy_exposure_delta'])} |"
        ),
        "",
        "## Overlap Check",
        "",
        (
            f"ours raw p95 residual {f2(ours['p95_raw_edge_residual_ttft_ms'])} ms，"
            f"hidden {f2(ours['p95_edge_overlap_ttft_hidden_ms'])} ms，"
            f"visible {f2(ours['p95_edge_residual_ttft_ms'])} ms。"
        ),
        "",
        "## Reading",
        "",
        (
            "- 这个 smoke 证明三模式 measured comparison 已经打通：runtime LoRA "
            "baseline、edge-owned ours、overlap 指标和 validator 都能一起工作。"
        ),
        (
            "- 轻载 8-adapter 场景不是 cloud weak scenario：ours 比 hot-cache 快 "
            "28.17 ms，但比 cache-limited 慢 11.52 ms。"
        ),
        "- 下一步应把场景推到 10/50/100 adapters、hot-cold/Zipf、request-rate sweep。",
        "",
        "## Sources",
        "",
        f"- `{rel(INPUT)}`",
        f"- `{rel(VALIDATION)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "validation": validation["valid"],
        "delta_vs_cache_limited_ms": comparison[
            "ours_p95_delta_vs_cache_limited_cloud_ms"
        ],
        "delta_vs_hot_ms": comparison["ours_p95_delta_vs_hot_cloud_ms"],
        "mean_p95_ttft_ms": mean(row["p95_ttft_ms"] for row in rows),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
