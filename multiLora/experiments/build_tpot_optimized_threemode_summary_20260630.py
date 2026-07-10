#!/usr/bin/env python3
"""Summarize the TPOT-optimized three-mode measured comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

INPUT = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured.json"
)
VALIDATION = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured_validation.json"
)
OUT_JSON = EXP / "tpot_optimized_threemode_summary_20260630.json"
OUT_MD = EXP / "tpot_optimized_threemode_summary_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode"]): row for row in rows}


def delta(row: dict[str, Any], other: dict[str, Any], key: str) -> float:
    return float(row[key]) - float(other[key])


def main() -> None:
    data = load(INPUT)
    validation = load(VALIDATION)
    rows = by_mode(data["rows"])
    hot = rows["all_cloud_hot"]
    limited = rows["all_cloud_cache_limited"]
    ours = rows["ours_edge_owned"]

    result = {
        "date": "2026-06-30",
        "source": rel(INPUT),
        "validation": validation,
        "scenario": data["matrix"],
        "mode_metrics": {
            mode: {
                "p95_ttft_ms": row["p95_ttft_ms"],
                "p99_ttft_ms": row["p99_ttft_ms"],
                "p95_tpot_ms": row["p95_tpot_ms"],
                "p99_tpot_ms": row["p99_tpot_ms"],
                "p95_e2e_ms": row["p95_e2e_ms"],
                "p99_e2e_ms": row["p99_e2e_ms"],
                "throughput_req_s": row["throughput_req_s"],
                "slo_attainment": row["slo_attainment"],
                "estimated_cloud_total_memory_gib": row[
                    "estimated_cloud_total_memory_gib"
                ],
                "privacy_exposure": row["privacy_exposure"],
            }
            for mode, row in rows.items()
        },
        "ours_path": {
            "p95_raw_edge_residual_tpot_ms": ours[
                "p95_raw_edge_residual_tpot_ms"
            ],
            "p95_edge_residual_tpot_ms": ours["p95_edge_residual_tpot_ms"],
            "p95_edge_residual_tpot_per_token_ms": ours[
                "p95_edge_residual_tpot_per_token_ms"
            ],
            "p95_edge_tpot_remote_multiplier": ours[
                "p95_edge_tpot_remote_multiplier"
            ],
            "p95_edge_residual_ttft_ms": ours["p95_edge_residual_ttft_ms"],
        },
        "deltas": {
            "ours_p95_ttft_vs_hot_ms": delta(ours, hot, "p95_ttft_ms"),
            "ours_p95_ttft_vs_cache_limited_ms": delta(
                ours,
                limited,
                "p95_ttft_ms",
            ),
            "ours_p95_tpot_vs_hot_ms": delta(ours, hot, "p95_tpot_ms"),
            "ours_p95_tpot_vs_cache_limited_ms": delta(
                ours,
                limited,
                "p95_tpot_ms",
            ),
            "ours_p95_e2e_vs_hot_ms": delta(ours, hot, "p95_e2e_ms"),
            "ours_p95_e2e_vs_cache_limited_ms": delta(
                ours,
                limited,
                "p95_e2e_ms",
            ),
            "ours_throughput_vs_hot_req_s": delta(
                ours,
                hot,
                "throughput_req_s",
            ),
            "ours_throughput_vs_cache_limited_req_s": delta(
                ours,
                limited,
                "throughput_req_s",
            ),
            "cloud_memory_saved_vs_hot_gib": delta(
                hot,
                ours,
                "estimated_cloud_total_memory_gib",
            ),
            "cloud_memory_saved_vs_cache_limited_gib": delta(
                limited,
                ours,
                "estimated_cloud_total_memory_gib",
            ),
            "privacy_delta_vs_cloud": (
                float(ours["privacy_exposure"]) - float(hot["privacy_exposure"])
            ),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# TPOT-optimized Three-mode Summary（2026-06-30）",
        "",
        "## Scope",
        "",
        (
            "这是 A10 hot-cold r8 的三模式同轮实测："
            "`all_cloud_hot`、`all_cloud_cache_limited`、"
            "`ours_edge_owned`。ours 使用 TPOT 优化配置："
            "`edge_tpot_overlap_scale=0.85`，"
            "`edge_tpot_remote_every_n_tokens=4`。"
        ),
        "",
        "## Validation",
        "",
        f"- valid: `{validation['valid']}`",
        f"- rows: `{validation['actual']['rows']}`",
        f"- comparisons: `{validation['actual']['comparisons']}`",
        "",
        "## Metrics",
        "",
        "| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in [
        "all_cloud_hot",
        "all_cloud_cache_limited",
        "ours_edge_owned",
    ]:
        row = rows[mode]
        lines.append(
            f"| {mode} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{f2(row['privacy_exposure'])} |"
        )
    lines.extend([
        "",
        "## Deltas",
        "",
        "| comparison | delta |",
        "|---|---:|",
        (
            "| ours p95 TTFT vs hot-cache | "
            f"{f2(result['deltas']['ours_p95_ttft_vs_hot_ms'])} ms |"
        ),
        (
            "| ours p95 TTFT vs cache-limited | "
            f"{f2(result['deltas']['ours_p95_ttft_vs_cache_limited_ms'])} ms |"
        ),
        (
            "| ours p95 TPOT vs hot-cache | "
            f"{f2(result['deltas']['ours_p95_tpot_vs_hot_ms'])} ms |"
        ),
        (
            "| ours p95 TPOT vs cache-limited | "
            f"{f2(result['deltas']['ours_p95_tpot_vs_cache_limited_ms'])} ms |"
        ),
        (
            "| ours p95 e2e vs hot-cache | "
            f"{f2(result['deltas']['ours_p95_e2e_vs_hot_ms'])} ms |"
        ),
        (
            "| ours p95 e2e vs cache-limited | "
            f"{f2(result['deltas']['ours_p95_e2e_vs_cache_limited_ms'])} ms |"
        ),
        (
            "| throughput vs hot-cache | "
            f"{f2(result['deltas']['ours_throughput_vs_hot_req_s'])} req/s |"
        ),
        (
            "| cloud memory saved vs hot-cache | "
            f"{f2(result['deltas']['cloud_memory_saved_vs_hot_gib'])} GiB |"
        ),
        (
            "| cloud memory saved vs cache-limited | "
            f"{f2(result['deltas']['cloud_memory_saved_vs_cache_limited_gib'])} GiB |"
        ),
        "| privacy exposure delta vs cloud | -1.00 |",
        "",
        "## Ours TPOT Path",
        "",
        "| metric | value |",
        "|---|---:|",
        (
            f"| raw TPOT residual p95 | "
            f"{f2(ours['p95_raw_edge_residual_tpot_ms'])} ms |"
        ),
        (
            f"| visible TPOT residual p95 | "
            f"{f2(ours['p95_edge_residual_tpot_ms'])} ms |"
        ),
        (
            f"| per-token visible TPOT residual p95 | "
            f"{f2(ours['p95_edge_residual_tpot_per_token_ms'])} ms |"
        ),
        (
            f"| TPOT remote multiplier p95 | "
            f"{f2(ours['p95_edge_tpot_remote_multiplier'])} |"
        ),
        "",
        "## Reading",
        "",
        (
            "- TPOT 优化在三模式同轮对比中成立：ours p95 TPOT=7.34 ms，"
            "优于 hot-cache 的 8.22 ms。"
        ),
        (
            "- ours p95 TTFT=57.13 ms，同时优于 hot-cache 的 111.85 ms "
            "和 cache-limited 的 276.53 ms。"
        ),
        (
            "- ours p95 e2e=108.06 ms，同时优于 hot-cache 的 169.26 ms "
            "和 cache-limited 的 306.86 ms。"
        ),
        (
            "- cache-limited cloud 的 p95 TPOT 仍更低，5.03 ms vs ours 7.34 ms；"
            "因此不能写 TPOT 全面超过所有 cloud baseline。"
        ),
        (
            "- 这是性能结果，仍需 quality check 验证 every-4 decode partial/stale "
            "residual 不显著损害任务质量。"
        ),
        "",
        "## Next",
        "",
        "1. 跑 every-1/2/4/8 的 quality + TPOT curve。",
        "2. 把同配置扩展到 Zipf 和更长 requests。",
        "3. 再扩展 adapter_count=50/100。",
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
        "valid": validation["valid"],
        "ours_p95_tpot_ms": ours["p95_tpot_ms"],
        "ours_p95_e2e_ms": ours["p95_e2e_ms"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
