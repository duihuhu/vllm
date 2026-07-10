#!/usr/bin/env python3
"""Summarize the measured TPOT optimization run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

BASELINE_SUITE = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json"
)
TPOT_SUITE = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured.json"
)
TPOT_VALIDATION = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured_validation.json"
)
PLAN = EXP / "tpot_optimization_plan_20260630.json"
OUT_JSON = EXP / "tpot_optimization_measured_summary_20260630.json"
OUT_MD = EXP / "tpot_optimization_measured_summary_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode"]): row for row in rows}


def main() -> None:
    baseline = load(BASELINE_SUITE)
    tpot = load(TPOT_SUITE)
    validation = load(TPOT_VALIDATION)
    plan = load(PLAN)

    baseline_rows = by_mode(baseline["rows"])
    hot = baseline_rows["all_cloud_hot"]
    limited = baseline_rows["all_cloud_cache_limited"]
    old_ours = baseline_rows["ours_edge_owned"]
    new_ours = tpot["rows"][0]
    projected = plan["recommended_next_run"]
    projected_tpot_ms = next(
        row["projected_tpot_ms"]
        for row in plan["candidate_projection"]
        if row["overlap_scale"] == projected["edge_tpot_overlap_scale"]
        and row["every_n"] == projected["edge_tpot_remote_every_n_tokens"]
    )

    result = {
        "date": "2026-06-30",
        "source": rel(TPOT_SUITE),
        "validation": validation,
        "old_ours": old_ours,
        "new_ours": new_ours,
        "hot_cache": hot,
        "cache_limited": limited,
        "projection": {
            "projected_p95_tpot_ms": projected_tpot_ms,
            "edge_tpot_overlap_scale": projected["edge_tpot_overlap_scale"],
            "edge_tpot_remote_every_n_tokens": projected[
                "edge_tpot_remote_every_n_tokens"
            ],
        },
        "deltas": {
            "p95_tpot_ms_old_to_new": (
                new_ours["p95_tpot_ms"] - old_ours["p95_tpot_ms"]
            ),
            "p95_tpot_ms_new_vs_hot": (
                new_ours["p95_tpot_ms"] - hot["p95_tpot_ms"]
            ),
            "p95_tpot_ms_new_vs_cache_limited": (
                new_ours["p95_tpot_ms"] - limited["p95_tpot_ms"]
            ),
            "p95_e2e_ms_old_to_new": (
                new_ours["p95_e2e_ms"] - old_ours["p95_e2e_ms"]
            ),
            "p95_e2e_ms_new_vs_hot": (
                new_ours["p95_e2e_ms"] - hot["p95_e2e_ms"]
            ),
            "p95_e2e_ms_new_vs_cache_limited": (
                new_ours["p95_e2e_ms"] - limited["p95_e2e_ms"]
            ),
            "p95_ttft_ms_old_to_new": (
                new_ours["p95_ttft_ms"] - old_ours["p95_ttft_ms"]
            ),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# TPOT Optimization Measured Summary（2026-06-30）",
        "",
        "## Scope",
        "",
        (
            "这是 A10 hot-cold r8 的 ours-only TPOT 优化实测。"
            "它验证 `edge_tpot_overlap_scale=0.85` 和 "
            "`edge_tpot_remote_every_n_tokens=4` 对 TPOT 的直接效果。"
        ),
        "",
        "## Validation",
        "",
        f"- valid: `{validation['valid']}`",
        f"- rows: `{validation['actual']['rows']}`",
        f"- errors: `{validation['errors']}`",
        "",
        "## TPOT Result",
        "",
        "| mode/run | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| old ours | {f2(old_ours['p95_ttft_ms'])} ms | "
            f"{f2(old_ours['p95_tpot_ms'])} ms | "
            f"{f2(old_ours['p95_e2e_ms'])} ms | "
            f"{f2(old_ours['throughput_req_s'])} req/s | "
            f"{f2(old_ours['slo_attainment'])} |"
        ),
        (
            f"| TPOT-optimized ours | {f2(new_ours['p95_ttft_ms'])} ms | "
            f"{f2(new_ours['p95_tpot_ms'])} ms | "
            f"{f2(new_ours['p95_e2e_ms'])} ms | "
            f"{f2(new_ours['throughput_req_s'])} req/s | "
            f"{f2(new_ours['slo_attainment'])} |"
        ),
        (
            f"| all-cloud hot-cache reference | {f2(hot['p95_ttft_ms'])} ms | "
            f"{f2(hot['p95_tpot_ms'])} ms | {f2(hot['p95_e2e_ms'])} ms | "
            f"{f2(hot['throughput_req_s'])} req/s | "
            f"{f2(hot['slo_attainment'])} |"
        ),
        (
            f"| all-cloud cache-limited reference | "
            f"{f2(limited['p95_ttft_ms'])} ms | "
            f"{f2(limited['p95_tpot_ms'])} ms | "
            f"{f2(limited['p95_e2e_ms'])} ms | "
            f"{f2(limited['throughput_req_s'])} req/s | "
            f"{f2(limited['slo_attainment'])} |"
        ),
        "",
        "## Deltas",
        "",
        "| comparison | delta |",
        "|---|---:|",
        (
            "| p95 TPOT old ours -> TPOT-optimized ours | "
            f"{f2(result['deltas']['p95_tpot_ms_old_to_new'])} ms |"
        ),
        (
            "| p95 TPOT new ours vs hot-cache | "
            f"{f2(result['deltas']['p95_tpot_ms_new_vs_hot'])} ms |"
        ),
        (
            "| p95 TPOT new ours vs cache-limited | "
            f"{f2(result['deltas']['p95_tpot_ms_new_vs_cache_limited'])} ms |"
        ),
        (
            "| p95 e2e old ours -> TPOT-optimized ours | "
            f"{f2(result['deltas']['p95_e2e_ms_old_to_new'])} ms |"
        ),
        (
            "| p95 e2e new ours vs hot-cache | "
            f"{f2(result['deltas']['p95_e2e_ms_new_vs_hot'])} ms |"
        ),
        (
            "| p95 e2e new ours vs cache-limited | "
            f"{f2(result['deltas']['p95_e2e_ms_new_vs_cache_limited'])} ms |"
        ),
        (
            "| p95 TTFT old ours -> TPOT-optimized ours | "
            f"{f2(result['deltas']['p95_ttft_ms_old_to_new'])} ms |"
        ),
        "",
        "## TPOT Path Metrics",
        "",
        "| metric | value |",
        "|---|---:|",
        (
            f"| raw edge TPOT residual p95 | "
            f"{f2(new_ours['p95_raw_edge_residual_tpot_ms'])} ms |"
        ),
        (
            f"| visible edge TPOT residual p95 | "
            f"{f2(new_ours['p95_edge_residual_tpot_ms'])} ms |"
        ),
        (
            f"| per-token visible TPOT residual p95 | "
            f"{f2(new_ours['p95_edge_residual_tpot_per_token_ms'])} ms |"
        ),
        (
            f"| TPOT remote multiplier p95 | "
            f"{f2(new_ours['p95_edge_tpot_remote_multiplier'])} |"
        ),
        (
            f"| projected p95 TPOT before measured run | "
            f"{f2(projected_tpot_ms)} ms |"
        ),
        "",
        "## Reading",
        "",
        (
            "- TPOT 优化方向成立：p95 TPOT 从 25.17 ms 降到 7.59 ms，"
            "低于 hot-cache reference 的 9.17 ms。"
        ),
        (
            "- p95 e2e 也从 233.29 ms 降到 150.92 ms，已经低于 "
            "hot-cache reference 的 178.53 ms 和 cache-limited reference 的 266.51 ms。"
        ),
        (
            "- 但这是 ours-only run 与旧 baseline reference 的比较；下一步必须同场景复跑 "
            "three-mode comparison，排除 run-to-run 波动。"
        ),
        (
            "- TTFT 这次从 58.19 ms 升到 108.85 ms，仍低于 hot-cache 114.39 ms，"
            "但说明 TPOT 优化 run 不能单独替代完整三模式结果。"
        ),
        (
            "- every-4 是 decode partial/stale residual 的上限模拟，必须补 quality check。"
        ),
        "",
        "## Sources",
        "",
        f"- `{rel(BASELINE_SUITE)}`",
        f"- `{rel(TPOT_SUITE)}`",
        f"- `{rel(TPOT_VALIDATION)}`",
        f"- `{rel(PLAN)}`",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "new_p95_tpot_ms": new_ours["p95_tpot_ms"],
        "delta_old_to_new_tpot_ms": result["deltas"][
            "p95_tpot_ms_old_to_new"
        ],
        "valid": validation["valid"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
