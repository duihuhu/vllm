#!/usr/bin/env python3
"""Project e2e/TPOT wins under candidate residual gates."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
INPUT = EXP / "e2e_residual_budget_a50a100_20260630.json"
OUT_JSON = EXP / "residual_gate_sensitivity_20260630.json"
OUT_MD = EXP / "residual_gate_sensitivity_20260630.md"

RESIDUAL_GATES_MS = [96.65809057478327, 60.0, 40.0, 30.0, 20.0, 10.0]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.2f}"


def summarize(rows: list[dict[str, Any]], residual_ms: float) -> dict[str, Any]:
    e2e_cache_wins = [
        row for row in rows
        if float(row["budget_e2e_cache_ms"]) >= residual_ms
    ]
    e2e_hot_wins = [
        row for row in rows
        if float(row["budget_e2e_hot_ms"]) >= residual_ms
    ]
    tpot_cache_wins = [
        row for row in rows
        if float(row["budget_tpot_cache_ms"]) >= residual_ms
    ]
    tpot_hot_wins = [
        row for row in rows
        if float(row["budget_tpot_hot_ms"]) >= residual_ms
    ]
    total = len(rows)
    return {
        "residual_ms": residual_ms,
        "e2e_wins_vs_cache": len(e2e_cache_wins),
        "e2e_wins_vs_hot": len(e2e_hot_wins),
        "tpot_wins_vs_cache": len(tpot_cache_wins),
        "tpot_wins_vs_hot": len(tpot_hot_wins),
        "e2e_win_rate_vs_cache": len(e2e_cache_wins) / total,
        "e2e_win_rate_vs_hot": len(e2e_hot_wins) / total,
        "tpot_win_rate_vs_cache": len(tpot_cache_wins) / total,
        "tpot_win_rate_vs_hot": len(tpot_hot_wins) / total,
        "comparisons": total,
    }


def group_key(row: dict[str, Any]) -> tuple[str, float]:
    return (str(row["workload"]), float(row["request_rate"]))


def summarize_by_workload_rate(
    rows: list[dict[str, Any]],
    residual_ms: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)

    out = []
    for (workload, rate), group in sorted(groups.items()):
        total = len(group)
        out.append({
            "workload": workload,
            "request_rate": rate,
            "residual_ms": residual_ms,
            "comparisons": total,
            "e2e_wins_vs_cache": sum(
                float(row["budget_e2e_cache_ms"]) >= residual_ms
                for row in group
            ),
            "tpot_wins_vs_cache": sum(
                float(row["budget_tpot_cache_ms"]) >= residual_ms
                for row in group
            ),
            "mean_budget_e2e_cache_ms": mean(
                float(row["budget_e2e_cache_ms"]) for row in group
            ),
            "mean_budget_tpot_cache_ms": mean(
                float(row["budget_tpot_cache_ms"]) for row in group
            ),
        })
    return out


def main() -> None:
    data = load(INPUT)
    rows = data["scenario_budgets"]
    sensitivity = [summarize(rows, gate) for gate in RESIDUAL_GATES_MS]
    by_group = {
        str(gate): summarize_by_workload_rate(rows, gate)
        for gate in [40.0, 20.0, 10.0]
    }

    result = {
        "date": "2026-06-30",
        "experiment": "residual_gate_sensitivity",
        "source": str(INPUT.relative_to(ROOT)),
        "method": (
            "For each scenario, a candidate residual is counted as an e2e win "
            "when budget_e2e_cache_ms >= residual, and as a TPOT win when "
            "budget_tpot_cache_ms >= residual. This is a budget projection "
            "from existing summaries, not a new serving run."
        ),
        "coverage": data["coverage"],
        "current_residual_ms": data["current_residual_ms"],
        "sensitivity": sensitivity,
        "by_workload_rate": by_group,
        "interpretation": {
            "40ms": (
                "Starts to make p95 e2e competitive, but only for a subset of "
                "scenarios; it is a first engineering gate, not final proof."
            ),
            "20ms": (
                "Makes most p95 e2e comparisons winnable and aligns with the "
                "p10 e2e budget, so it is the stable e2e gate."
            ),
            "10ms": (
                "Needed for TPOT: the mean p95 TPOT budget is about 10.81 ms, "
                "so this is the token-path gate."
            ),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Residual Gate Sensitivity（2026-06-30）",
        "",
        "这张表回答：如果后续 grouped/coalesced provider + overlap/batch scheduler "
        "真的把 residual 降到 40/20/10 ms，现有 48 个 e2e comparison 中分别有多少"
        "可以预计赢 cache-limited cloud。",
        "",
        "## Method",
        "",
        "对每个 scenario，如果 `budget_e2e_cache_ms >= candidate residual`，"
        "就记为该 residual 下 p95 e2e 预计能赢 cache-limited cloud；"
        "TPOT 使用 `budget_tpot_cache_ms` 同样判断。这是基于已有 summary 的"
        "预算投影，不是新的 serving run。",
        "",
        "## Overall Sensitivity",
        "",
        "| residual | e2e wins vs cache | e2e wins vs hot | TPOT wins vs cache | TPOT wins vs hot |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in sensitivity:
        total = row["comparisons"]
        lines.append(
            f"| {fmt(row['residual_ms'])} ms | "
            f"{row['e2e_wins_vs_cache']}/{total} | "
            f"{row['e2e_wins_vs_hot']}/{total} | "
            f"{row['tpot_wins_vs_cache']}/{total} | "
            f"{row['tpot_wins_vs_hot']}/{total} |"
        )

    lines.extend([
        "",
        "## Workload/Rate View",
        "",
        "下面只列 40/20/10 ms 三个 gate。`e2e wins` 和 `TPOT wins` 都是 vs "
        "cache-limited cloud。",
        "",
        "| gate | workload | rate | e2e wins | TPOT wins | mean e2e budget | mean TPOT budget |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for gate in [40.0, 20.0, 10.0]:
        for row in by_group[str(gate)]:
            total = row["comparisons"]
            lines.append(
                f"| {fmt(gate)} ms | {row['workload']} | "
                f"{fmt(row['request_rate'])} | "
                f"{row['e2e_wins_vs_cache']}/{total} | "
                f"{row['tpot_wins_vs_cache']}/{total} | "
                f"{fmt(row['mean_budget_e2e_cache_ms'])} ms | "
                f"{fmt(row['mean_budget_tpot_cache_ms'])} ms |"
            )

    lines.extend([
        "",
        "## 读法",
        "",
        "- 40 ms 是第一道 e2e 工程门槛：它能让一部分场景开始赢，但还不是稳定最终证明。",
        "- 20 ms 对应更稳的 e2e gate，因为它接近 p10 e2e budget 21.44 ms。",
        "- 10 ms 是 TPOT gate，因为平均 p95 TPOT budget 只有 10.81 ms。",
        "- 因此第 4 步复跑前，至少要看到 measured residual 进入 20-40 ms，"
        "若要写 TPOT/e2e 完整 claim，则必须继续逼近 10 ms。",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "sensitivity": sensitivity,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
