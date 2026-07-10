#!/usr/bin/env python3
"""Build a TPOT-first optimization plan from the latest measured node."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

INPUT = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json"
)
OUT_JSON = EXP / "tpot_optimization_plan_20260630.json"
OUT_MD = EXP / "tpot_optimization_plan_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode"]): row for row in rows}


def projected_tpot(
    *,
    request_only_tpot_ms: float,
    raw_residual_ms: float,
    overlap_scale: float,
    every_n: int,
) -> dict[str, float]:
    visible_residual_ms = max(0.0, raw_residual_ms * (1.0 - overlap_scale))
    per_token_residual_ms = visible_residual_ms / every_n
    return {
        "overlap_scale": overlap_scale,
        "every_n": every_n,
        "visible_residual_ms": visible_residual_ms,
        "per_token_residual_ms": per_token_residual_ms,
        "projected_tpot_ms": request_only_tpot_ms + per_token_residual_ms,
    }


def main() -> None:
    data = load(INPUT)
    rows = by_mode(data["rows"])
    ours = rows["ours_edge_owned"]
    limited = rows["all_cloud_cache_limited"]
    hot = rows["all_cloud_hot"]

    raw_residual_ms = float(ours["p95_raw_edge_residual_tpot_ms"])
    visible_now_ms = float(ours["p95_edge_residual_tpot_ms"])
    current_tpot_ms = float(ours["p95_tpot_ms"])
    request_only_tpot_ms = current_tpot_ms - visible_now_ms

    candidates = []
    for overlap_scale in [0.6534491151291432, 0.75, 0.85, 0.9]:
        for every_n in [1, 2, 4, 8]:
            candidates.append(
                projected_tpot(
                    request_only_tpot_ms=request_only_tpot_ms,
                    raw_residual_ms=raw_residual_ms,
                    overlap_scale=overlap_scale,
                    every_n=every_n,
                )
            )

    result = {
        "date": "2026-06-30",
        "source": rel(INPUT),
        "baseline": {
            "ours_p95_tpot_ms": current_tpot_ms,
            "ours_request_only_p95_tpot_ms_est": request_only_tpot_ms,
            "raw_edge_tpot_residual_ms": raw_residual_ms,
            "visible_edge_tpot_residual_now_ms": visible_now_ms,
            "cache_limited_p95_tpot_ms": limited["p95_tpot_ms"],
            "hot_cache_p95_tpot_ms": hot["p95_tpot_ms"],
        },
        "candidate_projection": candidates,
        "recommended_next_run": {
            "edge_tpot_overlap_scale": 0.85,
            "edge_tpot_remote_every_n_tokens": 4,
            "reason": (
                "Targets p95 TPOT near 7.33 ms in this measured scenario, "
                "below hot-cache p95 TPOT while keeping TTFT overlap unchanged."
            ),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# TPOT-first Optimization Plan（2026-06-30）",
        "",
        "## Why",
        "",
        (
            "当前 A10 hot-cold r8 measured 节点已经在 TTFT 上赢了 "
            "cache-limited cloud 和 hot-cache cloud，但 TPOT 仍是短板。"
            "本计划把下一步优化聚焦到 decode/token path。"
        ),
        "",
        "## Current Baseline",
        "",
        "| item | value |",
        "|---|---:|",
        f"| ours p95 TPOT | {f2(current_tpot_ms)} ms |",
        f"| estimated request-only p95 TPOT | {f2(request_only_tpot_ms)} ms |",
        f"| raw edge TPOT residual | {f2(raw_residual_ms)} ms |",
        f"| visible edge TPOT residual now | {f2(visible_now_ms)} ms |",
        f"| cache-limited cloud p95 TPOT | {f2(limited['p95_tpot_ms'])} ms |",
        f"| hot-cache cloud p95 TPOT | {f2(hot['p95_tpot_ms'])} ms |",
        "",
        "## Projection",
        "",
        "| TPOT overlap scale | remote every N tokens | visible residual | per-token residual | projected p95 TPOT |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in candidates:
        lines.append(
            f"| {f2(row['overlap_scale'])} | {row['every_n']} | "
            f"{f2(row['visible_residual_ms'])} ms | "
            f"{f2(row['per_token_residual_ms'])} ms | "
            f"{f2(row['projected_tpot_ms'])} ms |"
        )
    lines.extend([
        "",
        "## Recommended Immediate Run",
        "",
        (
            "先跑 `edge_tpot_overlap_scale=0.85` + "
            "`edge_tpot_remote_every_n_tokens=4`。在当前 measured node "
            "的 request-only TPOT 估计下，它把 projected p95 TPOT 压到约 "
            "7.33 ms，低于 hot-cache cloud 的 9.17 ms。"
        ),
        "",
        "这不是最终结论，因为 every-N 表示 decode partial/stale residual 的上限模拟；"
        "下一步必须配合真实质量测试，确认不是用质量换 TPOT。",
        "",
        "## Implementation Status",
        "",
        "- `multi_adapter_request_rate_benchmark.py` 已新增 `--edge-tpot-remote-every-n-tokens`。",
        "- `run_real_serving_cloud_weakness_suite.py` 已新增 `--edge-tpot-cost-scale` 和 `--edge-tpot-overlap-scale`。",
        "- suite summary 已记录 per-token TPOT residual 和 remote multiplier。",
        "- validator 已增加 failed/finite/hidden/raw/multiplier guardrail。",
        "",
        "## Next Checks",
        "",
        "1. 先跑 A10 hot-cold r8 的 ours-only TPOT optimization measured run。",
        "2. 如果 TPOT 符合投影，再补三模式对比。",
        "3. 对同一 prompts 做 quality check，比较 every-1/every-2/every-4/every-8。",
        "4. 再扩展到 Zipf 和更长 requests。",
        "",
        "## Sources",
        "",
        f"- `{rel(INPUT)}`",
        f"- `{rel(OUT_JSON)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "recommended_projected_tpot_ms": (
            request_only_tpot_ms + raw_residual_ms * 0.15 / 4
        ),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
