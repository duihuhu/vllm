#!/usr/bin/env python3
"""Build conclusion note for async-refresh TPOT benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora/experiments"


def load(name: str) -> dict[str, Any]:
    return json.loads((EXP / name).read_text(encoding="utf-8"))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def main() -> None:
    sync = load("token_step_tpot_conclusion_20260701.json")
    async_data = load("async_refresh_token_step_benchmark_20260701.json")
    async_rows = []
    for run in async_data["runs"]:
        async_rows.append({
            "N": run["every_n"],
            "visible_mean_ms": run["visible_ms"]["mean"],
            "visible_p95_ms": run["visible_ms"]["p95"],
            "scheduled_refreshes": run["scheduled_refreshes"],
            "started_refreshes": run["started_refreshes"],
            "completed_refreshes": run["completed_refreshes"],
            "skipped_pending_refreshes": run["skipped_pending_refreshes"],
            "refresh_p95_ms": run["async_refresh_elapsed_ms"]["p95"],
            "provider_rtt_p95_ms": run["provider_roundtrip_ms"]["p95"],
            "cache_age_p95": run["cache_age_steps"]["p95"],
        })
    result = {
        "experiment": "async_refresh_tpot_conclusion",
        "date": "2026-07-01",
        "sync_reference": "token_step_tpot_conclusion_20260701.json",
        "async_source": "async_refresh_token_step_benchmark_20260701.json",
        "async_rows": async_rows,
        "conclusions": [
            "Synchronous every-N reduces mean cost but p95 remains near refresh "
            "RTT for N<=16.",
            "Controlled async refresh keeps real Jetson refresh in the "
            "background while visible token p95 stays near the simulated base "
            "token compute cost.",
            "With 8 ms/token base compute, N=8 is the first stable point in this "
            "run: no skipped pending refreshes and visible p95 is 8.21 ms.",
            "N=4 also has low visible p95, but half of its scheduled refreshes "
            "are skipped because 4*8 ms is smaller than the 59 ms refresh RTT.",
            "The next serving target should implement async refresh/overlap in "
            "the vLLM path and use N=8 as the first conservative candidate.",
        ],
    }
    out_json = EXP / "async_refresh_tpot_conclusion_20260701.json"
    out_md = EXP / "async_refresh_tpot_conclusion_20260701.md"
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Async-refresh TPOT Conclusion（2026-07-01）",
        "",
        "## 背景",
        "",
        "同步 every-N token-step 曲线已经证明：N=4/8 能显著降低 mean "
        "token-step latency，但 p95 仍会采样到 scheduled refresh step，因此仍接近 "
        "58-60 ms provider RTT。这里进一步验证：如果 refresh 放到后台，前台 "
        "token path 只消费 cached residual，可见 TPOT p95 是否能下降。",
        "",
        "## Async-refresh 结果",
        "",
        "| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in async_rows:
        lines.append(
            f"| {row['N']} | {f2(row['visible_mean_ms'])} ms | "
            f"{f2(row['visible_p95_ms'])} ms | "
            f"{row['scheduled_refreshes']} | {row['started_refreshes']} | "
            f"{row['completed_refreshes']} | "
            f"{row['skipped_pending_refreshes']} | "
            f"{f2(row['refresh_p95_ms'])} ms | "
            f"{f2(row['provider_rtt_p95_ms'])} ms | "
            f"{f2(row['cache_age_p95'])} |")
    lines.extend([
        "",
        "## 结论",
        "",
        "- async refresh 把真实 Jetson refresh p95 约 59-60 ms 留在后台，"
        "前台 visible p95 降到约 8.2 ms。",
        "- N=4 visible p95 也低，但 16 次 scheduled refresh 只有 8 次真正启动，"
        "另 8 次因为上一次 refresh 仍 pending 被跳过，说明 4*8 ms 间隔不够覆盖 "
        "当前 provider RTT。",
        "- N=8 在本实验中是第一个稳定点：8 次 scheduled refresh 都启动并完成，"
        "没有 pending skip，visible p95=8.21 ms。",
        "- 因此下一步 serving 实现建议优先做 `N=8 + async refresh/overlap`，"
        "再回到 N=4 看 batch scheduler 能否吸收 pending refresh。",
        "",
        "## 下一步",
        "",
        "1. 在真实 vLLM serving path 中记录 `provider_start/provider_ready/"
        "token_need_time/provider_wait`。",
        "2. 实现 token scheduler 的 async refresh：decode 当前 token 使用 cached "
        "residual，后台刷新下一批 residual。",
        "3. 用 N=8 先做 quality smoke，再尝试 N=4 + batch scheduler。",
        "4. 复跑 OpenAI serving N 曲线，比较 visible TPOT p95 是否接近 async "
        "prototype。",
        "",
        "## Artifacts",
        "",
        "- `async_refresh_token_step_benchmark_20260701.md/json`",
        "- `async_refresh_tpot_conclusion_20260701.md/json`",
        "- `token_step_tpot_conclusion_20260701.md/json`",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(out_json.relative_to(ROOT)),
        "output_md": str(out_md.relative_to(ROOT)),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
