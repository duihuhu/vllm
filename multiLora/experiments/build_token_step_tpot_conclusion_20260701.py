#!/usr/bin/env python3
"""Build a conclusion note for token-step TPOT stale residual curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora/experiments"


def load(path: str) -> dict[str, Any]:
    return json.loads((EXP / path).read_text(encoding="utf-8"))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def compact(run: dict[str, Any], source: str) -> dict[str, Any]:
    return {
        "source": source,
        "N": run["every_n"],
        "steps": run["steps"],
        "real_provider_calls": run["real_provider_calls"],
        "stale_reuse_calls": run["stale_reuse_calls"],
        "stale_reuse_ratio": run["stale_reuse_ratio"],
        "step_mean_ms": run["elapsed_ms"]["mean"],
        "step_p50_ms": run["elapsed_ms"]["p50"],
        "step_p95_ms": run["elapsed_ms"]["p95"],
        "reuse_step_p95_ms": run["reuse_elapsed_ms"]["p95"],
        "provider_rtt_p95_ms": run["provider_roundtrip_ms"]["p95"],
        "compute_mean_ms": run["compute_ms"]["mean"],
    }


def main() -> None:
    normal = load("provider_side_token_step_stale_curve_20260701.json")
    high = load("provider_side_token_step_stale_curve_highN_20260701.json")
    rows = [
        compact(run, "N1-8")
        for run in normal["runs"]
    ] + [
        compact(run, "highN")
        for run in high["runs"]
    ]
    result = {
        "experiment": "token_step_tpot_conclusion",
        "date": "2026-07-01",
        "rows": rows,
        "conclusions": [
            "Provider-side stale residual reduces real Jetson RPC calls exactly "
            "as expected: N=4 reuses 24/32 token steps and N=8 reuses 28/32.",
            "Mean token-step latency drops sharply: N=1 178.56 ms, N=4 "
            "16.75 ms, N=8 9.32 ms in the 32-step run.",
            "Step p95 remains near the real provider RTT for N<=16 because p95 "
            "still samples refresh steps.",
            "N=32 reduces refresh ratio below 5% and finally moves step p95 to "
            "reuse-step latency, but this is likely too stale without quality "
            "validation.",
            "Therefore the next TPOT optimization target should be N=4/8 plus "
            "serving overlap or async refresh, not simply making N extremely "
            "large.",
        ],
    }
    out_json = EXP / "token_step_tpot_conclusion_20260701.json"
    out_md = EXP / "token_step_tpot_conclusion_20260701.md"
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Token-step TPOT Conclusion（2026-07-01）",
        "",
        "## 目的",
        "",
        "把 provider-side stale residual 从 OpenAI serving smoke 进一步推进到"
        "可控 token-step benchmark：每一步都调用真实 `EdgeLoRAResidualProvider`，"
        "直接观察 N 对真实 Jetson RPC、reuse ratio 和 TPOT proxy 的影响。",
        "",
        "## 结果",
        "",
        "| source | N | steps | real calls | reuse calls | reuse ratio | step mean | step p50 | step p95 | reuse p95 | provider RTT p95 | compute mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['source']} | {row['N']} | {row['steps']} | "
            f"{row['real_provider_calls']} | {row['stale_reuse_calls']} | "
            f"{row['stale_reuse_ratio']:.3f} | "
            f"{f2(row['step_mean_ms'])} ms | "
            f"{f2(row['step_p50_ms'])} ms | "
            f"{f2(row['step_p95_ms'])} ms | "
            f"{f2(row['reuse_step_p95_ms'])} ms | "
            f"{f2(row['provider_rtt_p95_ms'])} ms | "
            f"{f2(row['compute_mean_ms'])} ms |")
    lines.extend([
        "",
        "## 结论",
        "",
        "- every-N 已经真实降低 provider RPC 次数：N=4 是 8 次真实 RPC + "
        "24 次 reuse，N=8 是 4 次真实 RPC + 28 次 reuse。",
        "- mean token-step latency 明显下降：N=1 为 178.56 ms，N=4 为 "
        "16.75 ms，N=8 为 9.32 ms。",
        "- 但 N<=16 的 step p95 仍接近 58-60 ms，因为 p95 仍采样到 "
        "scheduled refresh step。",
        "- N=32 把 refresh ratio 降到 3.125%，step p95 才降到 0.20 ms；"
        "但 N=32 的 residual 过旧风险更高，必须经过质量实验，不能直接作为默认。",
        "- 因此下一步 TPOT p95 的主要方向不是继续盲目增大 N，而是 "
        "`N=4/8 + serving overlap / async refresh / batch scheduler`，把 refresh "
        "step 从用户可见 token path 里藏掉。",
        "",
        "## Artifacts",
        "",
        "- `provider_side_token_step_stale_curve_20260701.md/json`",
        "- `provider_side_token_step_stale_curve_highN_20260701.md/json`",
        "- `provider_side_token_step_stale_curve_20260701_N*.provider_trace.jsonl`",
        "- `provider_side_token_step_stale_curve_highN_20260701_N*.provider_trace.jsonl`",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(out_json.relative_to(ROOT)),
        "output_md": str(out_md.relative_to(ROOT)),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
