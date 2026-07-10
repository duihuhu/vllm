#!/usr/bin/env python3
"""Summarize provider-side stale residual smoke results."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora/experiments"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_trace(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_trace(path: Path) -> dict[str, Any]:
    rows = read_trace(path)
    real = [row for row in rows if not row.get("stale_residual_reused")]
    reuse = [row for row in rows if row.get("stale_residual_reused")]
    rtt = [float(row.get("provider_roundtrip_ms", 0.0)) for row in real]
    reasons: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("stale_residual_refresh_reason"))
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "trace_rows": len(rows),
        "real_provider_calls": len(real),
        "stale_reuse_calls": len(reuse),
        "stale_reuse_ratio": len(reuse) / len(rows) if rows else 0.0,
        "refresh_reasons": reasons,
        "provider_rtt_mean_ms": mean(rtt) if rtt else 0.0,
        "provider_rtt_p50_ms": percentile(rtt, 50),
        "provider_rtt_p95_ms": percentile(rtt, 95),
        "provider_rtt_max_ms": max(rtt) if rtt else 0.0,
    }


def row(tag: str) -> dict[str, Any]:
    data = read_json(
        EXP / f"openai_8016_stale{tag}_qkv_smoke_r2_t8_req8_20260630.json")
    summary = data["summary"]
    trace = summarize_trace(
        EXP / f"openai_edge_8016_stale{tag}_qkv_trace_20260630.jsonl")
    return {
        "tag": tag,
        "completed": summary["completed"],
        "failed": summary["failed"],
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "p95_tpot_ms": summary["p95_tpot_ms"],
        "p95_e2e_ms": summary["p95_e2e_ms"],
        "throughput_req_s": summary["throughput_req_s"],
        "slo_attainment": summary["slo_attainment"],
        **trace,
    }


def f2(value: float) -> str:
    return f"{value:.2f}"


def main() -> None:
    rows = [row("N1"), row("N4")]
    by_tag = {item["tag"]: item for item in rows}
    n1 = by_tag["N1"]
    n4 = by_tag["N4"]
    output = {
        "experiment": "provider_side_stale_residual_smoke",
        "date": "2026-07-01",
        "config": {
            "server": "5090:8016",
            "edge_worker": "Jetson 100.119.106.3:9210",
            "policy": "layer0 qkv_proj only, int8 wire, torch_cuda codec",
            "requests": 8,
            "request_rate": 2,
            "max_tokens": 8,
        },
        "rows": rows,
        "deltas_N4_vs_N1": {
            "p95_tpot_ms": n4["p95_tpot_ms"] - n1["p95_tpot_ms"],
            "p95_ttft_ms": n4["p95_ttft_ms"] - n1["p95_ttft_ms"],
            "p95_e2e_ms": n4["p95_e2e_ms"] - n1["p95_e2e_ms"],
            "real_provider_calls": (
                n4["real_provider_calls"] - n1["real_provider_calls"]),
            "stale_reuse_calls": (
                n4["stale_reuse_calls"] - n1["stale_reuse_calls"]),
        },
        "interpretation": [
            "Provider-side stale residual reuse is now observed in the real "
            "OpenAI serving path, not only in latency-side simulation.",
            "N=4 produced stale_residual_reused=true rows and reduced visible "
            "TPOT sharply in this qkv-only smoke.",
            "The current graph-safe qkv path has provider-call granularity that "
            "does not equal request-by-token granularity, so this is a serving "
            "smoke rather than the final token-path TPOT proof.",
            "N=1 showed heavy provider tail, confirming that remote provider "
            "round trips must be hidden, reduced, or skipped for TPOT.",
        ],
    }
    json_path = EXP / "provider_side_stale_residual_smoke_20260701.json"
    md_path = EXP / "provider_side_stale_residual_smoke_20260701.md"
    json_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Provider-side Stale Residual Smoke（2026-07-01）",
        "",
        "## 目的",
        "",
        "验证 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` 是否真的在 OpenAI "
        "serving + Jetson provider 路径中跳过 socket RPC，而不是只在 benchmark "
        "中做 latency-side 模拟。",
        "",
        "## 配置",
        "",
        "| item | value |",
        "|---|---|",
        "| server | 5090 `localhost:8016` |",
        "| edge worker | Jetson `100.119.106.3:9210` |",
        "| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |",
        "| requests | 8 |",
        "| request rate | 2 req/s |",
        "| max tokens | 8 |",
        "",
        "## 结果",
        "",
        "| N | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | trace rows | real provider calls | stale reuse calls | reuse ratio | provider RTT p95 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item['tag'].removeprefix('N')} | {item['completed']}/8 | "
            f"{f2(item['p95_ttft_ms'])} ms | "
            f"{f2(item['p95_tpot_ms'])} ms | "
            f"{f2(item['p95_e2e_ms'])} ms | "
            f"{f2(item['throughput_req_s'])} req/s | "
            f"{f2(item['slo_attainment'])} | "
            f"{item['trace_rows']} | {item['real_provider_calls']} | "
            f"{item['stale_reuse_calls']} | "
            f"{item['stale_reuse_ratio']:.3f} | "
            f"{f2(item['provider_rtt_p95_ms'])} ms |")
    lines.extend([
        "",
        "## 直接结论",
        "",
        f"- N=4 相比 N=1，p95 TPOT 从 {f2(n1['p95_tpot_ms'])} ms 降到 "
        f"{f2(n4['p95_tpot_ms'])} ms。",
        f"- N=4 trace 中出现 {n4['stale_reuse_calls']} 条 "
        "`stale_residual_reused=true`，reuse ratio="
        f"{n4['stale_reuse_ratio']:.3f}。",
        f"- N=1 trace 没有 stale reuse，provider RTT p95 为 "
        f"{f2(n1['provider_rtt_p95_ms'])} ms，说明真实 provider tail 会严重放大 "
        "TPOT/e2e。",
        "- 这证明 provider-side stale residual 开关已进入真实 serving 路径。",
        "",
        "## 边界",
        "",
        "- 当前 qkv-only graph-safe path 的 provider-call 粒度不等于严格的 "
        "request-token 粒度；N=1 只有 4 条 provider trace，N=4 有 8 条 trace。",
        "- 因此这次结果是 provider-side serving smoke，不是最终 token-path TPOT "
        "quality proof。",
        "- 下一步需要做 request/token-aware trace，或在更可控的 decode-loop "
        "benchmark 中强制每 token 触发 provider，再跑 N=1/2/4/8 曲线。",
        "",
        "## Artifacts",
        "",
        "- `openai_8016_staleN1_qkv_smoke_r2_t8_req8_20260630.json`",
        "- `openai_8016_staleN4_qkv_smoke_r2_t8_req8_20260630.json`",
        "- `openai_edge_8016_staleN1_qkv_trace_20260630.jsonl`",
        "- `openai_edge_8016_staleN4_qkv_trace_20260630.jsonl`",
        "- `provider_side_stale_residual_smoke_20260701.json`",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "json": str(json_path.relative_to(ROOT)),
        "md": str(md_path.relative_to(ROOT)),
        "rows": rows,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
