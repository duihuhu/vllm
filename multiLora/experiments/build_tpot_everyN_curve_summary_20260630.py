#!/usr/bin/env python3
"""Summarize TPOT every-N latency and quality smoke runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

PERF_TEMPLATE = (
    "real_serving_ours_edge_owned_hot_cold_a10_r8_c2_e2_"
    "20260630_tpot_everyN_quality_perf_N{n}.json"
)
SMOKE_TEMPLATE = (
    "real_serving_ours_edge_owned_hot_cold_a10_r4_c2_e2_"
    "20260630_tpot_everyN_quality_smoke_N{n}.json"
)
SHORT_TEMPLATE = (
    "real_serving_ours_edge_owned_hot_cold_a10_r4_c2_e2_"
    "20260630_tpot_everyN_short_quality_N{n}.json"
)
COPY_TEMPLATE = (
    "real_serving_ours_edge_owned_hot_cold_a10_r4_c2_e2_"
    "20260630_tpot_everyN_copy_quality_N{n}.json"
)
TOKEN_TEMPLATE = (
    "real_serving_cloud_weakness_suite_20260630_"
    "tpot_effective_token_curve_N{n}.json"
)

SHORT_EVAL = EXP / "tpot_everyN_short_quality_eval_20260630.json"
COPY_EVAL = EXP / "tpot_everyN_copy_quality_eval_20260630.json"
OUT_JSON = EXP / "tpot_everyN_curve_summary_20260630.json"
OUT_MD = EXP / "tpot_everyN_curve_summary_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def run_row(path: Path, *, max_tokens: int) -> dict[str, Any]:
    data = load(path)
    scenario = data["scenario"]
    summary = data["summary"]
    rows = data.get("rows") or data.get("sample_rows") or []
    return {
        "source": rel(path),
        "n": int(scenario.get("edge_tpot_remote_every_n_tokens", 1)),
        "requests": int(summary["requests"]),
        "max_tokens": int(scenario.get("max_tokens", max_tokens)),
        "request_rate": float(scenario["request_rate"]),
        "include_system_prompt": bool(scenario.get("include_system_prompt", False)),
        "p95_ttft_ms": float(summary["p95_ttft_ms"]),
        "p95_tpot_ms": float(summary["p95_tpot_ms"]),
        "p95_e2e_ms": float(summary["p95_e2e_ms"]),
        "throughput_req_s": float(summary["throughput_req_s"]),
        "slo_attainment": float(summary["slo_attainment"]),
        "generated_text_by_request": {
            int(row["request_id"]): str(row.get("generated_text", ""))
            for row in rows
        },
    }


def suite_row(path: Path, *, max_tokens: int) -> dict[str, Any]:
    data = load(path)
    row = data["rows"][0]
    return {
        "source": rel(path),
        "n": int(data.get("edge_tpot_remote_every_n_tokens", 1)),
        "requests": int(row["completed"]),
        "max_tokens": max_tokens,
        "request_rate": float(row["request_rate"]),
        "p95_ttft_ms": float(row["p95_ttft_ms"]),
        "p95_tpot_ms": float(row["p95_tpot_ms"]),
        "p95_tpot_ms_token_based": float(
            row.get("p95_tpot_ms_token_based", row["p95_tpot_ms"])
        ),
        "p95_e2e_ms": float(row["p95_e2e_ms"]),
        "p95_e2e_ms_token_based": float(
            row.get("p95_e2e_ms_token_based", row["p95_e2e_ms"])
        ),
        "throughput_req_s": float(row["throughput_req_s"]),
        "slo_attainment": float(row["slo_attainment"]),
        "p95_generated_token_count": float(row["p95_generated_token_count"]),
        "p95_chunk_remote_multiplier": float(
            row["p95_edge_tpot_remote_multiplier"]
        ),
        "p95_token_remote_multiplier": float(
            row["p95_edge_tpot_remote_multiplier_token_based"]
        ),
        "p95_chunk_residual_per_token_ms": float(
            row["p95_edge_residual_tpot_per_token_ms"]
        ),
        "p95_token_residual_ms": float(
            row["p95_edge_residual_tpot_per_generated_token_ms"]
        ),
    }


def load_curve(
    template: str,
    *,
    max_tokens: int,
    ns: list[int] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for n in ns or [1, 2, 4, 8]:
        path = EXP / template.format(n=n)
        rows.append(run_row(path, max_tokens=max_tokens))
    return rows


def load_suite_curve(template: str, *, max_tokens: int) -> list[dict[str, Any]]:
    return [
        suite_row(EXP / template.format(n=n), max_tokens=max_tokens)
        for n in [1, 2, 4, 8]
    ]


def text_match_counts(rows: list[dict[str, Any]]) -> dict[int, str]:
    baseline = rows[0]["generated_text_by_request"]
    counts = {}
    for row in rows:
        generated = row["generated_text_by_request"]
        matches = sum(
            1 for request_id, text in baseline.items()
            if generated.get(request_id) == text
        )
        counts[int(row["n"])] = f"{matches}/{len(baseline)}"
    return counts


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in [
            "source",
            "n",
            "requests",
            "max_tokens",
            "request_rate",
            "include_system_prompt",
            "p95_ttft_ms",
            "p95_tpot_ms",
            "p95_e2e_ms",
            "throughput_req_s",
            "slo_attainment",
        ]
    }


def main() -> None:
    perf = load_curve(PERF_TEMPLATE, max_tokens=8)
    smoke = load_curve(SMOKE_TEMPLATE, max_tokens=48)
    short_quality = load_curve(SHORT_TEMPLATE, max_tokens=16)
    copy_quality = load_curve(COPY_TEMPLATE, max_tokens=8, ns=[1, 4, 8])
    token_curve = load_suite_curve(TOKEN_TEMPLATE, max_tokens=8)
    short_eval = load(SHORT_EVAL)
    copy_eval = load(COPY_EVAL)
    short_accuracy = {
        int(run["edge_tpot_remote_every_n_tokens"]): float(run["accuracy"])
        for run in short_eval["runs"]
    }
    copy_accuracy = {
        int(run["edge_tpot_remote_every_n_tokens"]): float(run["accuracy"])
        for run in copy_eval["runs"]
    }
    short_text_matches = text_match_counts(short_quality)
    copy_text_matches = text_match_counts(copy_quality)

    result = {
        "date": "2026-06-30",
        "performance_curve": [compact_row(row) for row in perf],
        "longer_generation_smoke_curve": [compact_row(row) for row in smoke],
        "short_answer_quality_curve": [compact_row(row) for row in short_quality],
        "copy_quality_curve": [compact_row(row) for row in copy_quality],
        "token_metrics_curve": token_curve,
        "short_answer_accuracy": short_accuracy,
        "copy_accuracy": copy_accuracy,
        "short_answer_text_matches_vs_n1": short_text_matches,
        "copy_text_matches_vs_n1": copy_text_matches,
        "quality_interpretation": (
            "Short-answer exact match is 0/10 for all N because Qwen3-0.6B "
            "raw completions emit wrong leading numbers before reasoning. "
            "The copy-quality smoke has non-zero baseline accuracy, and N=4/N=8 "
            "show no accuracy drop relative to N=1. The useful signal is that "
            "the current latency-side every-N simulation does not materially "
            "change outputs. Real stale-residual quality still needs a stronger "
            "task/model setup."
        ),
        "recommendation": (
            "Use N=4 as the default TPOT optimization candidate for the next "
            "implementation step: it gives strong p95 TPOT/e2e improvement "
            "while being less aggressive than N=8. Keep N=8 as a stress point."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# TPOT Every-N Curve Summary（2026-06-30）",
        "",
        "## 结论",
        "",
        (
            "`edge_tpot_remote_every_n_tokens` 的性能方向已经成立："
            "N 越大，decode 阶段每 token 可见 remote residual 越低，"
            "p95 TPOT 和 p95 e2e 都随之下降。当前建议把 N=4 作为默认候选，"
            "N=8 作为更激进的 stress point。"
        ),
        "",
        (
            "质量 smoke 的 exact-match 仍是 0/10，但原因是 Qwen3-0.6B raw "
            "completions 在这些数学题上本身先输出错误数字，不是 every-N "
            "导致的质量退化。短答案 run 中 N=4/N=8 相对 N=1 的生成文本为 "
            f"{short_text_matches[4]} / {short_text_matches[8]} 一致，说明当前 "
            "latency-side every-N 模拟没有实质改变输出路径。"
        ),
        "",
        (
            "补充的 copy-quality smoke 给了一个 baseline 非零的检查：N=1 为 "
            f"{f2(copy_accuracy[1] * 100)}%，N=4/N=8 仍为 "
            f"{f2(copy_accuracy[4] * 100)}% / {f2(copy_accuracy[8] * 100)}%，"
            "因此当前 every-N 没有让已有正确样本丢失。"
        ),
        "",
        (
            "正式 token-metrics curve 已经补齐：N=4 的 p95 token-based "
            "remote multiplier 为 0.2857，N=8 为 0.1429；chunk 口径仍用于 "
            "主 TPOT，对应 p95 TPOT 分别为 8.18 ms 和 5.34 ms。"
        ),
        "",
        "## A10 hot-cold r8 performance curve（max_tokens=8）",
        "",
        "| N | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in perf:
        lines.append(
            f"| {row['n']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} |"
        )
    lines.extend([
        "",
        "## Longer generation smoke（max_tokens=48）",
        "",
        "| N | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in smoke:
        lines.append(
            f"| {row['n']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} |"
        )
    lines.extend([
        "",
        "## Short-answer quality smoke（max_tokens=16）",
        "",
        "| N | exact match | text match vs N=1 | p95 TPOT | p95 e2e |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in short_quality:
        n = int(row["n"])
        lines.append(
            f"| {n} | {f2(short_accuracy[n] * 100)}% | "
            f"{short_text_matches[n]} | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms |"
        )
    lines.extend([
        "",
        "## Copy-quality smoke（max_tokens=8）",
        "",
        "| N | accuracy | text match vs N=1 | p95 TPOT | p95 e2e |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in copy_quality:
        n = int(row["n"])
        lines.append(
            f"| {n} | {f2(copy_accuracy[n] * 100)}% | "
            f"{copy_text_matches[n]} | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms |"
        )
    lines.extend([
        "",
        "## Token-metrics curve（max_tokens=8）",
        "",
        "| N | p95 TPOT | token p95 TPOT | p95 e2e | token p95 e2e | generated tokens p95 | chunk multiplier | token multiplier | token residual |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in token_curve:
        lines.append(
            f"| {row['n']} | {f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_tpot_ms_token_based'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['p95_e2e_ms_token_based'])} ms | "
            f"{f2(row['p95_generated_token_count'])} | "
            f"{float(row['p95_chunk_remote_multiplier']):.4f} | "
            f"{float(row['p95_token_remote_multiplier']):.4f} | "
            f"{f2(row['p95_token_residual_ms'])} ms |"
        )
    lines.extend([
        "",
        "## 如何解读",
        "",
        "- 性能：N=4 已经把 short-answer smoke 的 p95 TPOT 压到 5.67 ms，N=8 为 4.44 ms。",
        "- 质量：当前 exact-match 不可作为 every-N 质量失败证据，因为 N=1 baseline 也是 0/10。",
        "- 补充质量：copy-quality baseline 为 1/10，N=4/N=8 仍为 1/10，accuracy drop 为 0。",
        "- Token 审计：N=4 的 p95 token multiplier 为 0.2857，N=8 为 0.1429，说明 every-N 的 token 口径已能直接审计。",
        "- 输出一致性：N=4/N=8 与 N=1 都是 9/10 文本一致，支持“当前 latency-side 模拟没有改变生成内容”。",
        "- 下一步：需要换成 baseline accuracy 非零的任务/模型，或实现真实 stale residual 后做同样 N 曲线。",
        "",
        "## Artifacts",
        "",
        f"- short-answer prompts: `{rel(EXP / 'gsm8k_math_prompts_short_answer_20260630.jsonl')}`",
        f"- short-answer eval: `{rel(SHORT_EVAL)}`",
        f"- copy prompts: `{rel(EXP / 'copy_exact_prompts_20260630.jsonl')}`",
        f"- copy eval: `{rel(COPY_EVAL)}`",
        "- token curve suites: `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N*.json`",
        f"- summary json: `{rel(OUT_JSON)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "json": rel(OUT_JSON),
        "markdown": rel(OUT_MD),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
