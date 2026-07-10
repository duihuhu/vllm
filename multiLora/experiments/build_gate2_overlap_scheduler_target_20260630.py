#!/usr/bin/env python3
"""Build the Gate 2 serving-overlap target from the measured network floor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

NETWORK_FLOOR = EXP / "gate1_network_floor_summary_20260630.json"
SENSITIVITY = EXP / "residual_gate_sensitivity_20260630.json"
E2E_BUDGET = EXP / "e2e_residual_budget_a50a100_20260630.json"
COALESCED = EXP / "coalesced_overlap_target_20260630.json"

OUT_JSON = EXP / "gate2_overlap_scheduler_target_20260630.json"
OUT_MD = EXP / "gate2_overlap_scheduler_target_20260630.md"

TARGETS_MS = [40.0, 20.0, 10.0]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def required_overlap(anchor_ms: float, target_ms: float) -> dict[str, float]:
    hidden_ms = max(0.0, anchor_ms - target_ms)
    hidden_fraction = hidden_ms / anchor_ms if anchor_ms > 0.0 else 0.0
    return {
        "target_effective_residual_ms": target_ms,
        "required_hidden_ms": hidden_ms,
        "required_hidden_fraction": hidden_fraction,
        "visible_fraction": 1.0 - hidden_fraction,
    }


def gate_projection(
    sensitivity: dict[str, Any],
    target_ms: float,
) -> dict[str, Any] | None:
    for row in sensitivity["sensitivity"]:
        if abs(float(row["residual_ms"]) - target_ms) < 1e-6:
            return row
    return None


def main() -> None:
    network = load(NETWORK_FLOOR)
    sensitivity = load(SENSITIVITY)
    e2e_budget = load(E2E_BUDGET)
    coalesced = load(COALESCED)

    provider_p95_ms = float(network["qkv_smoke"]["p95_residual_ms"])
    provider_mean_ms = float(network["qkv_smoke"]["mean_residual_ms"])
    ping_avg_ms = float(network["netmaker_ping_ms"]["avg_ms"])
    compute_mean_ms = float(network["qkv_smoke"]["mean_compute_ms"])

    target_rows = []
    for target_ms in TARGETS_MS:
        row = required_overlap(provider_p95_ms, target_ms)
        projection = gate_projection(sensitivity, target_ms)
        row.update({
            "gate_projection": projection,
            "required_prefetch_lead_ms": row["required_hidden_ms"],
        })
        target_rows.append(row)

    coalesced_rows = [
        row for row in coalesced["required_overlap_rows"]
        if row["target_ms"] in {20.0, 10.0}
        and row["anchor"] in {"b8_grouped_mean", "b16_grouped_p95"}
    ]

    scheduler_design = {
        "critical_path_model": (
            "visible_wait_ms = max(0, provider_ready_ms - need_time_ms). "
            "The raw provider round trip can remain about 57 ms as long as the "
            "scheduler starts it early enough."
        ),
        "request_queue_prefetch": (
            "Start provider work when the request enters the serving queue or "
            "when an adapter/cache decision is known, not when the layer blocks."
        ),
        "decode_overlap": (
            "For decode, issue the next provider residual while the current "
            "token step, cloud GEMM, or other batched requests are running."
        ),
        "batch_coalescing": (
            "Group compatible provider calls by adapter, module, precision, and "
            "shape so a batch scheduler hides network RTT behind useful work."
        ),
        "future_cache": (
            "Keep per-request/provider futures keyed by adapter/module/token "
            "step; if the future is ready, residual wait is zero, otherwise wait "
            "only for the remaining tail."
        ),
    }

    validation_fields = [
        "provider_start_ms",
        "provider_ready_ms",
        "need_time_ms",
        "provider_wait_ms",
        "provider_raw_roundtrip_ms",
        "provider_hidden_ms",
        "provider_hidden_fraction",
        "provider_batch_size",
        "adapter_id",
        "module_name",
        "token_index",
    ]

    result = {
        "date": "2026-06-30",
        "experiment": "gate2_overlap_scheduler_target",
        "source_provider": {
            "p95_residual_ms": provider_p95_ms,
            "mean_residual_ms": provider_mean_ms,
            "ping_avg_ms": ping_avg_ms,
            "compute_mean_ms": compute_mean_ms,
            "conclusion": network["conclusion"],
        },
        "targets": target_rows,
        "e2e_budget_context": {
            "mean_budget_e2e_cache_ms": e2e_budget["combined"][
                "mean_budget_e2e_cache_ms"
            ],
            "p10_budget_e2e_cache_ms": e2e_budget["combined"][
                "p10_budget_e2e_cache_ms"
            ],
            "mean_budget_tpot_cache_ms": e2e_budget["combined"][
                "mean_budget_tpot_cache_ms"
            ],
        },
        "coalesced_context": coalesced_rows,
        "scheduler_design": scheduler_design,
        "validation": {
            "gate2_pass_condition": "p95(provider_wait_ms) <= 20 ms",
            "tpot_start_condition": "p95(provider_wait_ms) <= 10 ms",
            "required_trace_fields": validation_fields,
            "benchmark_entry": (
                "multi_adapter_request_rate_benchmark.py now supports "
                "--edge-overlap-ttft-lead-ms and --edge-overlap-tpot-lead-ms "
                "so raw provider residual and visible residual can be logged "
                "separately."
            ),
        },
        "interpretation": [
            (
                "The measured 57.71 ms qkv p95 is network-floor dominated, so "
                "kernel optimization alone cannot prove the 40 ms gate on the "
                "current 100.119.* path."
            ),
            (
                "Gate 2 should target effective residual <=20 ms. With the "
                "measured 57.71 ms provider p95, that means hiding 37.71 ms, "
                "or 65.3% of the provider latency."
            ),
            (
                "A TPOT-start target of 10 ms needs hiding 47.71 ms, or 82.7%. "
                "This is an aggressive scheduler target and still needs measured "
                "TPOT/e2e validation."
            ),
        ],
        "sources": [
            rel(NETWORK_FLOOR),
            rel(SENSITIVITY),
            rel(E2E_BUDGET),
            rel(COALESCED),
            rel(EXP / "multi_adapter_request_rate_benchmark.py"),
        ],
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Gate 2 Serving Overlap / Batch Scheduler Target（2026-06-30）",
        "",
        "## 结论",
        "",
        (
            "当前真实 qkv provider p95 residual 是 "
            f"{f2(provider_p95_ms)} ms，几乎等于 5090->Jetson overlay ping "
            f"{f2(ping_avg_ms)} ms；compute mean 只有 {f2(compute_mean_ms)} ms。"
            "因此这 57 ms 不能主要靠 CUDA kernel 继续压，而要靠 serving "
            "overlap/batch scheduler 把它从 critical path 里隐藏掉。"
        ),
        "",
        "## 需要隐藏多少",
        "",
        "| effective residual target | need hidden | hidden fraction | visible fraction | projected e2e wins | projected TPOT wins |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in target_rows:
        projection = row["gate_projection"] or {}
        comparisons = projection.get("comparisons", 48)
        lines.append(
            f"| {f2(row['target_effective_residual_ms'])} ms | "
            f"{f2(row['required_hidden_ms'])} ms | "
            f"{row['required_hidden_fraction'] * 100:.1f}% | "
            f"{row['visible_fraction'] * 100:.1f}% | "
            f"{projection.get('e2e_wins_vs_cache', '-')}/{comparisons} | "
            f"{projection.get('tpot_wins_vs_cache', '-')}/{comparisons} |"
        )
    lines.extend([
        "",
        "## Scheduler 设计",
        "",
        (
            "核心模型是：`visible_wait_ms = max(0, provider_ready_ms - "
            "need_time_ms)`。也就是说，provider 原始 RTT 可以仍然是 57 ms，"
            "只要它在 request queue、prefill、前一 token decode 或其他 request "
            "batch 执行期间提前完成，真正进入 TTFT/TPOT 的就只有剩余等待。"
        ),
        "",
        "- request 进入 serving queue 或 adapter/cache decision 可用时就异步发 provider prefetch。",
        "- decode 阶段提前发下一 token/layer/module 的 residual future，而不是等 layer 阻塞时才发。",
        "- 按 `(adapter, module, precision, shape)` 合并 compatible provider calls。",
        "- 对每个 request/provider call 维护 future cache；ready 时可见等待为 0，未 ready 时只等尾巴。",
        "",
        "## 验收字段",
        "",
        "后续 measured overlap trace 至少要记录：",
        "",
    ])
    lines.extend(f"- `{field}`" for field in validation_fields)
    lines.extend([
        "",
        "Gate 2 pass condition：`p95(provider_wait_ms) <= 20 ms`。",
        "",
        (
            "`multi_adapter_request_rate_benchmark.py` 已新增 "
            "`--edge-overlap-ttft-lead-ms` / `--edge-overlap-tpot-lead-ms`，"
            "用于在实验层把 raw provider residual 与 visible residual wait 分开记录。"
        ),
        "",
        "## 与旧 grouped/coalesced 目标的关系",
        "",
        "| anchor | raw RTT | target | required hidden |",
        "|---|---:|---:|---:|",
    ])
    for row in coalesced_rows:
        lines.append(
            f"| {row['anchor']} | {f2(row['anchor_ms'])} ms | "
            f"{f2(row['target_ms'])} ms | "
            f"{float(row['required_hidden_fraction']) * 100:.1f}% |"
        )
    lines.extend([
        "",
        "## Sources",
        "",
    ])
    lines.extend(f"- `{source}`" for source in result["sources"])
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "provider_p95_ms": provider_p95_ms,
        "gate2_hidden_fraction": target_rows[1]["required_hidden_fraction"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
