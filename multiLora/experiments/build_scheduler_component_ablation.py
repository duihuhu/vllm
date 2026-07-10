#!/usr/bin/env python3
"""Build component-level evidence for the final scheduler objective."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
HOTCOLD = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
REALBLOCK = EXP / "trace_level_real_block_cost_scheduler_summary_20260628.json"
CUDA_SCHED = EXP / "trace_level_cuda_cost_scheduler_summary_20260626.json"
CACHE_B1 = EXP / "workload_cache_scheduler_sweep_512mb_batch1_20260626.json"
CACHE_B4 = EXP / "workload_cache_scheduler_sweep_512mb_batch4_20260626.json"
GROUPED = EXP / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
OUT_JSON = EXP / "scheduler_component_ablation_20260629.json"
OUT_MD = EXP / "scheduler_component_ablation_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def row_by(rows: list[dict[str, Any]], key: str, value: Any) -> dict[str, Any]:
    for row in rows:
        if row.get(key) == value:
            return row
    raise KeyError(f"{key}={value}")


def cache_row(data: dict[str, Any], *, policy: str,
              cache_slots: int) -> dict[str, Any]:
    for row in data["rows"]:
        if row["policy"] == policy and int(row["cache_slots"]) == cache_slots:
            return row
    raise KeyError(f"{policy=} {cache_slots=}")


def pct_delta(after: float, before: float) -> float:
    return (after - before) / before * 100.0


def f2(value: float) -> str:
    return f"{value:.2f}"


def f3(value: float) -> str:
    return f"{value:.3f}"


def mib(value: float) -> str:
    return f"{value / 1024 / 1024:.2f} MiB"


def component_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| component | evidence | before | after | main effect | boundary |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['component']} | {row['evidence']} | "
            f"{row['before']} | {row['after']} | "
            f"{row['main_effect']} | {row['boundary']} |"
        )
    return lines


def main() -> None:
    hotcold = load(HOTCOLD)
    realblock = load(REALBLOCK)
    cuda_sched = load(CUDA_SCHED)
    cache_b1 = load(CACHE_B1)
    cache_b4 = load(CACHE_B4)
    grouped = load(GROUPED)

    hot = row_by(hotcold["rows"], "mode_key", "hot")
    cloud_limited = row_by(hotcold["rows"], "mode_key", "cache_limited")
    edge_limited = row_by(hotcold["rows"], "mode_key", "edge_limited")
    edge_prefetch = row_by(hotcold["rows"], "mode_key", "edge_prefetch")

    full_int8 = row_by(realblock["rows"], "policy", "realblock_full_int8_b36")
    partial_int8 = row_by(
        realblock["rows"], "policy", "realblock_partial_int8_k8_b12")

    dyn_int8 = row_by(cuda_sched["rows"], "policy", "ours_dynamic_int8wire_cuda")
    dyn_mixed = row_by(
        cuda_sched["rows"], "policy", "ours_dynamic_mixedwire_cuda")

    no_cache_b1 = cache_row(cache_b1, policy="no_cache", cache_slots=8)
    prefetch_b1 = cache_row(
        cache_b1, policy="static_hot_prefetch", cache_slots=8)
    prefetch_b4 = cache_row(
        cache_b4, policy="static_hot_prefetch", cache_slots=8)

    b8_naive = row_by(grouped["rows"], "name", "b8_naive")
    b8_grouped = row_by(grouped["rows"], "name", "b8_grouped")
    b16_naive = row_by(grouped["rows"], "name", "b16_naive")
    b16_grouped = row_by(grouped["rows"], "name", "b16_grouped")

    components = [
        {
            "component": "partial placement",
            "evidence": "real-block trace proxy",
            "before": (
                f"full INT8 remote p95 {f2(full_int8['p95_ttft_ms'])} ms, "
                f"wire {mib(full_int8['mean_wire_bytes'])}"
            ),
            "after": (
                f"partial INT8 k8 p95 {f2(partial_int8['p95_ttft_ms'])} ms, "
                f"wire {mib(partial_int8['mean_wire_bytes'])}"
            ),
            "main_effect": (
                f"p95 {f2(partial_int8['p95_ttft_ms'] - full_int8['p95_ttft_ms'])} ms; "
                f"wire {pct_delta(partial_int8['mean_wire_bytes'], full_int8['mean_wire_bytes']):.1f}%"
            ),
            "boundary": "Trace-level real-adapter block cost; not full serving.",
            "raw": {
                "before_p95_ttft_ms": full_int8["p95_ttft_ms"],
                "after_p95_ttft_ms": partial_int8["p95_ttft_ms"],
                "before_wire_bytes": full_int8["mean_wire_bytes"],
                "after_wire_bytes": partial_int8["mean_wire_bytes"],
                "quality_before": full_int8["mean_quality_retention"],
                "quality_after": partial_int8["mean_quality_retention"],
            },
        },
        {
            "component": "mixed precision policy",
            "evidence": "CUDA-cost scheduler proxy",
            "before": (
                f"dynamic INT8-wire p95 {f2(dyn_int8['p95_ttft_ms'])} ms, "
                f"bytes {mib(dyn_int8['mean_activation_bytes'])}"
            ),
            "after": (
                f"dynamic mixed-wire p95 {f2(dyn_mixed['p95_ttft_ms'])} ms, "
                f"bytes {mib(dyn_mixed['mean_activation_bytes'])}"
            ),
            "main_effect": (
                f"bytes {pct_delta(dyn_mixed['mean_activation_bytes'], dyn_int8['mean_activation_bytes']):.1f}%; "
                f"mean TTFT {f2(dyn_mixed['mean_ttft_ms'] - dyn_int8['mean_ttft_ms'])} ms"
            ),
            "boundary": (
                "Mixed lowers bytes but naive segment execution does not improve "
                "SLO by itself; it needs grouped/fused backend."
            ),
            "raw": {
                "before_p95_ttft_ms": dyn_int8["p95_ttft_ms"],
                "after_p95_ttft_ms": dyn_mixed["p95_ttft_ms"],
                "before_bytes": dyn_int8["mean_activation_bytes"],
                "after_bytes": dyn_mixed["mean_activation_bytes"],
                "before_slo": dyn_int8["slo_ttft_attainment"],
                "after_slo": dyn_mixed["slo_ttft_attainment"],
            },
        },
        {
            "component": "edge adapter cache",
            "evidence": "workload cache scheduler proxy",
            "before": (
                f"no cache p95 {f2(no_cache_b1['p95_ttft_ms'])} ms, "
                f"hit {f3(no_cache_b1['hit_rate'])}"
            ),
            "after": (
                f"hot prefetch p95 {f2(prefetch_b1['p95_ttft_ms'])} ms, "
                f"hit {f3(prefetch_b1['hit_rate'])}"
            ),
            "main_effect": (
                f"p95 {f2(prefetch_b1['p95_ttft_ms'] - no_cache_b1['p95_ttft_ms'])} ms; "
                f"SLO {f3(no_cache_b1['slo_ttft_attainment'])}->{f3(prefetch_b1['slo_ttft_attainment'])}"
            ),
            "boundary": (
                "Proxy uses 1000 adapters and 512 MB synthetic adapter load; "
                "used only to isolate cache effect."
            ),
            "raw": {
                "before_p95_ttft_ms": no_cache_b1["p95_ttft_ms"],
                "after_p95_ttft_ms": prefetch_b1["p95_ttft_ms"],
                "before_hit_rate": no_cache_b1["hit_rate"],
                "after_hit_rate": prefetch_b1["hit_rate"],
            },
        },
        {
            "component": "batch scheduler",
            "evidence": "workload cache scheduler proxy",
            "before": (
                f"batch1 hot prefetch p95 {f2(prefetch_b1['p95_ttft_ms'])} ms"
            ),
            "after": (
                f"batch4 hot prefetch p95 {f2(prefetch_b4['p95_ttft_ms'])} ms"
            ),
            "main_effect": (
                f"p95 {f2(prefetch_b4['p95_ttft_ms'] - prefetch_b1['p95_ttft_ms'])} ms; "
                f"SLO {f3(prefetch_b1['slo_ttft_attainment'])}->{f3(prefetch_b4['slo_ttft_attainment'])}"
            ),
            "boundary": "Proxy isolates queue/batch effect, not vLLM serving.",
            "raw": {
                "before_p95_ttft_ms": prefetch_b1["p95_ttft_ms"],
                "after_p95_ttft_ms": prefetch_b4["p95_ttft_ms"],
                "before_slo": prefetch_b1["slo_ttft_attainment"],
                "after_slo": prefetch_b4["slo_ttft_attainment"],
            },
        },
        {
            "component": "grouped/fused mixed execution",
            "evidence": "Jetson CUDA replay",
            "before": (
                f"b8 naive mixed RTT {f2(b8_naive['mean_roundtrip_ms'])} ms "
                f"(p95 {f2(b8_naive['p95_roundtrip_ms'])})"
            ),
            "after": (
                f"b8 grouped mixed RTT {f2(b8_grouped['mean_roundtrip_ms'])} ms "
                f"(p95 {f2(b8_grouped['p95_roundtrip_ms'])})"
            ),
            "main_effect": (
                f"mean RTT {f2(b8_grouped['mean_roundtrip_ms'] - b8_naive['mean_roundtrip_ms'])} ms; "
                f"p95 {f2(b8_grouped['p95_roundtrip_ms'] - b8_naive['p95_roundtrip_ms'])} ms"
            ),
            "boundary": (
                "Persistent CUDA replay; proves backend target, not full online "
                "serving with all layers."
            ),
            "raw": {
                "b8_naive_mean_rtt_ms": b8_naive["mean_roundtrip_ms"],
                "b8_grouped_mean_rtt_ms": b8_grouped["mean_roundtrip_ms"],
                "b8_naive_p95_rtt_ms": b8_naive["p95_roundtrip_ms"],
                "b8_grouped_p95_rtt_ms": b8_grouped["p95_roundtrip_ms"],
                "b16_naive_mean_rtt_ms": b16_naive["mean_roundtrip_ms"],
                "b16_grouped_mean_rtt_ms": b16_grouped["mean_roundtrip_ms"],
            },
        },
        {
            "component": "edge prefetch vs limited edge cache",
            "evidence": "A100 hot/cold real serving + cost-anchored edge",
            "before": (
                f"edge limited p95 {f2(edge_limited['p95_ttft_ms'])} ms, "
                f"edge mem {f2(edge_limited['estimated_edge_adapter_memory_gib'])} GiB"
            ),
            "after": (
                f"edge prefetch p95 {f2(edge_prefetch['p95_ttft_ms'])} ms, "
                f"edge mem {f2(edge_prefetch['estimated_edge_adapter_memory_gib'])} GiB"
            ),
            "main_effect": (
                f"p95 {f2(edge_prefetch['p95_ttft_ms'] - edge_limited['p95_ttft_ms'])} ms; "
                "prefetch trades edge memory for lower tail"
            ),
            "boundary": hotcold["caveat"],
            "raw": {
                "edge_limited_p95_ttft_ms": edge_limited["p95_ttft_ms"],
                "edge_prefetch_p95_ttft_ms": edge_prefetch["p95_ttft_ms"],
                "edge_limited_memory_gib": edge_limited[
                    "estimated_edge_adapter_memory_gib"],
                "edge_prefetch_memory_gib": edge_prefetch[
                    "estimated_edge_adapter_memory_gib"],
            },
        },
    ]

    deployment = {
        "scenario": "A100 hot/cold, R10",
        "all_cloud_hot": hot,
        "all_cloud_cache_limited": cloud_limited,
        "ours_edge_limited": edge_limited,
        "ours_edge_prefetch": edge_prefetch,
        "deltas_vs_cache_limited": {
            "edge_limited_p95_ms": (
                edge_limited["p95_ttft_ms"] - cloud_limited["p95_ttft_ms"]
            ),
            "edge_prefetch_p95_ms": (
                edge_prefetch["p95_ttft_ms"] - cloud_limited["p95_ttft_ms"]
            ),
            "edge_limited_slo": (
                edge_limited["slo_attainment"] - cloud_limited["slo_attainment"]
            ),
            "edge_prefetch_slo": (
                edge_prefetch["slo_attainment"] - cloud_limited["slo_attainment"]
            ),
        },
    }

    result = {
        "date": "2026-06-29",
        "experiment": "scheduler_component_ablation",
        "objective": (
            "Show why partial/mixed/cache/batch scheduling is needed to approach "
            "or exceed all-cloud under cloud-weakness scenarios."
        ),
        "sources": {
            "hotcold_edge_cache": str(HOTCOLD.relative_to(ROOT)),
            "realblock_cost": str(REALBLOCK.relative_to(ROOT)),
            "cuda_scheduler": str(CUDA_SCHED.relative_to(ROOT)),
            "cache_batch1": str(CACHE_B1.relative_to(ROOT)),
            "cache_batch4": str(CACHE_B4.relative_to(ROOT)),
            "grouped_mixed_replay": str(GROUPED.relative_to(ROOT)),
        },
        "deployment": deployment,
        "components": components,
        "takeaway": (
            "No single knob proves the final goal alone. Partial placement removes "
            "full-adapter remote cost, mixed precision supplies a quality/bytes "
            "choice, cache/prefetch removes adapter-load tail, and batch/grouped "
            "execution reduces queue and RPC tail. The combined A100 hot/cold "
            "cost-anchored deployment beats cache-limited all-cloud on p95/SLO/"
            "privacy, but production real-residual request-rate serving remains "
            "the final missing proof."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Scheduler Component Ablation (2026-06-29)",
        "",
        "## Purpose",
        "",
        (
            "这份表专门回答：为什么最终系统需要 partial/mixed/cache/batch "
            "scheduler，而不是只把 LoRA 放到 Jetson。它把不同证据源分开标注，"
            "用于支撑机制设计，不把 proxy 误写成 production proof。"
        ),
        "",
        "## Deployment Anchor",
        "",
        "| scenario | cloud cache-limited p95 | ours edge-limited p95 | ours edge-prefetch p95 | SLO cloud-limited/edge-limited/prefetch | privacy cloud/ours |",
        "|---|---:|---:|---:|---|---|",
        (
            f"| A100 hot/cold R10 | {f2(cloud_limited['p95_ttft_ms'])} ms | "
            f"{f2(edge_limited['p95_ttft_ms'])} ms | "
            f"{f2(edge_prefetch['p95_ttft_ms'])} ms | "
            f"{f3(cloud_limited['slo_attainment'])}/"
            f"{f3(edge_limited['slo_attainment'])}/"
            f"{f3(edge_prefetch['slo_attainment'])} | "
            f"{cloud_limited['privacy_exposure']:.1f}/"
            f"{edge_limited['privacy_exposure']:.1f} |"
        ),
        "",
        "## Component Evidence",
        "",
        *component_table(components),
        "",
        "## Reading",
        "",
        "- `partial placement` 是避免 full adapter remote residual 的第一步；full INT8 remote 在 trace proxy 中 p95 达到秒级。",
        "- `mixed precision` 本身主要提供 quality/bytes tradeoff；如果 backend 仍是 naive segment execution，它不会自动改善 SLO。",
        "- `cache/prefetch` 直接攻击 cloud/edge adapter load tail，是多 adapter 场景中最关键的系统状态。",
        "- `batch/grouped execution` 降低 queue、RPC 和 segment overhead，是让 mixed precision 真正变成性能收益的实现条件。",
        "- 当前 deployment anchor 已经说明 cost-anchored ours 能超过 cache-limited all-cloud；剩余证明是 production real-residual request-rate serving。",
        "",
        "## Takeaway",
        "",
        result["takeaway"],
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "components": len(components),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
