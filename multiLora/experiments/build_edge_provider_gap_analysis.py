#!/usr/bin/env python3
"""Analyze the provider/RPC gap in the real edge request-rate bridge."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

BASE = EXP / "vllm_base_only_request_rate_qwen3_0p6b_warm_r4_b2_20260629.json"
LOCAL = EXP / "vllm_local_lora_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629.json"
EDGE = EXP / "vllm_edge_residual_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629.json"
TRACE = EXP / (
    "vllm_edge_residual_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629."
    "provider_trace.jsonl"
)
GROUPED = EXP / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"

OUT_JSON = EXP / "vllm_edge_provider_gap_analysis_20260629.json"
OUT_MD = EXP / "vllm_edge_provider_gap_analysis_20260629.md"

MODULES_PER_STEP = 4


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(q / 100.0 * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def summary(path: Path) -> dict[str, Any]:
    data = load_json(path)
    row = data["summary"]
    return {
        "source": str(path.relative_to(ROOT)),
        "status": data["status"],
        "requests": int(data["requests"]),
        "batch_size": int(data["batch_size"]),
        "warmup_batches": int(data.get("warmup_batches", 0)),
        "max_tokens": int(data["max_tokens"]),
        "p95_ttft_ms": float(row["p95_ttft_ms"]),
        "p95_tpot_ms": float(row["p95_tpot_ms"]),
        "throughput_req_s": float(row["throughput_req_s"]),
        "slo_attainment": float(row["slo_attainment"]),
    }


def grouped_anchor() -> dict[str, Any]:
    rows = load_json(GROUPED)["rows"]
    by_name = {row["name"]: row for row in rows}
    anchor = by_name["b8_grouped"]
    return {
        "source": str(GROUPED.relative_to(ROOT)),
        "name": anchor["name"],
        "batch": int(anchor["batch"]),
        "mean_roundtrip_ms": float(anchor["mean_roundtrip_ms"]),
        "p95_roundtrip_ms": float(anchor["p95_roundtrip_ms"]),
        "boundary": (
            "This is a Jetson CUDA grouped replay anchor, not a shape-identical "
            "production vLLM serving result."
        ),
    }


def aggregate_calls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rtts = [float(row.get("provider_roundtrip_ms", 0.0)) for row in rows]
    computes = [float(row.get("compute_ms", 0.0)) for row in rows]
    by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_layer[str(row["layer_name"])].append(row)

    layer_rows = []
    for layer_name, layer_calls in sorted(by_layer.items()):
        layer_rtts = [
            float(row.get("provider_roundtrip_ms", 0.0))
            for row in layer_calls
        ]
        layer_compute = [
            float(row.get("compute_ms", 0.0))
            for row in layer_calls
        ]
        layer_rows.append({
            "layer_name": layer_name,
            "calls": len(layer_calls),
            "sum_roundtrip_ms": sum(layer_rtts),
            "mean_roundtrip_ms": mean(layer_rtts),
            "p95_roundtrip_ms": pct(layer_rtts, 95),
            "sum_compute_ms": sum(layer_compute),
            "request_payload_bytes": sum(
                int(row.get("request_payload_bytes", 0))
                for row in layer_calls
            ),
            "response_payload_bytes": sum(
                int(row.get("response_payload_bytes", 0))
                for row in layer_calls
            ),
            "activation_payload_bytes": sum(
                int(row.get("activation_payload_bytes", 0))
                for row in layer_calls
            ),
            "delta_bytes": sum(
                int(row.get("delta_bytes", 0)) for row in layer_calls
            ),
            "wire_dtypes": sorted({
                str(row.get("request_wire_dtype", "unknown"))
                for row in layer_calls
            }),
        })

    steps = [
        rows[index:index + MODULES_PER_STEP]
        for index in range(0, len(rows), MODULES_PER_STEP)
    ]
    step_rows = []
    for step_index, step_calls in enumerate(steps):
        step_rtts = [
            float(row.get("provider_roundtrip_ms", 0.0))
            for row in step_calls
        ]
        step_rows.append({
            "step": step_index,
            "calls": len(step_calls),
            "sum_roundtrip_ms": sum(step_rtts),
            "max_roundtrip_ms": max(step_rtts) if step_rtts else 0.0,
            "compute_ms": sum(
                float(row.get("compute_ms", 0.0)) for row in step_calls
            ),
        })

    return {
        "calls": len(rows),
        "steps": len(step_rows),
        "sum_roundtrip_ms": sum(rtts),
        "mean_roundtrip_ms": mean(rtts) if rtts else 0.0,
        "p95_roundtrip_ms": pct(rtts, 95),
        "max_roundtrip_ms": max(rtts) if rtts else 0.0,
        "sum_compute_ms": sum(computes),
        "mean_compute_ms": mean(computes) if computes else 0.0,
        "p95_compute_ms": pct(computes, 95),
        "request_payload_bytes": sum(
            int(row.get("request_payload_bytes", 0)) for row in rows
        ),
        "response_payload_bytes": sum(
            int(row.get("response_payload_bytes", 0)) for row in rows
        ),
        "activation_payload_bytes": sum(
            int(row.get("activation_payload_bytes", 0)) for row in rows
        ),
        "delta_bytes": sum(int(row.get("delta_bytes", 0)) for row in rows),
        "by_layer": layer_rows,
        "by_step": step_rows,
    }


def aggregate_batches(step_rows: list[dict[str, Any]],
                      steps_per_batch: int) -> list[dict[str, Any]]:
    batches = []
    for index in range(0, len(step_rows), steps_per_batch):
        batch_steps = step_rows[index:index + steps_per_batch]
        batches.append({
            "batch": len(batches),
            "steps": len(batch_steps),
            "sum_roundtrip_ms": sum(
                float(step["sum_roundtrip_ms"]) for step in batch_steps
            ),
            "sum_compute_ms": sum(
                float(step["compute_ms"]) for step in batch_steps
            ),
            "max_step_roundtrip_ms": max(
                [float(step["sum_roundtrip_ms"]) for step in batch_steps],
                default=0.0,
            ),
        })
    return batches


def f2(value: float) -> str:
    return f"{value:.2f}"


def mib(value: int) -> str:
    return f"{value / (1024 * 1024):.3f}"


def main() -> None:
    base = summary(BASE)
    local = summary(LOCAL)
    edge = summary(EDGE)
    trace = load_jsonl(TRACE)
    warmup_rows = (
        edge["warmup_batches"] * (edge["max_tokens"] + 1) * MODULES_PER_STEP
    )
    formal = trace[warmup_rows:]
    all_rows = aggregate_calls(trace)
    formal_rows = aggregate_calls(formal)
    steps_per_batch = edge["max_tokens"] + 1
    formal_batches = aggregate_batches(
        formal_rows["by_step"],
        steps_per_batch=steps_per_batch,
    )
    max_formal_batch = max(
        formal_batches,
        key=lambda row: float(row["sum_roundtrip_ms"]),
    )
    anchor = grouped_anchor()

    edge_vs_local = edge["p95_ttft_ms"] - local["p95_ttft_ms"]
    provider_explains = (
        max_formal_batch["sum_roundtrip_ms"] / edge_vs_local
        if edge_vs_local > 0 else 0.0
    )

    projected_mean_provider = steps_per_batch * anchor["mean_roundtrip_ms"]
    projected_p95_provider = steps_per_batch * anchor["p95_roundtrip_ms"]
    projection = {
        "formal_steps": formal_rows["steps"],
        "formal_batches": len(formal_batches),
        "steps_per_batch": steps_per_batch,
        "current_formal_provider_roundtrip_sum_ms": formal_rows[
            "sum_roundtrip_ms"],
        "max_formal_batch_provider_roundtrip_ms": max_formal_batch[
            "sum_roundtrip_ms"],
        "grouped_anchor_mean_roundtrip_ms": anchor["mean_roundtrip_ms"],
        "grouped_anchor_p95_roundtrip_ms": anchor["p95_roundtrip_ms"],
        "projected_provider_time_mean_anchor_ms": projected_mean_provider,
        "projected_provider_time_p95_anchor_ms": projected_p95_provider,
        "projected_edge_p95_ttft_mean_anchor_ms": (
            local["p95_ttft_ms"] + projected_mean_provider
        ),
        "projected_edge_p95_ttft_p95_anchor_ms": (
            local["p95_ttft_ms"] + projected_p95_provider
        ),
        "boundary": (
            "A rough additive projection using local LoRA p95 TTFT plus grouped "
            "provider RTT anchors. It is a target estimate, not a measured "
            "production result."
        ),
    }

    result = {
        "date": "2026-06-29",
        "experiment": "vllm_edge_provider_gap_analysis",
        "sources": {
            "base": base["source"],
            "local": local["source"],
            "edge": edge["source"],
            "trace": str(TRACE.relative_to(ROOT)),
            "grouped_anchor": anchor["source"],
        },
        "mode_summary": {
            "base_only": base,
            "local_lora": local,
            "edge_residual": edge,
            "edge_vs_local_p95_ttft_delta_ms": edge_vs_local,
            "edge_vs_base_p95_ttft_delta_ms": (
                edge["p95_ttft_ms"] - base["p95_ttft_ms"]
            ),
        },
        "trace_accounting": {
            "total_rows": len(trace),
            "warmup_rows": warmup_rows,
            "formal_rows": len(formal),
            "modules_per_step": MODULES_PER_STEP,
            "steps_per_batch": steps_per_batch,
            "formal_batches": len(formal_batches),
        },
        "provider_trace_all": all_rows,
        "provider_trace_formal": formal_rows,
        "provider_trace_formal_batches": formal_batches,
        "grouped_anchor": anchor,
        "gap_attribution": {
            "edge_vs_local_p95_ttft_delta_ms": edge_vs_local,
            "formal_provider_roundtrip_sum_ms": formal_rows[
                "sum_roundtrip_ms"],
            "max_formal_batch_provider_roundtrip_ms": max_formal_batch[
                "sum_roundtrip_ms"],
            "formal_provider_compute_sum_ms": formal_rows["sum_compute_ms"],
            "max_formal_batch_provider_compute_sum_ms": max_formal_batch[
                "sum_compute_ms"],
            "provider_roundtrip_over_edge_local_gap": provider_explains,
            "provider_compute_over_provider_roundtrip": (
                max_formal_batch["sum_compute_ms"]
                / max_formal_batch["sum_roundtrip_ms"]
                if max_formal_batch["sum_roundtrip_ms"] > 0 else 0.0
            ),
        },
        "grouped_projection": projection,
        "takeaway": (
            "The current edge request-rate gap is dominated by serialized "
            "provider/RPC roundtrip time, not Jetson LoRA compute. Grouping the "
            "four per-step module calls is necessary, but the projection shows "
            "that a deeper serving-level batched/fused resident worker is still "
            "needed to reach the final cloud-comparable target."
        ),
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Edge Provider Gap Analysis",
        "",
        "## Why This Matters",
        "",
        (
            "这份分析把真实 edge request-rate bridge 的 3 秒级 p95 拆开，判断它到底是 "
            "Jetson LoRA compute 慢，还是当前 provider/RPC 同步路径太细。"
        ),
        "",
        "## Same-Harness Modes",
        "",
        "| mode | p95 TTFT | p95 TPOT | throughput | SLO |",
        "|---|---:|---:|---:|---:|",
        (
            f"| base_only | {f2(base['p95_ttft_ms'])} ms | "
            f"{f2(base['p95_tpot_ms'])} ms | "
            f"{f2(base['throughput_req_s'])} req/s | "
            f"{base['slo_attainment']:.3f} |"
        ),
        (
            f"| local_lora | {f2(local['p95_ttft_ms'])} ms | "
            f"{f2(local['p95_tpot_ms'])} ms | "
            f"{f2(local['throughput_req_s'])} req/s | "
            f"{local['slo_attainment']:.3f} |"
        ),
        (
            f"| edge_residual | {f2(edge['p95_ttft_ms'])} ms | "
            f"{f2(edge['p95_tpot_ms'])} ms | "
            f"{f2(edge['throughput_req_s'])} req/s | "
            f"{edge['slo_attainment']:.3f} |"
        ),
        "",
        "## Formal Provider Trace",
        "",
        (
            f"Total trace rows={len(trace)}；warmup rows={warmup_rows}；formal rows="
            f"{len(formal)}；formal batches={len(formal_batches)}；每个 batch "
            f"{steps_per_batch} 个 step，每步 {MODULES_PER_STEP} 个 module call。"
        ),
        "",
        "| metric | value |",
        "|---|---:|",
        (
            f"| edge - local p95 TTFT gap | "
            f"{f2(edge_vs_local)} ms |"
        ),
        (
            f"| formal provider roundtrip sum | "
            f"{f2(formal_rows['sum_roundtrip_ms'])} ms |"
        ),
        (
            f"| max formal batch provider RTT | "
            f"{f2(max_formal_batch['sum_roundtrip_ms'])} ms |"
        ),
        (
            f"| formal provider compute sum | "
            f"{f2(formal_rows['sum_compute_ms'])} ms |"
        ),
        (
            f"| max formal batch compute | "
            f"{f2(max_formal_batch['sum_compute_ms'])} ms |"
        ),
        (
            f"| max batch provider RTT / edge-local gap | "
            f"{provider_explains:.3f}x |"
        ),
        (
            "| provider compute / provider RTT | "
            f"{result['gap_attribution']['provider_compute_over_provider_roundtrip']:.4f} |"
        ),
        (
            f"| request payload | "
            f"{mib(formal_rows['request_payload_bytes'])} MiB |"
        ),
        (
            f"| response payload | "
            f"{mib(formal_rows['response_payload_bytes'])} MiB |"
        ),
        "",
        "## By Formal Batch",
        "",
        "| batch | steps | provider RTT | compute | max step RTT |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in formal_batches:
        lines.append(
            f"| {row['batch']} | {row['steps']} | "
            f"{f2(row['sum_roundtrip_ms'])} ms | "
            f"{f2(row['sum_compute_ms'])} ms | "
            f"{f2(row['max_step_roundtrip_ms'])} ms |"
        )
    lines.extend([
        "",
        "## By Module",
        "",
        "| module | calls | sum RTT | mean RTT | p95 RTT | compute | req MiB | resp MiB | dtype |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in formal_rows["by_layer"]:
        module = str(row["layer_name"]).split(".")[-1]
        lines.append(
            f"| {module} | {row['calls']} | "
            f"{f2(row['sum_roundtrip_ms'])} ms | "
            f"{f2(row['mean_roundtrip_ms'])} ms | "
            f"{f2(row['p95_roundtrip_ms'])} ms | "
            f"{f2(row['sum_compute_ms'])} ms | "
            f"{mib(row['request_payload_bytes'])} | "
            f"{mib(row['response_payload_bytes'])} | "
            f"{','.join(row['wire_dtypes'])} |"
        )

    lines.extend([
        "",
        "## Grouped/Fused Target Projection",
        "",
        (
            f"使用已有 Jetson CUDA grouped replay 的 b8 anchor：mean RTT="
            f"{f2(anchor['mean_roundtrip_ms'])} ms，p95 RTT="
            f"{f2(anchor['p95_roundtrip_ms'])} ms。若把每个 batch 的每个 decode/prefill "
            "step 中四个 module call 合成一次 grouped provider operation，则 p95 对应的"
            "慢 batch provider time 粗略投影为："
        ),
        "",
        "| projection | value |",
        "|---|---:|",
        (
            f"| current max-batch provider RTT | "
            f"{f2(projection['max_formal_batch_provider_roundtrip_ms'])} ms |"
        ),
        (
            f"| grouped provider time, mean anchor | "
            f"{f2(projection['projected_provider_time_mean_anchor_ms'])} ms |"
        ),
        (
            f"| grouped provider time, p95 anchor | "
            f"{f2(projection['projected_provider_time_p95_anchor_ms'])} ms |"
        ),
        (
            f"| projected edge p95 TTFT, mean anchor | "
            f"{f2(projection['projected_edge_p95_ttft_mean_anchor_ms'])} ms |"
        ),
        (
            f"| projected edge p95 TTFT, p95 anchor | "
            f"{f2(projection['projected_edge_p95_ttft_p95_anchor_ms'])} ms |"
        ),
        "",
        "## Reading",
        "",
        (
            "当前 3 秒级 edge p95 主要由 provider/RPC roundtrip 解释；正式阶段"
            f"最慢 batch 的 provider RTT 为 {f2(max_formal_batch['sum_roundtrip_ms'])} ms，"
            f"compute 只有 {f2(max_formal_batch['sum_compute_ms'])} ms。"
        ),
        (
            "这说明下一步不能继续只优化 Jetson GEMM，而要减少串行 provider 同步点："
            "grouped provider、serving-level batching、fused resident worker 或把 grouped "
            "cost anchor 接入 weak-scenario scheduler。"
        ),
        (
            "同时，grouped 投影仍未达到最终 100-200 ms 级目标，因此 grouped 是必要但不充分；"
            "最终还需要更深的 serving-level overlap/cache/batch 调度。"
        ),
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "formal_provider_roundtrip_sum_ms": formal_rows["sum_roundtrip_ms"],
        "max_formal_batch_provider_roundtrip_ms": max_formal_batch[
            "sum_roundtrip_ms"],
        "edge_vs_local_p95_delta_ms": edge_vs_local,
        "projected_edge_p95_mean_anchor_ms": projection[
            "projected_edge_p95_ttft_mean_anchor_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
