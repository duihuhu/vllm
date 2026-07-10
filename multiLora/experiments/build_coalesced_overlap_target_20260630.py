#!/usr/bin/env python3
"""Build overlap targets from grouped/coalesced residual evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

GROUPED = EXP / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
DIRECT = EXP / "p0_stable_grouped_direct_encode_summary_20260626.json"
SENSITIVITY = EXP / "residual_gate_sensitivity_20260630.json"
PROJECTION = EXP / "coalesced_rpc_projection_20260629.json"
PROXY = EXP / "remote_lora_coalesced_proxy_probe_summary_20260629.json"
CXX = EXP / "remote_lora_cxx_coalesced_worker_probe_summary_20260629.json"

OUT_JSON = EXP / "coalesced_overlap_target_20260630.json"
OUT_MD = EXP / "coalesced_overlap_target_20260630.md"

TARGET_GATES_MS = [40.0, 20.0, 10.0]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("name") or row.get("case")): row for row in rows}


def fmt(value: float) -> str:
    return f"{value:.2f}"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def required_hidden(anchor_ms: float, target_ms: float) -> float:
    if anchor_ms <= 0:
        return 0.0
    return max(0.0, 1.0 - target_ms / anchor_ms)


def target_rows(anchors: dict[str, float]) -> list[dict[str, Any]]:
    rows = []
    for anchor_name, anchor_ms in anchors.items():
        for gate_ms in TARGET_GATES_MS:
            rows.append({
                "anchor": anchor_name,
                "anchor_ms": anchor_ms,
                "target_ms": gate_ms,
                "required_hidden_fraction": required_hidden(
                    anchor_ms, gate_ms),
                "visible_fraction": min(1.0, gate_ms / anchor_ms)
                if anchor_ms > 0 else 0.0,
            })
    return rows


def main() -> None:
    grouped = load(GROUPED)
    direct = load(DIRECT)
    sensitivity = load(SENSITIVITY)
    projection = load(PROJECTION)
    proxy = load(PROXY)
    cxx = load(CXX)

    grouped_rows = by_name(grouped["rows"])
    direct_rows = by_name(direct["rows"])
    current_residual_ms = float(sensitivity["current_residual_ms"])

    anchors = {
        "current_optimized_residual": current_residual_ms,
        "b8_grouped_mean": float(grouped_rows["b8_grouped"][
            "mean_roundtrip_ms"]),
        "b8_grouped_p95": float(grouped_rows["b8_grouped"][
            "p95_roundtrip_ms"]),
        "b16_grouped_mean": float(grouped_rows["b16_grouped"][
            "mean_roundtrip_ms"]),
        "b16_grouped_p95": float(grouped_rows["b16_grouped"][
            "p95_roundtrip_ms"]),
        "b8_direct_stable_p95": float(direct_rows["b8_direct_encode"][
            "p95_rtt_ms"]),
    }
    rows = target_rows(anchors)

    negative_rows = [
        {
            "method": "python_coalesced_proxy",
            "rows": row["rows"],
            "speedup": row["speedup"],
            "mean_wall_direct_ms": row["direct_mean_wall_ms"],
            "mean_wall_coalesced_ms": row["proxy_mean_wall_ms"],
        }
        for row in proxy["rows"]
    ] + [
        {
            "method": "cxx_coalesced_worker",
            "rows": row["rows"],
            "speedup": row["speedup"],
            "mean_wall_direct_ms": row["direct_mean_wall_ms"],
            "mean_wall_coalesced_ms": row["cxx_mean_wall_ms"],
        }
        for row in cxx["rows"]
    ] + [
        {
            "method": "cxx_coalesced_buffer_pool",
            "rows": row["rows"],
            "speedup": row["speedup"],
            "mean_wall_direct_ms": row["direct_mean_wall_ms"],
            "mean_wall_coalesced_ms": row["cxx_mean_wall_ms"],
        }
        for row in cxx["buffer_pool_rows"]
    ]

    result = {
        "date": "2026-06-30",
        "experiment": "coalesced_overlap_target",
        "sources": [
            str(GROUPED.relative_to(ROOT)),
            str(DIRECT.relative_to(ROOT)),
            str(SENSITIVITY.relative_to(ROOT)),
            str(PROJECTION.relative_to(ROOT)),
            str(PROXY.relative_to(ROOT)),
            str(CXX.relative_to(ROOT)),
        ],
        "method": (
            "Compute the hidden fraction required for measured grouped RTT "
            "anchors to appear as 40/20/10 ms effective residual. Also records "
            "negative evidence showing that Python proxy coalescing and simple "
            "C++ sequential coalescing do not improve mean wall time."
        ),
        "anchors_ms": anchors,
        "required_overlap_rows": rows,
        "negative_coalescing_evidence": negative_rows,
        "projection_context": {
            "roundtrip_count_reduction": projection["call_structure"][
                "roundtrip_count_reduction"],
            "current_edge_mean_generate_ms": projection["generate_summary"][
                "current_edge"]["mean_ms"],
            "projected_b8_grouped_mean_generate_ms": projection[
                "generate_summary"][
                    "projected_coalesced_b8_grouped_mean_anchor"][
                        "mean_ms"],
            "projected_b8_grouped_p95_generate_ms": projection[
                "generate_summary"][
                    "projected_coalesced_b8_grouped_p95_anchor"]["mean_ms"],
        },
        "interpretation": [
            "Grouped CUDA compute alone leaves RTT anchors at 65-131 ms, so "
            "it must be paired with overlap/hiding to reach the 20-40 ms e2e "
            "gate.",
            "Simple external-frame coalescing is already tested and negative; "
            "the next path should be fused/co-scheduled resident execution or "
            "serving-level overlap/batch scheduling.",
            "A 10 ms TPOT-start target requires roughly 85%-92% hiding for "
            "the current grouped RTT anchors, and still does not prove full "
            "TPOT wins without a real serving run.",
        ],
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Coalesced/Overlap Target（2026-06-30）",
        "",
        "这张表把 grouped/coalesced provider 之后还需要多少 overlap/hiding "
        "量化出来。它回答：已有 grouped RTT anchor 要变成 40/20/10 ms "
        "effective residual，需要隐藏多少比例。",
        "",
        "## Required Hiding",
        "",
        "| anchor | measured RTT | target residual | required hidden | visible fraction |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['anchor']} | {fmt(row['anchor_ms'])} ms | "
            f"{fmt(row['target_ms'])} ms | "
            f"{pct(row['required_hidden_fraction'])} | "
            f"{pct(row['visible_fraction'])} |"
        )

    lines.extend([
        "",
        "## Negative Coalescing Evidence",
        "",
        "| method | rows | direct mean | coalesced mean | speedup |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in negative_rows:
        lines.append(
            f"| {row['method']} | {row['rows']} | "
            f"{fmt(row['mean_wall_direct_ms'])} ms | "
            f"{fmt(row['mean_wall_coalesced_ms'])} ms | "
            f"{row['speedup']:.3f}x |"
        )

    context = result["projection_context"]
    lines.extend([
        "",
        "## Projection Context",
        "",
        "| item | value |",
        "|---|---:|",
        f"| roundtrip count reduction target | "
        f"{context['roundtrip_count_reduction']:.1f}x |",
        f"| current edge repeated-generate mean | "
        f"{fmt(context['current_edge_mean_generate_ms'])} ms |",
        f"| projected b8 grouped mean generate | "
        f"{fmt(context['projected_b8_grouped_mean_generate_ms'])} ms |",
        f"| projected b8 grouped p95-anchor generate | "
        f"{fmt(context['projected_b8_grouped_p95_generate_ms'])} ms |",
        "",
        "## 读法",
        "",
        "- 只把外部 frame 合并不够：Python proxy、C++ coalesced worker、"
        "buffer-pool variant 的 speedup 都小于 1。",
        "- b8 grouped mean 71.45 ms 要进 40 ms，需要隐藏 44.0%；要进 "
        "20 ms，需要隐藏 72.0%；要进 10 ms，需要隐藏 86.0%。",
        "- b16 grouped p95 131.26 ms 要进 20 ms，需要隐藏 84.8%；"
        "要进 10 ms，需要隐藏 92.4%。",
        "- 因此下一步不是重复普通 coalescing，而是 fused/co-scheduled "
        "resident worker，或者在 serving scheduler 中把 provider latency "
        "overlap 到 decode/queue 中。",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "anchors": anchors,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
