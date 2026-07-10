#!/usr/bin/env python3
"""Build hot/cold proof using production-targeted 8016 provider RTT anchors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
EDGE_CACHE = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
PROD_ANCHOR = EXP / "production_targeted_8016_weak_scenario_anchor_20260630.json"
OUT_JSON = EXP / "hotcold_production_targeted_8016_anchor_20260630.json"
OUT_MD = EXP / "hotcold_production_targeted_8016_anchor_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode_key"]): row for row in rows}


def shifted_row(
    *,
    source: dict[str, Any],
    mode_key: str,
    mode: str,
    old_residual_ms: float,
    new_residual_ms: float,
    residual_source: str,
) -> dict[str, Any]:
    delta = new_residual_ms - old_residual_ms
    row = dict(source)
    row.update({
        "mode": mode,
        "mode_key": mode_key,
        "p95_ttft_ms": float(source["p95_ttft_ms"]) + delta,
        "p99_ttft_ms": float(source["p99_ttft_ms"]) + delta,
        "mean_edge_residual_ttft_ms": new_residual_ms,
        "p95_edge_residual_ttft_ms": new_residual_ms,
        "residual_source": residual_source,
        "source_mode_key": source["mode_key"],
        "slo_attainment": None,
        "slo_boundary": (
            "Not recomputed from summary-only hot/cold rows. p95 TTFT is above "
            "the 200 ms SLO for all production-targeted 8016 rows, so SLO is "
            "not claimed."
        ),
        "projection_method": (
            "Shift existing hot/cold edge-cache measured-cost row by replacing "
            f"the previous {old_residual_ms:.2f} ms residual with the "
            f"{new_residual_ms:.2f} ms production-targeted 8016 provider RTT."
        ),
    })
    return row


def comparison(
    row: dict[str, Any],
    cloud_hot: dict[str, Any],
    cloud_limited: dict[str, Any],
) -> dict[str, Any]:
    return {
        "mode_key": row["mode_key"],
        "delta_vs_cloud_hot_p95_ttft_ms": (
            row["p95_ttft_ms"] - cloud_hot["p95_ttft_ms"]
        ),
        "delta_vs_cache_limited_p95_ttft_ms": (
            row["p95_ttft_ms"] - cloud_limited["p95_ttft_ms"]
        ),
        "delta_vs_cache_limited_p99_ttft_ms": (
            row["p99_ttft_ms"] - cloud_limited["p99_ttft_ms"]
        ),
        "beats_cloud_hot_p95": row["p95_ttft_ms"] < cloud_hot["p95_ttft_ms"],
        "beats_cache_limited_p95": (
            row["p95_ttft_ms"] < cloud_limited["p95_ttft_ms"]
        ),
        "cloud_memory_saved_vs_cache_limited_gib": (
            cloud_limited["estimated_cloud_total_memory_gib"]
            - row["estimated_cloud_total_memory_gib"]
        ),
        "privacy_delta_vs_cloud": (
            row["privacy_exposure"] - cloud_limited["privacy_exposure"]
        ),
    }


def main() -> None:
    edge_cache = load(EDGE_CACHE)
    production = load(PROD_ANCHOR)
    modes = by_mode(edge_cache["rows"])
    hot = modes["hot"]
    limited = modes["cache_limited"]
    prefetch = modes["edge_prefetch"]
    edge_limited = modes["edge_limited"]
    old_residual_ms = float(prefetch["mean_edge_residual_ttft_ms"])
    mean_residual_ms = float(production["anchor"]["mean_provider_roundtrip_ms"])
    p95_residual_ms = float(production["anchor"]["p95_provider_roundtrip_ms"])

    rows = [
        shifted_row(
            source=prefetch,
            mode_key="prod8016_prefetch_mean",
            mode="ours production-targeted 8016 prefetch mean",
            old_residual_ms=old_residual_ms,
            new_residual_ms=mean_residual_ms,
            residual_source="8016 targeted-break provider mean RTT",
        ),
        shifted_row(
            source=prefetch,
            mode_key="prod8016_prefetch_p95",
            mode="ours production-targeted 8016 prefetch p95",
            old_residual_ms=old_residual_ms,
            new_residual_ms=p95_residual_ms,
            residual_source="8016 targeted-break provider p95 RTT",
        ),
        shifted_row(
            source=edge_limited,
            mode_key="prod8016_limited_mean",
            mode="ours production-targeted 8016 edge-cache-limited mean",
            old_residual_ms=old_residual_ms,
            new_residual_ms=mean_residual_ms,
            residual_source="8016 targeted-break provider mean RTT",
        ),
        shifted_row(
            source=edge_limited,
            mode_key="prod8016_limited_p95",
            mode="ours production-targeted 8016 edge-cache-limited p95",
            old_residual_ms=old_residual_ms,
            new_residual_ms=p95_residual_ms,
            residual_source="8016 targeted-break provider p95 RTT",
        ),
    ]
    comparisons = [comparison(row, hot, limited) for row in rows]

    result = {
        "date": "2026-06-30",
        "experiment": "hotcold_production_targeted_8016_anchor",
        "sources": {
            "edge_cache_summary": str(EDGE_CACHE.relative_to(ROOT)),
            "production_targeted_anchor": str(PROD_ANCHOR.relative_to(ROOT)),
        },
        "workload": {
            "adapter_count": edge_cache["adapter_count"],
            "request_rate": edge_cache["request_rate"],
            "requests": edge_cache["requests"],
            "description": edge_cache["workload"],
        },
        "baseline_rows": [hot, limited],
        "production_targeted_rows": rows,
        "comparisons": comparisons,
        "anchor": {
            "previous_residual_ms": old_residual_ms,
            "production_mean_residual_ms": mean_residual_ms,
            "production_p95_residual_ms": p95_residual_ms,
            **production["anchor"],
        },
        "takeaway": (
            "On the real A100 hot/cold 100-adapter workload, the current 8016 "
            "production-targeted mean RTT anchor still beats cache-limited "
            "cloud p95 for prefetch and edge-limited rows. The p95 RTT anchor "
            "no longer beats cache-limited cloud p95, so hot/cold support is "
            "sensitive to provider tail and still needs fused/overlapped serving."
        ),
        "boundary": (
            "This is a measured-cost projection over the existing hot/cold "
            "serving artifact, not a fresh production real-residual hot/cold "
            "request-rate run."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    comp_by_key = {row["mode_key"]: row for row in comparisons}
    lines = [
        "# Hot/Cold Production-targeted 8016 Anchor（2026-06-30）",
        "",
        "## 目的",
        "",
        (
            "这份结果把 8016 graph-safe targeted-break 的真实 provider RTT "
            "接入真实 A100 hot/cold 100-adapter serving artifact。它回答的是："
            "在 hot/cold 切换这个 all-cloud 弱点场景中，如果直接使用当前 "
            "production path 的 mean/p95 provider RTT，our 还能否超过 "
            "cache-limited cloud。"
        ),
        "",
        "## Anchor",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| previous residual | {f2(old_residual_ms)} ms |",
        f"| production mean RTT | {f2(mean_residual_ms)} ms |",
        f"| production p95 RTT | {f2(p95_residual_ms)} ms |",
        f"| provider calls | {int(production['anchor']['calls'])} |",
        f"| mean provider compute | {f2(production['anchor']['mean_compute_ms'])} ms |",
        "",
        "## Baselines",
        "",
        "| mode | p95 TTFT | p99 TTFT | SLO | cloud LoRAs | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [hot, limited]:
        lines.append(
            f"| {row['mode']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p99_ttft_ms'])} ms | {row['slo_attainment']:.3f} | "
            f"{row['cloud_resident_loras']} | "
            f"{f2(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## Production-targeted Rows",
        "",
        (
            "| mode | residual | p95 TTFT | p99 TTFT | "
            "vs cache-limited p95 | vs hot p95 | beats limited p95 | "
            "cloud memory saved | edge LoRAs | privacy |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        comp = comp_by_key[row["mode_key"]]
        lines.append(
            f"| {row['mode']} | {f2(row['mean_edge_residual_ttft_ms'])} ms | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p99_ttft_ms'])} ms | "
            f"{f2(comp['delta_vs_cache_limited_p95_ttft_ms'])} ms | "
            f"{f2(comp['delta_vs_cloud_hot_p95_ttft_ms'])} ms | "
            f"{str(comp['beats_cache_limited_p95']).lower()} | "
            f"{f2(comp['cloud_memory_saved_vs_cache_limited_gib'])} GiB | "
            f"{row['edge_resident_loras']} | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## 结论",
        "",
        (
            "- mean RTT anchor 下，prefetch 和 edge-cache-limited 两行仍低于 "
            "cache-limited cloud p95，分别快 "
            f"{f2(-comp_by_key['prod8016_prefetch_mean']['delta_vs_cache_limited_p95_ttft_ms'])} "
            "ms 和 "
            f"{f2(-comp_by_key['prod8016_limited_mean']['delta_vs_cache_limited_p95_ttft_ms'])} ms。"
        ),
        (
            "- p95 RTT anchor 下，两行都不再低于 cache-limited cloud p95；这说明 "
            "hot/cold 支撑对 provider tail 很敏感，不能只靠当前 production path "
            "claim 稳定超过。"
        ),
        (
            "- adapter privacy boundary 仍成立：cloud privacy exposure 从 1.0 "
            "降到 0.0，cloud 侧不驻留 adapter。"
        ),
        (
            "- 这一步补上了 hot/cold workload 的 production-targeted 压力测试，"
            "下一步应把 provider p95 RTT 降到 mean RTT 附近，或通过 overlap/batch "
            "隐藏 tail。"
        ),
        "",
        "## Boundary",
        "",
        result["boundary"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "rows": len(rows),
        "beats_cache_limited_p95": sum(
            1 for row in comparisons if row["beats_cache_limited_p95"]
        ),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
