#!/usr/bin/env python3
"""Build a hot/cold proof using provider-gap grouped residual anchors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
EDGE_CACHE = EXP / "real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json"
PROVIDER_GAP = EXP / "provider_gap_weak_scenario_proof_20260629.json"
OUT_JSON = EXP / "hotcold_provider_gap_proof_20260629.json"
OUT_MD = EXP / "hotcold_provider_gap_proof_20260629.md"
TTFT_SLO_MS = 200.0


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
        "projection_method": (
            "Shift existing hot/cold edge-cache measured-cost row by replacing "
            f"the previous {old_residual_ms:.2f} ms residual with the "
            f"{new_residual_ms:.2f} ms provider-gap grouped residual."
        ),
    })
    # Exact SLO cannot be recovered from summary-only inputs after shifting.
    row["slo_attainment"] = None
    row["slo_boundary"] = (
        "Not recomputed because the source artifact only keeps summary rows and "
        "a capped sample_rows list. p95 TTFT is above the 200 ms SLO for these "
        "provider-gap rows, so SLO is not claimed."
    )
    return row


def comparison(row: dict[str, Any], cloud_hot: dict[str, Any],
               cloud_limited: dict[str, Any]) -> dict[str, Any]:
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
    provider_gap = load(PROVIDER_GAP)
    modes = by_mode(edge_cache["rows"])
    hot = modes["hot"]
    limited = modes["cache_limited"]
    prefetch = modes["edge_prefetch"]
    edge_limited = modes["edge_limited"]
    old_residual_ms = float(prefetch["mean_edge_residual_ttft_ms"])
    anchor = provider_gap["provider_gap_anchor"]
    mean_residual_ms = float(anchor["grouped_projected_provider_mean_ms"])
    p95_residual_ms = float(anchor["grouped_projected_provider_p95_ms"])

    provider_rows = [
        shifted_row(
            source=prefetch,
            mode_key="provider_gap_prefetch_mean",
            mode="ours provider-gap prefetch mean",
            old_residual_ms=old_residual_ms,
            new_residual_ms=mean_residual_ms,
            residual_source="provider_gap grouped mean",
        ),
        shifted_row(
            source=prefetch,
            mode_key="provider_gap_prefetch_p95",
            mode="ours provider-gap prefetch p95",
            old_residual_ms=old_residual_ms,
            new_residual_ms=p95_residual_ms,
            residual_source="provider_gap grouped p95",
        ),
        shifted_row(
            source=edge_limited,
            mode_key="provider_gap_limited_mean",
            mode="ours provider-gap edge-cache-limited mean",
            old_residual_ms=old_residual_ms,
            new_residual_ms=mean_residual_ms,
            residual_source="provider_gap grouped mean",
        ),
        shifted_row(
            source=edge_limited,
            mode_key="provider_gap_limited_p95",
            mode="ours provider-gap edge-cache-limited p95",
            old_residual_ms=old_residual_ms,
            new_residual_ms=p95_residual_ms,
            residual_source="provider_gap grouped p95",
        ),
    ]
    comparisons = [
        comparison(row, hot, limited)
        for row in provider_rows
    ]

    result = {
        "date": "2026-06-29",
        "experiment": "hotcold_provider_gap_proof",
        "sources": {
            "edge_cache_summary": str(EDGE_CACHE.relative_to(ROOT)),
            "provider_gap_proof": str(PROVIDER_GAP.relative_to(ROOT)),
        },
        "workload": {
            "adapter_count": edge_cache["adapter_count"],
            "request_rate": edge_cache["request_rate"],
            "requests": edge_cache["requests"],
            "description": edge_cache["workload"],
        },
        "baseline_rows": [hot, limited],
        "provider_gap_rows": provider_rows,
        "comparisons": comparisons,
        "anchor": {
            "previous_residual_ms": old_residual_ms,
            "provider_gap_mean_residual_ms": mean_residual_ms,
            "provider_gap_p95_residual_ms": p95_residual_ms,
            "edge_vs_local_p95_ttft_delta_ms": anchor[
                "edge_vs_local_p95_ttft_delta_ms"],
            "provider_roundtrip_over_edge_local_gap": anchor[
                "provider_roundtrip_over_edge_local_gap"],
        },
        "takeaway": (
            "On the real A100 hot/cold 100-adapter workload, replacing the old "
            "71.45 ms optimized residual with provider-gap grouped residual "
            "anchors still leaves all four provider-gap rows faster than both "
            "all-cloud hot-cache and cache-limited p95 TTFT, while preserving "
            "zero cloud-side adapter exposure. SLO is not claimed because the "
            "projected p95 TTFT exceeds the 200 ms threshold."
        ),
        "boundary": (
            "This is a measured-cost projection over the existing hot/cold "
            "serving artifact, not a production real-residual request-rate run."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Hot/Cold Provider-Gap Proof",
        "",
        "## Scope",
        "",
        (
            "这张表把真实 hot/cold 100-adapter serving 结果和 provider-gap grouped "
            "residual anchor 合在一起。它回答的是：如果把原来乐观的 71.45 ms "
            "grouped residual 换成真实 edge request-rate gap 推出来的更保守 "
            "214.35/347.69 ms residual，our 是否仍能在 hot/cold all-cloud 弱点场景中赢。"
        ),
        "",
        "| workload | value |",
        "|---|---|",
        f"| adapters | {edge_cache['adapter_count']} |",
        f"| request rate | {edge_cache['request_rate']} req/s |",
        f"| requests | {edge_cache['requests']} |",
        f"| cloud cache slots | {limited['cloud_resident_loras']} |",
        "",
        "## Baselines",
        "",
        "| mode | p95 TTFT | p99 TTFT | SLO | cloud LoRAs | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [hot, limited]:
        lines.append(
            f"| {row['mode']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p99_ttft_ms'])} ms | "
            f"{row['slo_attainment']:.3f} | "
            f"{row['cloud_resident_loras']} | "
            f"{f2(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## Provider-Gap Rows",
        "",
        (
            "| mode | residual | p95 TTFT | p99 TTFT | vs cache-limited p95 | "
            "vs hot p95 | cloud memory saved | edge LoRAs | privacy |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    by_comp = {row["mode_key"]: row for row in comparisons}
    for row in provider_rows:
        comp = by_comp[row["mode_key"]]
        lines.append(
            f"| {row['mode']} | {f2(row['mean_edge_residual_ttft_ms'])} ms | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p99_ttft_ms'])} ms | "
            f"{f2(comp['delta_vs_cache_limited_p95_ttft_ms'])} ms | "
            f"{f2(comp['delta_vs_cloud_hot_p95_ttft_ms'])} ms | "
            f"{f2(comp['cloud_memory_saved_vs_cache_limited_gib'])} GiB | "
            f"{row['edge_resident_loras']} | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        "## Reading",
        "",
        (
            "- provider-gap mean/p95 residual 下，prefetch 和 edge-cache-limited "
            "四行都仍然低于 cache-limited cloud 的 p95 TTFT 480.75 ms。"
        ),
        (
            "- 这些行也低于该 hot/cold 实验里的 all-cloud hot-cache p95 TTFT "
            "749.92 ms；但这不应被写成普遍超过 hot-cache cloud，因为 hot-cache "
            "在该真实 hot/cold run 中自身 tail 较大。"
        ),
        (
            "- cloud-side adapter privacy exposure 从 1.0 降到 0.0；cloud memory "
            "相对 cache-limited cloud 节省 0.125 GiB，相对 hot-cache cloud 节省更多。"
        ),
        (
            "- SLO 不 claim：这些 projection 的 p95 TTFT 已超过 200 ms，说明 "
            "provider-gap anchor 仍需要 serving-level overlap/batching 才能补上 SLO。"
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
        "rows": len(provider_rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
