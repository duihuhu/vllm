#!/usr/bin/env python3
"""Build the provider-gap anchored weak-scenario proof table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
SUITE = EXP / "cloud_weakness_vs_ours_suite_summary_20260629.json"
GAP = EXP / "vllm_edge_provider_gap_analysis_20260629.json"
OUT_JSON = EXP / "provider_gap_weak_scenario_proof_20260629.json"
OUT_MD = EXP / "provider_gap_weak_scenario_proof_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def case_label(row: dict[str, Any]) -> str:
    return str(row["case"]).replace("_cloudw4_", " ").replace("_", " ")


def provider_gap_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row for row in summary["cases"]
        if str(row["our_mode"]).startswith("provider_gap_grouped")
    ]


def mode_sentence(row: dict[str, Any]) -> str:
    if row["cloud_load_label"] == "100ms":
        return (
            "100 ms cloud miss 下，provider-gap grouped target 仍不能超过 "
            "cache-limited cloud；这说明 grouped/fused provider 本身不是最终答案。"
        )
    return (
        "500 ms cloud miss 下，provider-gap grouped target 在 12/12 场景取得 "
        "p95 wins，但 SLO 仍未赢，说明还需要 serving-level overlap/batching。"
    )


def main() -> None:
    suite = load(SUITE)
    gap = load(GAP)
    rows = provider_gap_rows(suite)
    grouped_projection = gap["grouped_projection"]
    gap_attr = gap["gap_attribution"]

    result = {
        "date": "2026-06-29",
        "experiment": "provider_gap_weak_scenario_proof",
        "sources": {
            "suite_summary": str(SUITE.relative_to(ROOT)),
            "provider_gap_analysis": str(GAP.relative_to(ROOT)),
        },
        "scenario_matrix": suite["scenario_matrix"],
        "provider_gap_anchor": {
            "edge_vs_local_p95_ttft_delta_ms": gap_attr[
                "edge_vs_local_p95_ttft_delta_ms"],
            "max_formal_batch_provider_roundtrip_ms": gap_attr[
                "max_formal_batch_provider_roundtrip_ms"],
            "max_formal_batch_provider_compute_ms": gap_attr[
                "max_formal_batch_provider_compute_sum_ms"],
            "provider_roundtrip_over_edge_local_gap": gap_attr[
                "provider_roundtrip_over_edge_local_gap"],
            "grouped_projected_provider_mean_ms": grouped_projection[
                "projected_provider_time_mean_anchor_ms"],
            "grouped_projected_provider_p95_ms": grouped_projection[
                "projected_provider_time_p95_anchor_ms"],
            "grouped_projected_edge_p95_mean_ms": grouped_projection[
                "projected_edge_p95_ttft_mean_anchor_ms"],
            "grouped_projected_edge_p95_p95_ms": grouped_projection[
                "projected_edge_p95_ttft_p95_anchor_ms"],
        },
        "rows": rows,
        "takeaway": (
            "Provider-gap grouped targets are conservative because they are "
            "anchored to the real edge request-rate bridge gap. They do not beat "
            "cache-limited cloud when cloud adapter miss cost is only 100 ms, "
            "but they beat p95 latency in 12/12 scenarios when cloud miss cost "
            "is 500 ms while preserving zero cloud-side adapter exposure. SLO "
            "still needs serving-level overlap/batching."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Provider-Gap Anchored Weak-Scenario Proof",
        "",
        "## Scope",
        "",
        (
            "这张表把真实 edge request-rate bridge 的 provider gap 分析接入 "
            "all-cloud 弱点场景 suite。它比旧的 `optimized_target` 更保守："
            "remote cost 来自真实 edge path 的 grouped/fused 投影，而不是只用单次 "
            "b8 grouped RTT。"
        ),
        "",
        "| dimension | value |",
        "|---|---|",
        f"| adapter counts | {suite['scenario_matrix']['adapter_counts']} |",
        f"| arrival rates | {suite['scenario_matrix']['arrival_rates']} req/s |",
        f"| requests/scenario | {suite['scenario_matrix']['requests']} |",
        f"| cloud cache slots | {suite['scenario_matrix']['cloud_cache_slots']} |",
        f"| edge cache slots | {suite['scenario_matrix']['edge_cache_slots']} |",
        "",
        "## Provider Gap Anchor",
        "",
        "| metric | value |",
        "|---|---:|",
        (
            "| edge - local p95 TTFT gap | "
            f"{f2(gap_attr['edge_vs_local_p95_ttft_delta_ms'])} ms |"
        ),
        (
            "| max formal batch provider RTT | "
            f"{f2(gap_attr['max_formal_batch_provider_roundtrip_ms'])} ms |"
        ),
        (
            "| max formal batch compute | "
            f"{f2(gap_attr['max_formal_batch_provider_compute_sum_ms'])} ms |"
        ),
        (
            "| provider RTT / edge-local gap | "
            f"{gap_attr['provider_roundtrip_over_edge_local_gap']:.3f}x |"
        ),
        (
            "| grouped projected provider, mean anchor | "
            f"{f2(grouped_projection['projected_provider_time_mean_anchor_ms'])} ms |"
        ),
        (
            "| grouped projected provider, p95 anchor | "
            f"{f2(grouped_projection['projected_provider_time_p95_anchor_ms'])} ms |"
        ),
        "",
        "## Weak-Scenario Result",
        "",
        (
            "| case | p95 delta vs cache-limited cloud | p95 wins | "
            "SLO wins | delta vs hot cloud | memory saved | privacy delta | reading |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {case} | {p95} ms | {p95_wins}/{scenarios} | "
            "{slo_wins}/{scenarios} | {hot} ms | {mem} GiB | "
            "{privacy:.1f} | {reading} |".format(
                case=case_label(row),
                p95=f2(row["mean_p95_delta_vs_cache_limited_cloud_ms"]),
                p95_wins=row["p95_wins_vs_cache_limited_cloud"],
                slo_wins=row["slo_wins_vs_cache_limited_cloud"],
                scenarios=row["scenarios"],
                hot=f2(row["mean_p95_delta_vs_hot_cloud_ms"]),
                mem=f2(row["mean_cloud_adapter_memory_saved_gib"]),
                privacy=row["privacy_exposure_delta"],
                reading=mode_sentence(row),
            )
        )
    lines.extend([
        "",
        "## Reading",
        "",
        (
            "- 保守 provider-gap anchor 下，cloud miss=100 ms 时 ours 还不能赢，"
            "说明只做 grouped provider 不足以完成最终目标。"
        ),
        (
            "- cloud miss=500 ms 时，mean/p95 两档 provider-gap grouped target 都取得 "
            "12/12 p95 wins，说明在 all-cloud adapter load tail 足够重的场景中，"
            "edge-owned adapter + grouped scheduler 可以超过 cache-limited cloud。"
        ),
        (
            "- SLO wins 仍为 0/12，因为 projected TTFT 仍高于 200 ms SLO；下一步要靠 "
            "serving-level overlap、batching、prefetch 和更深的 fused resident worker。"
        ),
        (
            "- 所有 provider-gap rows 都保持 cloud memory saved=4.00 GiB、privacy delta=-1.0，"
            "即 adapter 不进入云侧。"
        ),
        "",
        "## Takeaway",
        "",
        result["takeaway"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "rows": len(rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
