#!/usr/bin/env python3
"""Build a four-step residual optimization closure table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

REQUEST_SWEEP = EXP / "paper_ready_request_rate_sweep_a50a100_20260630.json"
E2E_BUDGET = EXP / "e2e_residual_budget_a50a100_20260630.json"
GROUPED = EXP / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
DIRECT = EXP / "p0_stable_grouped_direct_encode_summary_20260626.json"
PARALLEL = EXP / "remote_lora_module_parallelism_probe_summary_20260629.json"
SENSITIVITY = EXP / "residual_gate_sensitivity_20260630.json"
COALESCED_TARGET = EXP / "coalesced_overlap_target_20260630.json"

OUT_JSON = EXP / "residual_optimization_closure_20260630.json"
OUT_MD = EXP / "residual_optimization_closure_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("name") or row.get("case")): row for row in rows}


def ms(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f} ms"


def wins(row: dict[str, Any], key: str) -> str:
    return f"{row[key]}/{row['comparisons']}"


def hidden_pct(
    overlap_rows: list[dict[str, Any]],
    anchor: str,
    target_ms: float,
) -> str:
    for row in overlap_rows:
        if row["anchor"] == anchor and float(row["target_ms"]) == target_ms:
            return f"{float(row['required_hidden_fraction']) * 100:.1f}%"
    return "n/a"


def main() -> None:
    request = load(REQUEST_SWEEP)
    budget = load(E2E_BUDGET)
    grouped = load(GROUPED)
    direct = load(DIRECT)
    parallel = load(PARALLEL)
    sensitivity = load(SENSITIVITY) if SENSITIVITY.exists() else None
    coalesced_target = (
        load(COALESCED_TARGET) if COALESCED_TARGET.exists() else None
    )

    grouped_rows = by_name(grouped["rows"])
    direct_rows = {int(row["batch"]): row for row in direct["comparisons"]}
    p_rows = {
        int(row["rows"]): row for row in parallel["probe_rows"]
    }

    combined = budget["combined"]
    current_residual_ms = float(budget["current_residual_ms"])
    e2e_mean_budget_ms = float(combined["mean_budget_e2e_cache_ms"])
    e2e_p10_budget_ms = float(combined["p10_budget_e2e_cache_ms"])
    tpot_budget_ms = float(combined["mean_budget_tpot_cache_ms"])

    b8_grouped = grouped_rows["b8_grouped"]
    b16_grouped = grouped_rows["b16_grouped"]
    b8_naive = grouped_rows["b8_naive"]
    b16_naive = grouped_rows["b16_naive"]
    sens_by_gate = {}
    if sensitivity is not None:
        sens_by_gate = {
            float(row["residual_ms"]): row
            for row in sensitivity["sensitivity"]
        }
    overlap_rows = (
        coalesced_target["required_overlap_rows"]
        if coalesced_target is not None else []
    )

    steps = [
        {
            "step": 1,
            "name": "grouped/fused encode",
            "target": "measured residual < 40 ms",
            "current_evidence": (
                "Grouped CUDA replay reduces mixed-segment RTT, but sequential "
                "5090->Jetson residual is still above the e2e budget."
            ),
            "current_numbers": {
                "current_residual_target_ms": current_residual_ms,
                "b8_naive_mean_rtt_ms": b8_naive["mean_roundtrip_ms"],
                "b8_grouped_mean_rtt_ms": b8_grouped["mean_roundtrip_ms"],
                "b8_grouped_p95_rtt_ms": b8_grouped["p95_roundtrip_ms"],
                "b16_naive_mean_rtt_ms": b16_naive["mean_roundtrip_ms"],
                "b16_grouped_mean_rtt_ms": b16_grouped["mean_roundtrip_ms"],
                "b16_grouped_p95_rtt_ms": b16_grouped["p95_roundtrip_ms"],
                "b8_direct_encode_delta_ms": direct_rows[8][
                    "direct_minus_grouped_encode_ms"],
                "b16_direct_encode_delta_ms": direct_rows[16][
                    "direct_minus_grouped_encode_ms"],
                **({
                    "b8_grouped_mean_hidden_for_40ms": hidden_pct(
                        overlap_rows, "b8_grouped_mean", 40.0),
                    "b8_grouped_mean_hidden_for_20ms": hidden_pct(
                        overlap_rows, "b8_grouped_mean", 20.0),
                    "b8_grouped_mean_hidden_for_10ms": hidden_pct(
                        overlap_rows, "b8_grouped_mean", 10.0),
                    "b16_grouped_p95_hidden_for_20ms": hidden_pct(
                        overlap_rows, "b16_grouped_p95", 20.0),
                    "b16_grouped_p95_hidden_for_10ms": hidden_pct(
                        overlap_rows, "b16_grouped_p95", 10.0),
                } if overlap_rows else {}),
            },
            "status": "not met",
            "next_action": (
                "Keep grouped compute, but move beyond ordinary coalescing: "
                "use fused/co-scheduled resident execution or serving overlap."
            ),
        },
        {
            "step": 2,
            "name": "overlap serving + batch scheduler",
            "target": "effective residual around 20 ms",
            "current_evidence": (
                "Naive module-level parallel RPC does not improve wall time; "
                "the next useful design is grouped/coalesced provider work "
                "plus scheduler overlap with decode/queueing."
            ),
            "current_numbers": {
                "rows3_parallel_speedup": p_rows[3]["speedup"],
                "rows23_parallel_speedup": p_rows[23]["speedup"],
                "rows3_sequential_mean_wall_ms": p_rows[3][
                    "sequential_mean_wall_ms"],
                "rows3_parallel_mean_wall_ms": p_rows[3][
                    "parallel_mean_wall_ms"],
                "rows23_sequential_mean_wall_ms": p_rows[23][
                    "sequential_mean_wall_ms"],
                "rows23_parallel_mean_wall_ms": p_rows[23][
                    "parallel_mean_wall_ms"],
            },
            "status": "not met",
            "next_action": (
                "Implement serving-level batch/overlap, not independent "
                "module RPC fan-out."
            ),
        },
        {
            "step": 3,
            "name": "TPOT residual gate",
            "target": "per-token/effective residual around 10 ms",
            "current_evidence": (
                "TTFT wins are strong, but p95 TPOT/e2e still lose because "
                "the current residual is charged on the token path."
            ),
            "current_numbers": {
                "current_residual_ms": current_residual_ms,
                "mean_e2e_budget_ms": e2e_mean_budget_ms,
                "p10_e2e_budget_ms": e2e_p10_budget_ms,
                "mean_tpot_budget_ms": tpot_budget_ms,
                "e2e_wins_vs_cache_now": combined[
                    "e2e_wins_vs_cache_now"],
                "e2e_comparisons": combined["scenarios"],
                **({
                    "projected_tpot_wins_at_10ms_vs_cache": sens_by_gate[
                        10.0]["tpot_wins_vs_cache"],
                    "projected_tpot_comparisons_at_10ms": sens_by_gate[
                        10.0]["comparisons"],
                } if 10.0 in sens_by_gate else {}),
            },
            "status": "not met",
            "next_action": (
                "Measure token-path residual after fused/overlap; treat 10 ms "
                "as a TPOT-start gate, not as full TPOT proof."
            ),
        },
        {
            "step": 4,
            "name": "same-matrix rerun",
            "target": (
                "Rerun 10/50/100 adapters, Zipf/hot-cold, r2/r4/r8/r16 with "
                "measured fused/overlap residual"
            ),
            "current_evidence": (
                "The current paper-ready sweep proves the weak-scenario TTFT "
                "direction for A50/A100, but still uses optimized residual "
                "target instead of measured fused/overlap serving."
            ),
            "current_numbers": {
                "current_rows": request["combined"]["rows"],
                "current_comparisons": request["combined"]["comparisons"],
                "ttft_p95_wins_vs_cache_limited": request["combined"][
                    "ttft_p95_wins_vs_cache_limited"],
                "mean_ttft_p95_delta_vs_cache_limited_ms": request[
                    "combined"]["mean_ttft_p95_delta_vs_cache_limited_ms"],
                "slo_positive_wins_vs_cache_limited": request["combined"][
                    "slo_positive_wins_vs_cache_limited"],
                "cloud_memory_saved_gib": request["combined"][
                    "mean_cloud_memory_saved_gib"],
                "privacy_delta": request["combined"]["mean_privacy_delta"],
            },
            "status": "waiting for steps 1-3",
            "next_action": (
                "After measured residual passes the gates above, rerun the "
                "full validator-backed matrix and compare TTFT, TPOT, e2e, "
                "throughput, SLO, p95/p99, memory, load, bytes, and privacy."
            ),
        },
    ]

    result = {
        "date": "2026-06-30",
        "experiment": "residual_optimization_closure",
        "sources": [
            str(REQUEST_SWEEP.relative_to(ROOT)),
            str(E2E_BUDGET.relative_to(ROOT)),
            str(GROUPED.relative_to(ROOT)),
            str(DIRECT.relative_to(ROOT)),
            str(PARALLEL.relative_to(ROOT)),
        ] + ([str(SENSITIVITY.relative_to(ROOT))]
             if SENSITIVITY.exists() else []) + ([
                 str(COALESCED_TARGET.relative_to(ROOT))
             ] if COALESCED_TARGET.exists() else []),
        "summary": {
            "current_ttft_claim": (
                f"{request['combined']['ttft_p95_wins_vs_cache_limited']}/"
                f"{request['combined']['comparisons']} TTFT p95 wins vs "
                "cache-limited cloud"
            ),
            "current_e2e_claim": (
                f"{combined['e2e_wins_vs_cache_now']}/"
                f"{combined['scenarios']} p95 e2e wins vs cache-limited cloud"
            ),
            "residual_gates_ms": {
                "first_e2e_gate": 40.0,
                "stable_e2e_gate": 20.0,
                "tpot_gate": 10.0,
            },
            "measured_budget_ms": {
                "mean_e2e": e2e_mean_budget_ms,
                "p10_e2e": e2e_p10_budget_ms,
                "mean_tpot": tpot_budget_ms,
            },
            "gate_sensitivity": ({
                "e2e_wins_at_40ms_vs_cache": wins(
                    sens_by_gate[40.0], "e2e_wins_vs_cache"),
                "e2e_wins_at_20ms_vs_cache": wins(
                    sens_by_gate[20.0], "e2e_wins_vs_cache"),
                "e2e_wins_at_10ms_vs_cache": wins(
                    sens_by_gate[10.0], "e2e_wins_vs_cache"),
                "tpot_wins_at_10ms_vs_cache": wins(
                    sens_by_gate[10.0], "tpot_wins_vs_cache"),
            } if {40.0, 20.0, 10.0}.issubset(sens_by_gate) else {}),
        },
        "steps": steps,
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Residual Optimization Closure（2026-06-30）",
        "",
        "这张表把当前目标收敛成 4 个连续 gate：先压 measured residual，"
        "再做 serving overlap/batch，随后验证 TPOT，最后复跑同一套 all-cloud "
        "weak-scenario matrix。",
        "",
        "## 当前状态",
        "",
        "| item | result |",
        "|---|---:|",
        f"| TTFT p95 wins vs cache-limited cloud | "
        f"{request['combined']['ttft_p95_wins_vs_cache_limited']}/"
        f"{request['combined']['comparisons']} |",
        f"| mean TTFT p95 delta vs cache-limited | "
        f"{ms(request['combined']['mean_ttft_p95_delta_vs_cache_limited_ms'])} |",
        f"| SLO positive wins vs cache-limited | "
        f"{request['combined']['slo_positive_wins_vs_cache_limited']}/"
        f"{request['combined']['comparisons']} |",
        f"| p95 e2e wins vs cache-limited now | "
        f"{combined['e2e_wins_vs_cache_now']}/{combined['scenarios']} |",
        f"| current residual target | {ms(current_residual_ms)} |",
        f"| mean p95 e2e residual budget | {ms(e2e_mean_budget_ms)} |",
        f"| p10 p95 e2e residual budget | {ms(e2e_p10_budget_ms)} |",
        f"| mean p95 TPOT residual budget | {ms(tpot_budget_ms)} |",
    ]
    if {40.0, 20.0, 10.0}.issubset(sens_by_gate):
        lines.extend([
            f"| projected e2e wins at 40 ms | "
            f"{wins(sens_by_gate[40.0], 'e2e_wins_vs_cache')} |",
            f"| projected e2e wins at 20 ms | "
            f"{wins(sens_by_gate[20.0], 'e2e_wins_vs_cache')} |",
            f"| projected e2e wins at 10 ms | "
            f"{wins(sens_by_gate[10.0], 'e2e_wins_vs_cache')} |",
            f"| projected TPOT wins at 10 ms | "
            f"{wins(sens_by_gate[10.0], 'tpot_wins_vs_cache')} |",
        ])
    if overlap_rows:
        lines.extend([
            f"| b8 grouped mean hidden for 40 ms | "
            f"{hidden_pct(overlap_rows, 'b8_grouped_mean', 40.0)} |",
            f"| b8 grouped mean hidden for 20 ms | "
            f"{hidden_pct(overlap_rows, 'b8_grouped_mean', 20.0)} |",
            f"| b8 grouped mean hidden for 10 ms | "
            f"{hidden_pct(overlap_rows, 'b8_grouped_mean', 10.0)} |",
            f"| b16 grouped p95 hidden for 20 ms | "
            f"{hidden_pct(overlap_rows, 'b16_grouped_p95', 20.0)} |",
            f"| b16 grouped p95 hidden for 10 ms | "
            f"{hidden_pct(overlap_rows, 'b16_grouped_p95', 10.0)} |",
        ])
    lines.extend([
        "",
        "## Step-by-step Gates",
        "",
        "| step | gate | current evidence | status | next action |",
        "|---:|---|---|---|---|",
    ])

    for step in steps:
        if step["step"] == 1:
            evidence = (
                f"b8 grouped mean/p95 RTT={ms(b8_grouped['mean_roundtrip_ms'])}/"
                f"{ms(b8_grouped['p95_roundtrip_ms'])}; "
                f"b16 grouped mean/p95 RTT={ms(b16_grouped['mean_roundtrip_ms'])}/"
                f"{ms(b16_grouped['p95_roundtrip_ms'])}; direct encode saves "
                f"{ms(abs(direct_rows[8]['direct_minus_grouped_encode_ms']))} "
                f"at b8 and {ms(abs(direct_rows[16]['direct_minus_grouped_encode_ms']))} at b16"
            )
            if overlap_rows:
                evidence += (
                    f"; b8 mean -> 20 ms needs "
                    f"{hidden_pct(overlap_rows, 'b8_grouped_mean', 20.0)} "
                    "hidden"
                )
        elif step["step"] == 2:
            evidence = (
                f"naive parallel speedup rows=3: {p_rows[3]['speedup']:.3f}x; "
                f"rows=23: {p_rows[23]['speedup']:.3f}x"
            )
        elif step["step"] == 3:
            evidence = (
                f"current p95 e2e wins={combined['e2e_wins_vs_cache_now']}/"
                f"{combined['scenarios']}; e2e budget mean/p10="
                f"{ms(e2e_mean_budget_ms)}/{ms(e2e_p10_budget_ms)}; "
                f"TPOT budget={ms(tpot_budget_ms)}"
            )
            if 10.0 in sens_by_gate:
                evidence += (
                    f"; at 10 ms projected TPOT wins="
                    f"{wins(sens_by_gate[10.0], 'tpot_wins_vs_cache')}"
                )
        else:
            evidence = (
                f"current sweep rows={request['combined']['rows']}, "
                f"comparisons={request['combined']['comparisons']}, "
                f"TTFT wins={request['combined']['ttft_p95_wins_vs_cache_limited']}/"
                f"{request['combined']['comparisons']}, "
                f"privacy delta={request['combined']['mean_privacy_delta']:.1f}"
            )
        lines.append(
            f"| {step['step']} | {step['target']} | {evidence} | "
            f"{step['status']} | {step['next_action']} |"
        )

    lines.extend([
        "",
        "## 读法",
        "",
        "- 当前已经可以支撑 weak-scenario 下的 TTFT/SLO/privacy/memory 方向，"
        "但不能把它写成 e2e/TPOT/throughput 已经超过 all-cloud。",
        "- grouped/fused encode 的作用是必要但不充分：server-side encode/compute "
        "已经很小，主要问题是 sequential RTT 和 token-path residual。",
        "- 普通 coalescing 已经被负结果排除：Python proxy、C++ coalesced worker "
        "和 buffer-pool variant 都没有 mean speedup；下一步不能重复这条路。",
        "- naive module parallelism 已经被负结果排除；下一步应该做 grouped/coalesced "
        "provider operation，并由 serving-level scheduler overlap 到 decode/queue 中。",
        "- 10 ms 是 TPOT-start gate，因为平均 p95 TPOT budget 只有 10.81 ms；"
        "但 sensitivity 显示 10 ms 下也只有部分 TPOT comparison 能赢，不能写成"
        "完整 TPOT proof。",
        "- 第 4 步复测只有在 measured residual 进入 20-40 ms 区间后才有意义；"
        "若要写 TPOT/e2e 完整 claim，则必须继续逼近或低于 10 ms，并用真实 "
        "serving run 验证。",
        "",
        "## Sources",
        "",
    ])
    for source in result["sources"]:
        lines.append(f"- `{source}`")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "steps": len(steps),
        "current_e2e": result["summary"]["current_e2e_claim"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
