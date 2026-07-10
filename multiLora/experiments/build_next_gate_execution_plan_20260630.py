#!/usr/bin/env python3
"""Build the executable gate plan before the final all-cloud matrix rerun."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

COVERAGE = EXP / "final_goal_coverage_validator_20260630.json"
CLOSURE = EXP / "residual_optimization_closure_20260630.json"
SENSITIVITY = EXP / "residual_gate_sensitivity_20260630.json"
COALESCED = EXP / "coalesced_overlap_target_20260630.json"
GATE2_TARGET = EXP / "gate2_overlap_scheduler_target_20260630.json"
DRYRUN = EXP / "real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun.json"
DRYRUN_VALIDATION = (
    EXP / "real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun_validation.json"
)

OUT_JSON = EXP / "next_gate_execution_plan_20260630.json"
OUT_MD = EXP / "next_gate_execution_plan_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def gate_row(
    *,
    gate: int,
    name: str,
    why: str,
    entry_evidence: list[str],
    pass_condition: str,
    run_command: str,
    expected_artifacts: list[str],
    current_status: str,
    next_unblock: str,
) -> dict[str, Any]:
    return {
        "gate": gate,
        "name": name,
        "why": why,
        "entry_evidence": entry_evidence,
        "pass_condition": pass_condition,
        "run_command": run_command,
        "expected_artifacts": expected_artifacts,
        "current_status": current_status,
        "next_unblock": next_unblock,
    }


def main() -> None:
    coverage = load(COVERAGE)
    closure = load(CLOSURE)
    sensitivity = load(SENSITIVITY)
    coalesced = load(COALESCED)
    gate2_target = load(GATE2_TARGET)
    dryrun = load(DRYRUN)
    dryrun_validation = load(DRYRUN_VALIDATION)

    blocked = coverage["blocking_requirements"]
    closure_summary = closure["summary"]
    sensitivity_by_gate = {
        float(row["residual_ms"]): row
        for row in sensitivity["sensitivity"]
    }
    current_residual_ms = float(sensitivity["current_residual_ms"])
    target_20 = sensitivity_by_gate[20.0]
    target_10 = sensitivity_by_gate[10.0]
    target_40 = sensitivity_by_gate[40.0]

    overlap_lookup = {
        (row["anchor"], float(row["target_ms"])): row
        for row in coalesced["required_overlap_rows"]
    }
    b8_20 = overlap_lookup[("b8_grouped_mean", 20.0)]
    b16_p95_20 = overlap_lookup[("b16_grouped_p95", 20.0)]
    measured_provider_p95_ms = float(
        gate2_target["source_provider"]["p95_residual_ms"]
    )
    gate2_20 = next(
        row for row in gate2_target["targets"]
        if float(row["target_effective_residual_ms"]) == 20.0
    )
    gate2_10 = next(
        row for row in gate2_target["targets"]
        if float(row["target_effective_residual_ms"]) == 10.0
    )

    matrix = dryrun["matrix"]
    final_matrix_command = (
        ".venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py "
        "--base-url http://localhost:8016 "
        "--base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
        "snapshots/c1899de289a04d12100db370d81485cdf75e47ca "
        "--adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json "
        "--prompts multiLora/experiments/gsm8k_math_prompts.jsonl "
        "--date 20260630_fused_overlap_measured "
        "--adapter-counts 10 50 100 "
        "--workloads zipf hot_cold "
        "--request-rates 2 4 8 16 "
        "--cloud-cache-slot-list 2 8 "
        "--edge-cache-slot-list 2 8 "
        "--requests 80 "
        "--max-tokens 16 "
        "--base-cloud-memory-gib 6.45 "
        "--alias-adapters "
        "--simulate-edge-cache "
        "--edge-prefetch-all "
        "--edge-residual-ttft-ms 57.71158255 "
        "--edge-overlap-scale 0.6534491151291432 "
        "--edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json"
    )
    final_matrix_dryrun_command = final_matrix_command + " --dry-run"

    gates = [
        gate_row(
            gate=1,
            name="measured fused/co-scheduled residual gate",
            why=(
                "当前 optimized residual target 是 "
                f"{f2(current_residual_ms)} ms；40 ms 时 e2e 预计只有 "
                f"{target_40['e2e_wins_vs_cache']}/"
                f"{target_40['comparisons']} wins，说明 40 ms 只是进入区间，"
                "不是最终充分条件。"
            ),
            entry_evidence=[
                rel(CLOSURE),
                rel(COALESCED),
            ],
            pass_condition=(
                "生成真实 fused/co-scheduled provider trace；p95 provider residual < 40 ms，"
                "且 trace 不是通过 edge-cost-scale projection 得到。"
            ),
            run_command=(
                "# run replay against the selected fused/co-scheduled provider path\n"
                ".venv/bin/python multiLora/experiments/run_gate1_fused_trace_replay_20260630.py"
            ),
            expected_artifacts=[
                "multiLora/experiments/gate1_fused_trace_replay_result_20260630.json",
                "multiLora/experiments/fused_overlap_provider_trace_20260630.jsonl",
                "multiLora/experiments/fused_overlap_provider_trace_summary_20260630.json",
                "multiLora/experiments/fused_overlap_provider_trace_summary_20260630.md",
            ],
            current_status="blocked: no measured fused/overlap provider trace yet",
            next_unblock="If p95 < 40 ms, run gate 2 with scheduler overlap enabled.",
        ),
        gate_row(
            gate=2,
            name="serving overlap/batch effective residual gate",
            why=(
                "20 ms residual 时 projected e2e wins 为 "
                f"{target_20['e2e_wins_vs_cache']}/{target_20['comparisons']}；"
                "这是进入第 4 步前最重要的 e2e gate。当前真实 qkv provider "
                f"p95 是 {f2(measured_provider_p95_ms)} ms，主要由网络 floor "
                "决定，因此 Gate 2 的核心是把 raw RTT overlap 成 visible wait。"
            ),
            entry_evidence=[
                rel(SENSITIVITY),
                rel(COALESCED),
                rel(GATE2_TARGET),
            ],
            pass_condition=(
                "在 serving-level overlap/batch scheduler 下，effective p95 residual <= 20 ms；"
                f"以当前 57.71 ms qkv p95 anchor 计，需要隐藏 "
                f"{float(gate2_20['required_hidden_ms']):.2f} ms / "
                f"{float(gate2_20['required_hidden_fraction']) * 100:.1f}%；"
                f"若冲 10 ms TPOT-start gate，需要隐藏 "
                f"{float(gate2_10['required_hidden_fraction']) * 100:.1f}%。"
            ),
            run_command=(
                "# rerun provider trace through the overlap/batch serving path\n"
                ".venv/bin/python multiLora/experiments/multi_adapter_request_rate_benchmark.py "
                "--mode ours_edge_owned --edge-residual-ttft-ms 57.7116 "
                "--edge-residual-tpot-ms 57.7116 "
                "--edge-overlap-ttft-lead-ms 37.7116 "
                "--edge-overlap-tpot-lead-ms 37.7116 "
                "--edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json "
                "<existing serving args>"
            ),
            expected_artifacts=[
                "multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun.json",
                "multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun_validation.json",
                "multiLora/experiments/overlap_scheduler_effective_residual_20260630.json",
                "multiLora/experiments/overlap_scheduler_effective_residual_20260630.md",
            ],
            current_status="blocked: overlap/batch scheduler evidence not measured",
            next_unblock="If effective p95 <= 20 ms, run gate 3 for token-path/TPOT.",
        ),
        gate_row(
            gate=3,
            name="TPOT token-path residual gate",
            why=(
                "10 ms residual 时 projected e2e wins 为 "
                f"{target_10['e2e_wins_vs_cache']}/{target_10['comparisons']}，"
                "但 projected TPOT wins 仍只有 "
                f"{target_10['tpot_wins_vs_cache']}/{target_10['comparisons']}；"
                "因此 10 ms 是 TPOT-start gate，不是完整 TPOT 证明。"
            ),
            entry_evidence=[
                rel(SENSITIVITY),
                rel(CLOSURE),
            ],
            pass_condition=(
                "token path 上 measured/effective p95 residual 接近或低于 10 ms；"
                "并记录 p95 TPOT、p99 TPOT、p95 e2e、p99 e2e 是否接近 all-cloud。"
            ),
            run_command=(
                "# run token-path benchmark after gates 1-2\n"
                ".venv/bin/python multiLora/experiments/<token_path_tpot_benchmark>.py "
                "--provider-trace multiLora/experiments/fused_overlap_provider_trace_20260630.jsonl "
                "--output multiLora/experiments/token_path_tpot_gate_20260630.json"
            ),
            expected_artifacts=[
                "multiLora/experiments/token_path_tpot_gate_20260630.json",
                "multiLora/experiments/token_path_tpot_gate_20260630.md",
            ],
            current_status="blocked: TPOT still unproven by measured serving data",
            next_unblock="If token residual is near 10 ms, run gate 4 full matrix.",
        ),
        gate_row(
            gate=4,
            name="same-matrix measured rerun",
            why=(
                "当前矩阵设计已通过 dry-run validation："
                f"commands={dryrun_validation['expected']['commands']}，"
                f"scenarios={dryrun_validation['expected']['scenarios']}；"
                "但最终必须用 gates 1-3 的 measured residual 替换 96.66 ms projection。"
            ),
            entry_evidence=[
                rel(DRYRUN),
                rel(DRYRUN_VALIDATION),
                rel(COVERAGE),
            ],
            pass_condition=(
                "同一 10/50/100、Zipf/hot-cold、r2/r4/r8/r16、cloud/edge slots 2/8 "
                "矩阵用 measured fused/overlap trace 跑完；final validator 中 blocked=0，"
                "且 TTFT、TPOT/e2e、throughput、SLO、p95/p99、memory、load、privacy 全部有表。"
            ),
            run_command=final_matrix_command,
            expected_artifacts=[
                "multiLora/experiments/real_serving_cloud_weakness_suite_20260630_fused_overlap_measured.json",
                "multiLora/experiments/real_serving_cloud_weakness_suite_20260630_fused_overlap_measured_validation.json",
                "multiLora/experiments/paper_ready_request_rate_sweep_fused_overlap_20260630.md",
                "multiLora/experiments/final_goal_coverage_validator_fused_overlap_20260630.md",
            ],
            current_status="waiting: gates 1-3 are not met",
            next_unblock="If final validator has blocked=0, the active goal can be completion-audited.",
        ),
    ]

    result = {
        "date": "2026-06-30",
        "experiment": "next_gate_execution_plan",
        "overall_status": "not_ready_for_gate_4",
        "blocked_requirements": blocked,
        "current_summary": {
            "ttft_p95_wins_vs_cache_limited": closure_summary[
                "current_ttft_claim"
            ],
            "current_residual_ms": current_residual_ms,
            "projected_e2e_wins_at_20ms": (
                f"{target_20['e2e_wins_vs_cache']}/{target_20['comparisons']}"
            ),
            "projected_tpot_wins_at_10ms": (
                f"{target_10['tpot_wins_vs_cache']}/{target_10['comparisons']}"
            ),
            "final_matrix_expected_commands": matrix["expected_commands"],
            "final_matrix_expected_scenarios": dryrun_validation["expected"][
                "scenarios"
            ],
        },
        "gates": gates,
        "final_matrix_dryrun_command": final_matrix_dryrun_command,
        "final_matrix_measured_command": final_matrix_command,
        "sources": [
            rel(COVERAGE),
            rel(CLOSURE),
            rel(SENSITIVITY),
            rel(COALESCED),
            rel(GATE2_TARGET),
            rel(DRYRUN),
            rel(DRYRUN_VALIDATION),
        ],
    }

    lines = [
        "# Next Gate Execution Plan（2026-06-30）",
        "",
        "这份计划把第 4 步完整复跑前的阻塞项转成可执行 gate。当前状态不是缺矩阵，而是 gates 1-3 还没有 measured fused/overlap 证据；因此第 4 步只能先保留为待触发命令。",
        "",
        "## 当前状态",
        "",
        "| item | value |",
        "|---|---:|",
        f"| overall status | {result['overall_status']} |",
        f"| current residual | {f2(current_residual_ms)} ms |",
        f"| projected e2e wins at 20 ms | {result['current_summary']['projected_e2e_wins_at_20ms']} |",
        f"| projected TPOT wins at 10 ms | {result['current_summary']['projected_tpot_wins_at_10ms']} |",
        f"| final matrix commands | {matrix['expected_commands']} |",
        f"| final matrix scenarios | {dryrun_validation['expected']['scenarios']} |",
        "",
        "## Gate Plan",
        "",
        "| gate | name | pass condition | current status |",
        "|---:|---|---|---|",
    ]
    for gate in gates:
        lines.append(
            f"| {gate['gate']} | {gate['name']} | {gate['pass_condition']} | "
            f"{gate['current_status']} |"
        )

    lines.extend([
        "",
        "## Gate Commands",
        "",
    ])
    for gate in gates:
        lines.extend([
            f"### Gate {gate['gate']}: {gate['name']}",
            "",
            gate["why"],
            "",
            "```bash",
            gate["run_command"],
            "```",
            "",
            "Expected artifacts:",
        ])
        lines.extend(f"- `{artifact}`" for artifact in gate["expected_artifacts"])
        lines.extend([
            "",
            f"Next unblock: {gate['next_unblock']}",
            "",
        ])

    lines.extend([
        "## Final Matrix Dry Run Command",
        "",
        "```bash",
        final_matrix_dryrun_command,
        "```",
        "",
        "## Sources",
        "",
    ])
    lines.extend(f"- `{source}`" for source in result["sources"])
    lines.append("")

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "overall_status": result["overall_status"],
        "gates": len(gates),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
