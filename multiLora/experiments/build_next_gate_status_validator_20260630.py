#!/usr/bin/env python3
"""Validate whether the next execution gates can advance."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

PLAN = EXP / "next_gate_execution_plan_20260630.json"

GATE1_TRACE = EXP / "fused_overlap_provider_trace_20260630.jsonl"
GATE1_SUMMARY = EXP / "fused_overlap_provider_trace_summary_20260630.json"
GATE2_EFFECTIVE = EXP / "overlap_scheduler_effective_residual_20260630.json"
GATE3_TPOT = EXP / "token_path_tpot_gate_20260630.json"
GATE4_MATRIX_VALIDATION = (
    EXP / "real_serving_cloud_weakness_suite_20260630_fused_overlap_measured_validation.json"
)
GATE4_FINAL_VALIDATOR = EXP / "final_goal_coverage_validator_fused_overlap_20260630.json"

OUT_JSON = EXP / "next_gate_status_validator_20260630.json"
OUT_MD = EXP / "next_gate_status_validator_20260630.md"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def f2(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def find_number(data: Any, keys: list[str]) -> float | None:
    """Find the first numeric value under any candidate key."""
    if isinstance(data, dict):
        for key in keys:
            value = data.get(key)
            if isinstance(value, int | float):
                return float(value)
        for value in data.values():
            found = find_number(value, keys)
            if found is not None:
                return found
    if isinstance(data, list):
        for value in data:
            found = find_number(value, keys)
            if found is not None:
                return found
    return None


def summarize_trace(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    rtts = [
        float(row["provider_roundtrip_ms"])
        for row in rows
        if "provider_roundtrip_ms" in row
    ]
    if not rtts:
        raise ValueError(f"trace has no provider_roundtrip_ms rows: {path}")
    return {
        "source": rel(path),
        "calls": len(rtts),
        "mean_provider_roundtrip_ms": mean(rtts),
        "p50_provider_roundtrip_ms": percentile(rtts, 50),
        "p95_provider_roundtrip_ms": percentile(rtts, 95),
        "p99_provider_roundtrip_ms": percentile(rtts, 99),
    }


def summarize_gate1() -> dict[str, Any]:
    if GATE1_SUMMARY.exists():
        data = load_json(GATE1_SUMMARY)
        p95 = find_number(data, [
            "p95_provider_roundtrip_ms",
            "p95_roundtrip_ms",
            "p95_residual_ms",
            "effective_p95_residual_ms",
        ])
        return {
            "source": rel(GATE1_SUMMARY),
            "summary": data,
            "p95_residual_ms": p95,
        }
    if GATE1_TRACE.exists():
        summary = summarize_trace(GATE1_TRACE)
        return {
            "source": rel(GATE1_TRACE),
            "summary": summary,
            "p95_residual_ms": summary["p95_provider_roundtrip_ms"],
        }
    return {
        "source": None,
        "summary": None,
        "p95_residual_ms": None,
    }


def summarize_gate2() -> dict[str, Any]:
    if not GATE2_EFFECTIVE.exists():
        return {
            "source": None,
            "summary": None,
            "p95_effective_residual_ms": None,
        }
    data = load_json(GATE2_EFFECTIVE)
    p95 = find_number(data, [
        "p95_effective_residual_ms",
        "effective_p95_residual_ms",
        "p95_residual_ms",
        "p95_provider_visible_ms",
    ])
    return {
        "source": rel(GATE2_EFFECTIVE),
        "summary": data,
        "p95_effective_residual_ms": p95,
    }


def summarize_gate3() -> dict[str, Any]:
    if not GATE3_TPOT.exists():
        return {
            "source": None,
            "summary": None,
            "p95_token_residual_ms": None,
            "p95_tpot_ms": None,
            "p95_e2e_ms": None,
        }
    data = load_json(GATE3_TPOT)
    token_residual = find_number(data, [
        "p95_token_residual_ms",
        "p95_effective_token_residual_ms",
        "p95_residual_ms",
    ])
    p95_tpot = find_number(data, ["p95_tpot_ms"])
    p95_e2e = find_number(data, ["p95_e2e_ms"])
    return {
        "source": rel(GATE3_TPOT),
        "summary": data,
        "p95_token_residual_ms": token_residual,
        "p95_tpot_ms": p95_tpot,
        "p95_e2e_ms": p95_e2e,
    }


def gate_result(
    *,
    gate: int,
    name: str,
    status: str,
    threshold: str,
    observed: str,
    evidence: list[str],
    reason: str,
) -> dict[str, Any]:
    return {
        "gate": gate,
        "name": name,
        "status": status,
        "threshold": threshold,
        "observed": observed,
        "evidence": evidence,
        "reason": reason,
    }


def main() -> None:
    plan = load_json(PLAN)

    gate1 = summarize_gate1()
    gate1_p95 = gate1["p95_residual_ms"]
    gate1_pass = gate1_p95 is not None and gate1_p95 < 40.0
    gate1_status = "pass" if gate1_pass else "blocked"
    gate1_reason = (
        "measured p95 residual is below 40 ms"
        if gate1_pass
        else "missing measured fused/overlap trace or p95 residual >= 40 ms"
    )

    gate2 = summarize_gate2()
    gate2_p95 = gate2["p95_effective_residual_ms"]
    gate2_ready = gate1_pass
    gate2_pass = gate2_ready and gate2_p95 is not None and gate2_p95 <= 20.0
    gate2_status = "pass" if gate2_pass else ("blocked" if gate2_ready else "waiting")
    gate2_reason = (
        "effective p95 residual is at or below 20 ms"
        if gate2_pass
        else (
            "waiting for Gate 1"
            if not gate2_ready
            else "missing overlap/batch evidence or p95 effective residual > 20 ms"
        )
    )

    gate3 = summarize_gate3()
    gate3_p95 = gate3["p95_token_residual_ms"]
    gate3_ready = gate2_pass
    gate3_pass = gate3_ready and gate3_p95 is not None and gate3_p95 <= 10.0
    gate3_status = "pass" if gate3_pass else ("blocked" if gate3_ready else "waiting")
    gate3_reason = (
        "token-path p95 residual is at or below 10 ms"
        if gate3_pass
        else (
            "waiting for Gate 2"
            if not gate3_ready
            else "missing token-path evidence or p95 token residual > 10 ms"
        )
    )

    gate4_ready = gate1_pass and gate2_pass and gate3_pass
    matrix_valid = False
    final_complete = False
    gate4_evidence: list[str] = []
    if GATE4_MATRIX_VALIDATION.exists():
        gate4_evidence.append(rel(GATE4_MATRIX_VALIDATION))
        validation = load_json(GATE4_MATRIX_VALIDATION)
        matrix_valid = bool(validation.get("valid"))
    if GATE4_FINAL_VALIDATOR.exists():
        gate4_evidence.append(rel(GATE4_FINAL_VALIDATOR))
        final_validator = load_json(GATE4_FINAL_VALIDATOR)
        final_complete = bool(final_validator.get("overall_complete"))
    gate4_pass = gate4_ready and matrix_valid and final_complete
    gate4_status = "pass" if gate4_pass else ("blocked" if gate4_ready else "waiting")
    gate4_reason = (
        "measured matrix and final validator both pass"
        if gate4_pass
        else (
            "waiting for Gates 1-3"
            if not gate4_ready
            else "missing measured matrix validation or final validator completion"
        )
    )

    gates = [
        gate_result(
            gate=1,
            name="measured fused/co-scheduled residual gate",
            status=gate1_status,
            threshold="p95 residual < 40 ms",
            observed=f"{f2(gate1_p95)} ms",
            evidence=[gate1["source"]] if gate1["source"] else [],
            reason=gate1_reason,
        ),
        gate_result(
            gate=2,
            name="serving overlap/batch effective residual gate",
            status=gate2_status,
            threshold="effective p95 residual <= 20 ms",
            observed=f"{f2(gate2_p95)} ms",
            evidence=[gate2["source"]] if gate2["source"] else [],
            reason=gate2_reason,
        ),
        gate_result(
            gate=3,
            name="TPOT token-path residual gate",
            status=gate3_status,
            threshold="token-path p95 residual <= 10 ms",
            observed=f"{f2(gate3_p95)} ms; p95 TPOT={f2(gate3['p95_tpot_ms'])} ms; p95 e2e={f2(gate3['p95_e2e_ms'])} ms",
            evidence=[gate3["source"]] if gate3["source"] else [],
            reason=gate3_reason,
        ),
        gate_result(
            gate=4,
            name="same-matrix measured rerun",
            status=gate4_status,
            threshold="matrix valid=true and final validator overall_complete=true",
            observed=(
                f"matrix_valid={matrix_valid}; "
                f"final_complete={final_complete}"
            ),
            evidence=gate4_evidence,
            reason=gate4_reason,
        ),
    ]

    first_non_pass = next(
        (gate for gate in gates if gate["status"] != "pass"),
        None,
    )
    result = {
        "date": "2026-06-30",
        "experiment": "next_gate_status_validator",
        "overall_status": (
            "ready_for_completion_audit"
            if gate4_pass
            else "not_ready_for_gate_4"
            if not gate4_ready
            else "gate_4_ready_but_not_complete"
        ),
        "can_run_gate_4": gate4_ready,
        "can_completion_audit": gate4_pass,
        "first_non_pass_gate": first_non_pass["gate"] if first_non_pass else None,
        "gates": gates,
        "plan_source": rel(PLAN),
        "final_matrix_measured_command": plan["final_matrix_measured_command"],
    }

    lines = [
        "# Next Gate Status Validator（2026-06-30）",
        "",
        "这份 validator 检查 gates 1-4 是否已经有足够证据推进。它会优先读取真实产物；如果产物缺失，就明确标成 blocked 或 waiting。",
        "",
        "## Overall",
        "",
        "| item | value |",
        "|---|---:|",
        f"| overall status | {result['overall_status']} |",
        f"| can run gate 4 | {str(gate4_ready).lower()} |",
        f"| can completion audit | {str(gate4_pass).lower()} |",
        f"| first non-pass gate | {result['first_non_pass_gate']} |",
        "",
        "## Gates",
        "",
        "| gate | status | threshold | observed | reason |",
        "|---:|---|---|---|---|",
    ]
    for gate in gates:
        lines.append(
            f"| {gate['gate']} | {gate['status']} | {gate['threshold']} | "
            f"{gate['observed']} | {gate['reason']} |"
        )
    lines.extend([
        "",
        "## Evidence",
        "",
    ])
    for gate in gates:
        evidence = gate["evidence"] or ["missing"]
        lines.append(f"- Gate {gate['gate']}: " + ", ".join(f"`{item}`" for item in evidence))
    lines.extend([
        "",
        "## Gate 4 Command",
        "",
        "```bash",
        plan["final_matrix_measured_command"],
        "```",
        "",
    ])

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "overall_status": result["overall_status"],
        "first_non_pass_gate": result["first_non_pass_gate"],
        "can_run_gate_4": result["can_run_gate_4"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
