#!/usr/bin/env python3
"""Validate current evidence against the active all-cloud comparison goal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

REQUEST_SWEEP = EXP / "paper_ready_request_rate_sweep_a50a100_20260630.json"
DRYRUN_VALIDATION = (
    EXP / "real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun_validation.json"
)
E2E_BUDGET = EXP / "e2e_residual_budget_a50a100_20260630.json"
RESIDUAL_SENSITIVITY = EXP / "residual_gate_sensitivity_20260630.json"
COALESCED_TARGET = EXP / "coalesced_overlap_target_20260630.json"
CLOSURE = EXP / "residual_optimization_closure_20260630.json"

OUT_JSON = EXP / "final_goal_coverage_validator_20260630.json"
OUT_MD = EXP / "final_goal_coverage_validator_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def exists(path: Path) -> bool:
    return path.exists()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def status_rank(status: str) -> int:
    return {
        "pass": 0,
        "partial": 1,
        "blocked": 2,
        "missing": 3,
        "fail": 4,
    }[status]


def item(
    *,
    requirement: str,
    status: str,
    evidence: list[str],
    result: str,
    blocker: str,
) -> dict[str, Any]:
    return {
        "requirement": requirement,
        "status": status,
        "evidence": evidence,
        "result": result,
        "blocker": blocker,
    }


def list_value(data: dict[str, Any], path: list[str]) -> list[Any]:
    cur: Any = data
    for key in path:
        cur = cur.get(key, {})
    return list(cur) if isinstance(cur, list) else []


def main() -> None:
    request = load(REQUEST_SWEEP)
    dryrun = load(DRYRUN_VALIDATION)
    e2e = load(E2E_BUDGET)
    sensitivity = load(RESIDUAL_SENSITIVITY)
    coalesced = load(COALESCED_TARGET)
    closure = load(CLOSURE)

    combined = request["combined"]
    coverage = request["coverage"]
    e2e_combined = e2e["combined"]
    closure_steps = closure["steps"]
    closure_open = [
        step for step in closure_steps
        if step["status"] != "pass"
    ]
    sens_by_gate = {
        float(row["residual_ms"]): row for row in sensitivity["sensitivity"]
    }
    coalesced_neg = coalesced["negative_coalescing_evidence"]
    any_coalesced_speedup = any(float(row["speedup"]) > 1.0 for row in coalesced_neg)
    rate_rows = request["summary_by_workload_rate"]
    high_rate_rows = [row for row in rate_rows if float(row["request_rate"]) == 16.0]
    high_rate_ours = [
        float(row["mean_throughput_ours_req_s"]) for row in high_rate_rows
    ]
    high_rate_cloud = [
        max(
            float(row["mean_throughput_cache_limited_req_s"]),
            float(row["mean_throughput_hot_req_s"]),
        )
        for row in high_rate_rows
    ]
    high_rate_throughput_complete = (
        bool(high_rate_ours)
        and min(high_rate_ours) >= max(high_rate_cloud)
    )

    items = [
        item(
            requirement="full matrix design: 10/50/100 adapters, Zipf/hot-cold, r2/r4/r8/r16, cloud/edge slots 2/8",
            status="pass" if dryrun.get("valid") and dryrun["expected"] == {
                "commands": 288,
                "modes": 3,
                "scenarios": 96,
            } else "fail",
            evidence=[rel(DRYRUN_VALIDATION)],
            result=(
                f"dry-run valid={dryrun.get('valid')}, "
                f"expected commands={dryrun['expected'].get('commands')}, "
                f"scenarios={dryrun['expected'].get('scenarios')}"
            ),
            blocker="None for design coverage; actual full measured matrix still needed.",
        ),
        item(
            requirement="actual medium/large weak-scenario serving coverage",
            status="partial",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"actual merged rows={combined['rows']}, comparisons="
                f"{combined['comparisons']}; adapter_counts="
                f"{coverage['adapter_counts']}; workloads={coverage['workloads']}; "
                f"rates={coverage['request_rates']}"
            ),
            blocker=(
                "A10 exists only as a pipeline pilot and the merged performance "
                "table covers A50/A100, not full 10/50/100 performance proof."
            ),
        ),
        item(
            requirement="cloud LoRA cache limit and edge cache/prefetch are swept",
            status="pass",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"cloud slots={coverage['cloud_cache_slots']}, edge slots="
                f"{coverage['edge_cache_slots']}; mean cloud memory saved="
                f"{combined['mean_cloud_memory_saved_gib']:.2f} GiB"
            ),
            blocker="Production cache manager/prefetch still needs fused rerun, but matrix coverage is present.",
        ),
        item(
            requirement="TTFT p95 exceeds cache-limited all-cloud in weak scenarios",
            status="pass",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"{combined['ttft_p95_wins_vs_cache_limited']}/"
                f"{combined['comparisons']} wins, mean delta="
                f"{combined['mean_ttft_p95_delta_vs_cache_limited_ms']:.2f} ms"
            ),
            blocker="Uses optimized residual target, not measured fused/overlap provider residual.",
        ),
        item(
            requirement="SLO attainment improves over cache-limited cloud",
            status="partial",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"SLO positive wins={combined['slo_positive_wins_vs_cache_limited']}/"
                f"{combined['comparisons']}; mean SLO delta="
                f"{combined['mean_slo_delta_vs_cache_limited']:.3f}"
            ),
            blocker="SLO still depends on optimized residual target and does not prove e2e/TPOT.",
        ),
        item(
            requirement="TPOT/e2e performance approaches or exceeds all-cloud",
            status="blocked",
            evidence=[
                rel(E2E_BUDGET),
                rel(RESIDUAL_SENSITIVITY),
            ],
            result=(
                f"current p95 e2e wins={e2e_combined['e2e_wins_vs_cache_now']}/"
                f"{e2e_combined['scenarios']}; projected e2e wins at 20 ms="
                f"{sens_by_gate[20.0]['e2e_wins_vs_cache']}/"
                f"{sens_by_gate[20.0]['comparisons']}; projected TPOT wins at "
                f"10 ms={sens_by_gate[10.0]['tpot_wins_vs_cache']}/"
                f"{sens_by_gate[10.0]['comparisons']}"
            ),
            blocker=(
                "Measured/effective residual must reach 20-40 ms for e2e and "
                "around or below 10 ms for TPOT-start; current optimized target "
                "is 96.66 ms."
            ),
        ),
        item(
            requirement="throughput under high request rate approaches or exceeds all-cloud",
            status="pass" if high_rate_throughput_complete else "blocked",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"r16 ours throughput range={min(high_rate_ours):.2f}-"
                f"{max(high_rate_ours):.2f} req/s; cloud max range="
                f"{min(high_rate_cloud):.2f}-{max(high_rate_cloud):.2f} req/s"
            ),
            blocker="High-rate ours throughput remains below cloud; needs overlap/batch scheduler.",
        ),
        item(
            requirement="cloud GPU memory and privacy boundary",
            status="pass",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                f"mean cloud memory saved={combined['mean_cloud_memory_saved_gib']:.2f} GiB; "
                f"privacy delta={combined['mean_privacy_delta']:.1f}"
            ),
            blocker="Final implementation should still use cloud-stub/no-real-adapter activation.",
        ),
        item(
            requirement="adapter transfer/load cost reported",
            status="partial",
            evidence=[rel(REQUEST_SWEEP)],
            result=(
                "summary_by_workload_rate reports cloud load events for slots "
                "2/8 and edge hit/load effects; matrix rows include load-path fields."
            ),
            blocker="Full measured adapter transfer/load path should be rerun after fused/overlap provider.",
        ),
        item(
            requirement="residual implementation gates for final proof",
            status="blocked",
            evidence=[
                rel(CLOSURE),
                rel(COALESCED_TARGET),
            ],
            result=(
                f"open gates={len(closure_open)}/4; b8 grouped mean ->20 ms "
                "requires 72.0% hidden; b16 grouped p95 ->20 ms requires "
                "84.8% hidden; ordinary coalescing speedup>1 observed="
                f"{any_coalesced_speedup}"
            ),
            blocker=(
                "Need fused/co-scheduled resident worker or serving-level "
                "overlap/batch scheduler, then same-matrix measured rerun."
            ),
        ),
    ]

    blocking = [row for row in items if row["status"] in {"blocked", "missing", "fail"}]
    partial = [row for row in items if row["status"] == "partial"]
    result = {
        "date": "2026-06-30",
        "experiment": "final_goal_coverage_validator",
        "overall_complete": False,
        "completion_reason": (
            "The weak-scenario TTFT/SLO/privacy/memory evidence is strong, "
            "but TPOT/e2e/throughput and measured fused/overlap residual gates "
            "are not complete."
        ),
        "status_counts": {
            status: sum(1 for row in items if row["status"] == status)
            for status in ["pass", "partial", "blocked", "missing", "fail"]
        },
        "items": sorted(items, key=lambda row: status_rank(row["status"])),
        "blocking_requirements": [row["requirement"] for row in blocking],
        "partial_requirements": [row["requirement"] for row in partial],
        "source_files": [
            rel(REQUEST_SWEEP),
            rel(DRYRUN_VALIDATION),
            rel(E2E_BUDGET),
            rel(RESIDUAL_SENSITIVITY),
            rel(COALESCED_TARGET),
            rel(CLOSURE),
        ],
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Final Goal Coverage Validator（2026-06-30）",
        "",
        "这份 validator 把当前目标拆成可验收项。它的结论是：目标仍未完成；"
        "TTFT/SLO/privacy/memory 的 weak-scenario 证据已经强，但 e2e/TPOT/"
        "throughput 和 measured fused/overlap residual gate 仍阻塞最终完成。",
        "",
        "## Overall",
        "",
        "| item | value |",
        "|---|---:|",
        f"| overall complete | {str(result['overall_complete']).lower()} |",
        f"| pass | {result['status_counts']['pass']} |",
        f"| partial | {result['status_counts']['partial']} |",
        f"| blocked | {result['status_counts']['blocked']} |",
        f"| missing | {result['status_counts']['missing']} |",
        f"| fail | {result['status_counts']['fail']} |",
        "",
        "## Requirement Gates",
        "",
        "| status | requirement | result | blocker |",
        "|---|---|---|---|",
    ]
    for row in result["items"]:
        lines.append(
            f"| {row['status']} | {row['requirement']} | "
            f"{row['result']} | {row['blocker']} |"
        )

    lines.extend([
        "",
        "## Blocking Items",
        "",
    ])
    for req in result["blocking_requirements"]:
        lines.append(f"- {req}")

    lines.extend([
        "",
        "## Sources",
        "",
    ])
    for source in result["source_files"]:
        lines.append(f"- `{source}`")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "overall_complete": result["overall_complete"],
        "status_counts": result["status_counts"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
