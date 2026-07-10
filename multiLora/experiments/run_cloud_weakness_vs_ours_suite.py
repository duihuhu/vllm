#!/usr/bin/env python3
"""Run the all-cloud weakness vs edge-owned LoRA proxy suite.

The goal of this suite is to make the final evaluation shape repeatable:
adapter-count sweep, Zipf hot/cold switching, request-rate sweep, limited
cloud LoRA cache, edge-owned adapter cache, and common TTFT/SLO/memory/privacy
metrics. The current backend is the trace-level proxy in
cloud_weakness_vs_ours_scheduler_sim.py; a real vLLM benchmark can later reuse
the same scenario matrix and summary schema.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any


@dataclass(frozen=True)
class SuiteCase:
    name: str
    our_mode: str
    cloud_workers: int
    cloud_load_ms: float | None
    cloud_load_label: str


DEFAULT_CASES = [
    SuiteCase(
        name="current_measured_cloudw4_cloudload100",
        our_mode="current_measured",
        cloud_workers=4,
        cloud_load_ms=100.0,
        cloud_load_label="100ms",
    ),
    SuiteCase(
        name="current_measured_cloudw4_cloudload500",
        our_mode="current_measured",
        cloud_workers=4,
        cloud_load_ms=500.0,
        cloud_load_label="500ms",
    ),
    SuiteCase(
        name="current_measured_cloudw4_measured_load",
        our_mode="current_measured",
        cloud_workers=4,
        cloud_load_ms=None,
        cloud_load_label="measured_peft_load",
    ),
    SuiteCase(
        name="optimized_target_cloudw4_cloudload100",
        our_mode="optimized_target",
        cloud_workers=4,
        cloud_load_ms=100.0,
        cloud_load_label="100ms",
    ),
    SuiteCase(
        name="optimized_target_cloudw4_cloudload500",
        our_mode="optimized_target",
        cloud_workers=4,
        cloud_load_ms=500.0,
        cloud_load_label="500ms",
    ),
    SuiteCase(
        name="optimized_target_cloudw4_measured_load",
        our_mode="optimized_target",
        cloud_workers=4,
        cloud_load_ms=None,
        cloud_load_label="measured_peft_load",
    ),
    SuiteCase(
        name="provider_gap_grouped_mean_cloudw4_cloudload100",
        our_mode="provider_gap_grouped_mean",
        cloud_workers=4,
        cloud_load_ms=100.0,
        cloud_load_label="100ms",
    ),
    SuiteCase(
        name="provider_gap_grouped_mean_cloudw4_cloudload500",
        our_mode="provider_gap_grouped_mean",
        cloud_workers=4,
        cloud_load_ms=500.0,
        cloud_load_label="500ms",
    ),
    SuiteCase(
        name="provider_gap_grouped_p95_cloudw4_cloudload100",
        our_mode="provider_gap_grouped_p95",
        cloud_workers=4,
        cloud_load_ms=100.0,
        cloud_load_label="100ms",
    ),
    SuiteCase(
        name="provider_gap_grouped_p95_cloudw4_cloudload500",
        our_mode="provider_gap_grouped_p95",
        cloud_workers=4,
        cloud_load_ms=500.0,
        cloud_load_label="500ms",
    ),
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def policy_row(scenario: dict[str, Any], policy: str) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"] == policy:
            return row
    raise KeyError(policy)


def ours_row(scenario: dict[str, Any]) -> dict[str, Any]:
    for row in scenario["rows"]:
        if row["policy"].startswith("ours_edge_owned"):
            return row
    raise KeyError("ours_edge_owned")


def summarize_case(path: Path, case: SuiteCase) -> dict[str, Any]:
    data = load_json(path)
    scenarios = data["scenarios"]
    comparisons = [s["comparison"]["ours_vs_cloud_cache_limited"]
                   for s in scenarios]
    hot_comparisons = [s["comparison"]["ours_vs_cloud_hot"]
                       for s in scenarios]
    cloud_limited_rows = [
        policy_row(s, "all_cloud_cache_limited_lru") for s in scenarios
    ]
    our_rows = [ours_row(s) for s in scenarios]
    return {
        "case": case.name,
        "our_mode": case.our_mode,
        "cloud_workers": case.cloud_workers,
        "cloud_load_label": case.cloud_load_label,
        "output": str(path),
        "scenarios": len(scenarios),
        "p95_wins_vs_cache_limited_cloud": sum(
            1 for item in comparisons if item["ours_better_p95"]
        ),
        "slo_wins_vs_cache_limited_cloud": sum(
            1 for item in comparisons if item["ours_better_slo"]
        ),
        "mean_p95_delta_vs_cache_limited_cloud_ms": mean(
            item["p95_ttft_delta_ms"] for item in comparisons
        ),
        "worst_p95_delta_vs_cache_limited_cloud_ms": max(
            item["p95_ttft_delta_ms"] for item in comparisons
        ),
        "mean_p95_delta_vs_hot_cloud_ms": mean(
            item["p95_ttft_delta_ms"] for item in hot_comparisons
        ),
        "mean_slo_delta_vs_cache_limited_cloud": mean(
            item["slo_delta"] for item in comparisons
        ),
        "mean_cloud_adapter_memory_saved_gib": mean(
            item["cloud_adapter_memory_saved_gib"] for item in comparisons
        ),
        "privacy_exposure_delta": comparisons[0]["privacy_exposure_delta"],
        "mean_cloud_limited_cache_hit_rate": mean(
            row["cache_hit_rate"] for row in cloud_limited_rows
        ),
        "mean_our_cache_hit_rate": mean(row["cache_hit_rate"] for row in our_rows),
        "cloud_adapter_load_events": sum(
            row["adapter_load_events"] for row in cloud_limited_rows
        ),
        "our_adapter_load_events": sum(
            row["adapter_load_events"] for row in our_rows
        ),
    }


def build_command(
    *,
    case: SuiteCase,
    args: argparse.Namespace,
    output: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(args.repo) / "cloud_weakness_vs_ours_scheduler_sim.py"),
        "--repo",
        args.repo,
        "--output",
        str(output),
        "--requests",
        str(args.requests),
        "--adapter-counts",
        *(str(value) for value in args.adapter_counts),
        "--arrival-rates",
        *(str(value) for value in args.arrival_rates),
        "--cloud-cache-slots",
        str(args.cloud_cache_slots),
        "--edge-cache-slots",
        str(args.edge_cache_slots),
        "--cloud-workers",
        str(case.cloud_workers),
        "--edge-workers",
        str(args.edge_workers),
        "--our-mode",
        case.our_mode,
        "--ttft-slo-ms",
        str(args.ttft_slo_ms),
        "--tpot-slo-ms",
        str(args.tpot_slo_ms),
        "--seed",
        str(args.seed),
    ]
    if case.cloud_load_ms is not None:
        command.extend(["--cloud-load-ms-override", str(case.cloud_load_ms)])
    return command


def display_command(command: list[str]) -> str:
    portable = list(command)
    if portable and portable[0] == sys.executable:
        portable[0] = ".venv/bin/python"
    return " ".join(portable)


def markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"# Cloud Weakness vs Ours Suite Summary ({summary['date']})",
        "",
        "## Scope",
        "",
        (
            "This suite is the repeatable proxy entry point for proving whether "
            "edge-owned LoRA can approach hot-cache all-cloud and beat "
            "cache-limited all-cloud under multi-adapter pressure."
        ),
        "",
        "| dimension | value |",
        "|---|---|",
        f"| adapter counts | {summary['scenario_matrix']['adapter_counts']} |",
        f"| arrival rates | {summary['scenario_matrix']['arrival_rates']} req/s |",
        f"| cloud cache slots | {summary['scenario_matrix']['cloud_cache_slots']} |",
        f"| edge cache slots | {summary['scenario_matrix']['edge_cache_slots']} |",
        f"| requests/scenario | {summary['scenario_matrix']['requests']} |",
        "",
        "## Results",
        "",
        (
            "| case | p95 delta vs cache-limited cloud | p95 wins | "
            "SLO wins | p95 delta vs hot cloud | cloud memory saved | "
            "privacy delta |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["cases"]:
        lines.append(
            "| {case} | {p95:.2f} ms | {p95_wins}/{scenarios} | "
            "{slo_wins}/{scenarios} | {hot:.2f} ms | {mem:.2f} GiB | "
            "{privacy:.1f} |".format(
                case=row["case"],
                p95=row["mean_p95_delta_vs_cache_limited_cloud_ms"],
                p95_wins=row["p95_wins_vs_cache_limited_cloud"],
                slo_wins=row["slo_wins_vs_cache_limited_cloud"],
                scenarios=row["scenarios"],
                hot=row["mean_p95_delta_vs_hot_cloud_ms"],
                mem=row["mean_cloud_adapter_memory_saved_gib"],
                privacy=row["privacy_exposure_delta"],
            )
        )
    lines.extend([
        "",
        "## Reading",
        "",
        "- Negative p95 delta means ours is faster than cache-limited all-cloud.",
        (
            "- Hot-cache all-cloud remains the raw latency upper bound; "
            "positive delta against it is expected until remote LoRA RTT is "
            "fully hidden or overlapped."
        ),
        (
            "- Current measured cases indicate what the existing prototype can "
            "claim. Optimized target cases indicate the next implementation "
            "target after fused codec, persistent workers, grouped encode, and "
            "request-rate serving are implemented."
        ),
        (
            "- Provider-gap grouped cases use the real edge request-rate gap "
            "analysis as a more conservative grouped/fused target anchor."
        ),
    ])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output-dir", default="multiLora/experiments")
    parser.add_argument("--date", default="20260629")
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--adapter-counts", type=int, nargs="+",
                        default=[10, 50, 100])
    parser.add_argument("--arrival-rates", type=float, nargs="+",
                        default=[2.0, 4.0, 8.0, 16.0])
    parser.add_argument("--cloud-cache-slots", type=int, default=8)
    parser.add_argument("--edge-cache-slots", type=int, default=128)
    parser.add_argument("--edge-workers", type=int, default=1)
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_summaries: list[dict[str, Any]] = []
    commands: list[list[str]] = []
    for case in DEFAULT_CASES:
        output = output_dir / f"cloud_weakness_suite_{case.name}_{args.date}.json"
        command = build_command(case=case, args=args, output=output)
        commands.append(command)
        if not args.dry_run:
            subprocess.run(command, check=True)
            case_summaries.append(summarize_case(output, case))

    summary = {
        "benchmark": "cloud_weakness_vs_ours_suite",
        "date": args.date,
        "scenario_matrix": {
            "adapter_counts": args.adapter_counts,
            "arrival_rates": args.arrival_rates,
            "requests": args.requests,
            "cloud_cache_slots": args.cloud_cache_slots,
            "edge_cache_slots": args.edge_cache_slots,
            "edge_workers": args.edge_workers,
            "ttft_slo_ms": args.ttft_slo_ms,
            "tpot_slo_ms": args.tpot_slo_ms,
        },
        "cases": case_summaries,
        "commands": [display_command(command) for command in commands],
        "caveat": (
            "This is a trace-level proxy suite, not the final production vLLM "
            "request-rate benchmark."
        ),
    }
    summary_path = output_dir / f"cloud_weakness_vs_ours_suite_summary_{args.date}.json"
    markdown_path = output_dir / f"cloud_weakness_vs_ours_suite_summary_{args.date}.md"
    if not args.dry_run:
        write_json(summary_path, summary)
        markdown_path.write_text(markdown_summary(summary), encoding="utf-8")

    print(json.dumps({
        "dry_run": args.dry_run,
        "cases": len(DEFAULT_CASES),
        "summary": str(summary_path),
        "markdown": str(markdown_path),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
