#!/usr/bin/env python3
"""Build readiness status for the Gate 2 A10 hot-cold weak-scenario run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

DRYRUN = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun.json"
)
DRYRUN_VALIDATION = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun_validation.json"
)
RUNBOOK = EXP / "gate2_a10_hotcold_r8_weak_scenario_runbook_20260630.md"

OUT_JSON = EXP / "gate2_a10_hotcold_r8_weak_readiness_20260630.json"
OUT_MD = EXP / "gate2_a10_hotcold_r8_weak_readiness_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def build(args: argparse.Namespace) -> dict[str, Any]:
    dryrun = load(DRYRUN)
    validation = load(DRYRUN_VALIDATION)
    blockers = []
    if not validation.get("valid"):
        blockers.append("dry-run validation is not valid")
    if args.port_8016_http_code == "200":
        blockers.append("port 8016 is already occupied by a running server")
    if args.gpu3_memory_used_mib > args.max_allowed_memory_mib:
        blockers.append(
            f"GPU 3 memory used {args.gpu3_memory_used_mib} MiB exceeds "
            f"{args.max_allowed_memory_mib} MiB"
        )
    if args.gpu3_utilization_pct > args.max_allowed_utilization_pct:
        blockers.append(
            f"GPU 3 utilization {args.gpu3_utilization_pct}% exceeds "
            f"{args.max_allowed_utilization_pct}%"
        )
    if args.blocking_process:
        blockers.append(f"blocking process: {args.blocking_process}")

    return {
        "date": "2026-06-30",
        "experiment": "gate2_a10_hotcold_r8_weak_readiness",
        "ready_to_run_measured": not blockers,
        "blockers": blockers,
        "remote_status": {
            "host": args.host,
            "gpu_index": 3,
            "gpu3_memory_used_mib": args.gpu3_memory_used_mib,
            "gpu3_utilization_pct": args.gpu3_utilization_pct,
            "port_8016_http_code": args.port_8016_http_code,
            "blocking_process": args.blocking_process,
            "max_allowed_memory_mib": args.max_allowed_memory_mib,
            "max_allowed_utilization_pct": args.max_allowed_utilization_pct,
        },
        "dryrun": {
            "path": rel(DRYRUN),
            "commands": len(dryrun.get("commands", [])),
            "expected_commands": dryrun["matrix"]["expected_commands"],
            "validation": rel(DRYRUN_VALIDATION),
            "validation_valid": validation.get("valid"),
        },
        "next_commands": {
            "runbook": rel(RUNBOOK),
            "server": (
                "Start the max-loras=16 runtime LoRA server from the runbook "
                "when GPU 3 is idle."
            ),
            "measured_run": (
                "Run the A10 hot-cold r8 measured suite from the runbook, then "
                "validate the measured suite JSON."
            ),
        },
    }


def write_md(result: dict[str, Any]) -> None:
    status = "ready" if result["ready_to_run_measured"] else "blocked"
    remote = result["remote_status"]
    lines = [
        "# Gate 2 A10 Hot-Cold R8 Readiness（2026-06-30）",
        "",
        f"Status: `{status}`",
        "",
        "## Remote Status",
        "",
        "| item | value |",
        "|---|---:|",
        f"| host | {remote['host']} |",
        f"| GPU 3 memory used | {remote['gpu3_memory_used_mib']} MiB |",
        f"| GPU 3 utilization | {remote['gpu3_utilization_pct']}% |",
        f"| port 8016 HTTP | {remote['port_8016_http_code']} |",
        "",
        "## Blockers",
        "",
    ]
    if result["blockers"]:
        lines.extend(f"- {blocker}" for blocker in result["blockers"])
    else:
        lines.append("- none")
    lines.extend([
        "",
        "## Dry-Run Evidence",
        "",
        f"- dry-run: `{result['dryrun']['path']}`",
        f"- validation: `{result['dryrun']['validation']}`",
        f"- commands: {result['dryrun']['commands']}",
        f"- validation valid: {result['dryrun']['validation_valid']}",
        "",
        "## Next",
        "",
        f"Use `{result['next_commands']['runbook']}` when status becomes `ready`.",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.8")
    parser.add_argument("--gpu3-memory-used-mib", type=int, required=True)
    parser.add_argument("--gpu3-utilization-pct", type=int, required=True)
    parser.add_argument("--port-8016-http-code", required=True)
    parser.add_argument("--blocking-process", default="")
    parser.add_argument("--max-allowed-memory-mib", type=int, default=2048)
    parser.add_argument("--max-allowed-utilization-pct", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    result = build(parse_args())
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_md(result)
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "ready_to_run_measured": result["ready_to_run_measured"],
        "blockers": result["blockers"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
