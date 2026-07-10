#!/usr/bin/env python3
"""Run or convert a Gate 1 fused/overlap trace replay benchmark."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

DEFAULT_REPLAY_JSON = EXP / "gate1_fused_trace_replay_result_20260630.json"
DEFAULT_DECISION_TRACE = EXP / "gate1_replay_decisions_20260630.json"
DEFAULT_PROVIDER_TRACE = EXP / "fused_overlap_provider_trace_20260630.jsonl"
DEFAULT_SUMMARY_JSON = EXP / "fused_overlap_provider_trace_summary_20260630.json"
DEFAULT_SUMMARY_MD = EXP / "fused_overlap_provider_trace_summary_20260630.md"
DEFAULT_DRYRUN_JSON = EXP / "gate1_fused_trace_replay_dryrun_20260630.json"
DEFAULT_SCHEDULER_TRACE = (
    EXP / "cloud_weakness_suite_current_measured_cloudw4_cloudload500_20260629.json"
)
DEFAULT_MIXED_WIRE_PLAN = EXP / "mixed_precision_plan_20260626.json"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_replay_trace(
    *,
    source_trace: Path,
    policy: str,
    output_trace: Path,
) -> dict[str, Any]:
    """Make a trace compatible with remote_lora_trace_replay_client.py."""
    data = load_json(source_trace)
    if isinstance(data.get("rows"), list):
        return {
            "trace": rel(source_trace),
            "converted": False,
            "policies": [
                str(row.get("policy"))
                for row in data["rows"]
                if isinstance(row, dict) and row.get("policy") is not None
            ],
        }

    extracted_rows = []
    for scenario_index, scenario in enumerate(data.get("scenarios", [])):
        for row in scenario.get("rows", []):
            if row.get("policy") != policy:
                continue
            extracted = dict(row)
            decisions = []
            for decision in row.get("sample_decisions", []):
                item = dict(decision)
                item.setdefault("precision", "sensitivity_balanced")
                if "slo_hit" not in item:
                    item["slo_hit"] = bool(
                        item.get("slo_ttft_hit", item.get("slo_tpot_hit", False))
                    )
                decisions.append(item)
            extracted["sample_decisions"] = decisions
            extracted["source_scenario_index"] = scenario_index
            extracted["source_scenario"] = scenario.get("scenario", {})
            extracted_rows.append(extracted)
    if not extracted_rows:
        raise ValueError(
            f"policy {policy!r} not found in {source_trace}; cannot build "
            "replay-compatible trace"
        )

    converted = {
        "benchmark": "gate1_replay_decision_trace",
        "source_trace": rel(source_trace),
        "rows": extracted_rows,
    }
    output_trace.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "trace": rel(output_trace),
        "converted": True,
        "source_trace": rel(source_trace),
        "policies": [policy],
        "rows": len(extracted_rows),
    }


def portable(command: list[str]) -> str:
    shown = list(command)
    if shown and shown[0] == sys.executable:
        shown[0] = ".venv/bin/python"
    shown = [
        rel(Path(item)) if item.startswith(str(ROOT)) else item
        for item in shown
    ]
    return " ".join(shown)


def replay_command(args: argparse.Namespace) -> list[str]:
    replay_trace = args.prepared_scheduler_trace or args.scheduler_trace
    command = [
        sys.executable,
        "multiLora/experiments/remote_lora_trace_replay_client.py",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--trace",
        replay_trace,
        "--policy",
        args.policy,
        "--limit",
        str(args.limit),
        "--hidden-size",
        str(args.hidden_size),
        "--rank",
        str(args.rank),
        "--batch",
        str(args.batch),
        "--block-size",
        str(args.block_size),
        "--balanced-wire-dtype",
        args.balanced_wire_dtype,
        "--seed",
        str(args.seed),
        "--output",
        args.output_replay_json,
    ]
    if args.out_size is not None:
        command.extend(["--out-size", str(args.out_size)])
    if args.mixed_wire_plan:
        command.extend(["--mixed-wire-plan", args.mixed_wire_plan])
    return command


def convert_replay_to_provider_trace(
    *,
    replay_json: Path,
    output_trace: Path,
) -> dict[str, Any]:
    data = load_json(replay_json)
    rows = list(data.get("rows", []))
    if not rows:
        raise ValueError(f"replay result has no rows: {replay_json}")

    out_rows = []
    for index, row in enumerate(rows):
        roundtrip_ms = float(row["roundtrip_ms"])
        out_rows.append({
            "request_id": int(row.get("request_id", index)),
            "provider_roundtrip_ms": roundtrip_ms,
            "roundtrip_ms": roundtrip_ms,
            "compute_ms": float(row.get("compute_ms", 0.0)),
            "decode_ms": float(row.get("decode_ms", 0.0)),
            "encode_ms": float(row.get("encode_ms", 0.0)),
            "gemm_ms": float(row.get("gemm_ms", 0.0)),
            "request_payload_bytes": int(row.get("activation_bytes", 0)),
            "response_payload_bytes": int(row.get("delta_bytes", 0)),
            "activation_payload_bytes": int(row.get("activation_bytes", 0)),
            "delta_bytes": int(row.get("delta_bytes", 0)),
            "backend": str(row.get("backend", "")),
            "wire_dtype": str(row.get("wire_dtype", "")),
            "scheduler_precision": str(row.get("scheduler_precision", "")),
            "cache_hit": bool(row.get("cache_hit", False)),
            "source_replay_json": rel(replay_json),
        })

    output_trace.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True)
                  for row in out_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "rows": len(out_rows),
        "output_trace": rel(output_trace),
        "source_replay_json": rel(replay_json),
    }


def summary_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "multiLora/experiments/build_gate1_provider_trace_summary_20260630.py",
        "--trace",
        args.output_provider_trace,
        "--output-json",
        args.output_summary_json,
        "--output-md",
        args.output_summary_md,
        "--threshold-ms",
        str(args.threshold_ms),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9040)
    parser.add_argument("--scheduler-trace", default=str(DEFAULT_SCHEDULER_TRACE))
    parser.add_argument("--prepared-scheduler-trace", default="")
    parser.add_argument("--decision-trace-output", default=str(DEFAULT_DECISION_TRACE))
    parser.add_argument("--policy", default="ours_edge_owned_current_measured")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--out-size", type=int)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=28)
    parser.add_argument("--balanced-wire-dtype",
                        default="mixed_balanced_grouped_current")
    parser.add_argument("--mixed-wire-plan", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threshold-ms", type=float, default=40.0)
    parser.add_argument("--input-replay-json")
    parser.add_argument("--output-replay-json", default=str(DEFAULT_REPLAY_JSON))
    parser.add_argument("--output-provider-trace",
                        default=str(DEFAULT_PROVIDER_TRACE))
    parser.add_argument("--output-summary-json", default=str(DEFAULT_SUMMARY_JSON))
    parser.add_argument("--output-summary-md", default=str(DEFAULT_SUMMARY_MD))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replay_json = Path(args.input_replay_json or args.output_replay_json)
    provider_trace = Path(args.output_provider_trace)
    prepared_trace = prepare_replay_trace(
        source_trace=Path(args.scheduler_trace),
        policy=args.policy,
        output_trace=Path(args.decision_trace_output),
    )
    if prepared_trace["converted"]:
        args.prepared_scheduler_trace = str(Path(args.decision_trace_output))
    replay_cmd = replay_command(args)
    summary_cmd = summary_command(args)

    if args.dry_run:
        result = {
            "benchmark": "gate1_fused_trace_replay",
            "dry_run": True,
            "preconditions": [
                (
                    "Jetson must run a fused/co-scheduled provider worker "
                    f"reachable at {args.host}:{args.port}."
                ),
                (
                    "The worker response must use the existing persistent "
                    "worker frame protocol so remote_lora_trace_replay_client.py "
                    "can record rows[].roundtrip_ms."
                ),
                (
                    "After replay, this wrapper converts rows[].roundtrip_ms to "
                    "provider_roundtrip_ms JSONL and runs Gate 1 summary."
                ),
            ],
            "replay_command": portable(replay_cmd),
            "prepared_trace": prepared_trace,
            "convert": {
                "input_replay_json": rel(replay_json),
                "output_provider_trace": rel(provider_trace),
            },
            "summary_command": portable(summary_cmd),
            "expected_outputs": [
                rel(Path(args.output_replay_json)),
                rel(provider_trace),
                rel(Path(args.output_summary_json)),
                rel(Path(args.output_summary_md)),
            ],
        }
        DEFAULT_DRYRUN_JSON.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(json.dumps({
            "dry_run": True,
            "output": rel(DEFAULT_DRYRUN_JSON),
        }, ensure_ascii=False, sort_keys=True))
        return

    if args.input_replay_json is None:
        if prepared_trace["converted"]:
            print(json.dumps({
                "prepared_trace": prepared_trace,
            }, ensure_ascii=False, sort_keys=True), flush=True)
        subprocess.run(replay_cmd, check=True)
    conversion = convert_replay_to_provider_trace(
        replay_json=replay_json,
        output_trace=provider_trace,
    )
    subprocess.run(summary_cmd, check=True)
    print(json.dumps({
        "dry_run": False,
        "conversion": conversion,
        "summary_json": rel(Path(args.output_summary_json)),
        "summary_md": rel(Path(args.output_summary_md)),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
