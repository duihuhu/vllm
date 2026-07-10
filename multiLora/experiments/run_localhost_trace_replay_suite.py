#!/usr/bin/env python3
"""Run a localhost trace replay matrix against the persistent LoRA worker."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


POLICIES = [
    ("fixed_int8", "edge_hot_prefetch_int8_batch4"),
    ("fixed_int4", "edge_hot_prefetch_int4_batch4"),
    ("ours_dynamic", "ours_dynamic_slo_quality"),
]


def wait_for_listening(server: subprocess.Popen[str],
                       timeout_s: float = 15.0) -> list[str]:
    deadline = time.time() + timeout_s
    lines = []
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited early: {server.poll()}")
        if server.stdout is None:
            raise RuntimeError("server stdout was not captured")
        line = server.stdout.readline()
        if line:
            lines.append(line.rstrip())
            if '"event": "listening"' in line:
                return lines
        else:
            time.sleep(0.1)
    raise RuntimeError("server did not report listening")


def run_case(args: argparse.Namespace, batch: int, policy_label: str,
             trace_policy: str, port: int) -> dict[str, Any]:
    output = args.output_dir / (
        f"remote_lora_trace_replay_localhost_{policy_label}_b{batch}_"
        f"{args.limit}_20260626.json"
    )
    server_cmd = [
        sys.executable,
        str(args.server),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    server = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        server_stdout_lines = wait_for_listening(server)
        cmd = [
            sys.executable,
            str(args.client),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--trace",
            str(args.trace),
            "--policy",
            trace_policy,
            "--limit",
            str(args.limit),
            "--hidden-size",
            str(args.hidden_size),
            "--rank",
            str(args.rank),
            "--batch",
            str(batch),
            "--block-size",
            str(args.block_size),
            "--balanced-wire-dtype",
            "int8",
            "--output",
            str(output),
        ]
        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
        server.wait(timeout=10)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)

    data = json.loads(output.read_text(encoding="utf-8"))
    return {
        "batch": batch,
        "policy": policy_label,
        "trace_policy": trace_policy,
        "output": str(output),
        "client_stdout": completed.stdout.strip(),
        "server_stdout": "\n".join(
            server_stdout_lines
            + ((server.stdout.read() if server.stdout else "").splitlines())
        ).strip(),
        "server_stderr": (server.stderr.read() if server.stderr else "").strip(),
        "summary": data["summary"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--client", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=28)
    parser.add_argument("--base-port", type=int, default=19500)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    port = args.base_port
    for batch in args.batches:
        for policy_label, trace_policy in POLICIES:
            row = run_case(args, batch, policy_label, trace_policy, port)
            rows.append(row)
            print(json.dumps({
                "batch": batch,
                "policy": policy_label,
                "mean_roundtrip_ms": row["summary"]["mean_roundtrip_ms"],
                "p95_roundtrip_ms": row["summary"]["p95_roundtrip_ms"],
                "mean_compute_ms": row["summary"]["mean_compute_ms"],
                "mean_activation_bytes": row["summary"]["mean_activation_bytes"],
            }, sort_keys=True), flush=True)
            port += 1

    result = {
        "benchmark": "remote_lora_trace_replay_localhost_suite",
        "date": "2026-06-26",
        "scenario": {
            "batches": args.batches,
            "limit": args.limit,
            "hidden_size": args.hidden_size,
            "rank": args.rank,
            "block_size": args.block_size,
        },
        "rows": rows,
    }
    args.summary_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"summary_output": str(args.summary_output)}, sort_keys=True))


if __name__ == "__main__":
    main()
