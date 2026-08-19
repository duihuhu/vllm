#!/usr/bin/env python3
"""Measure exact framed payload transfer through the real Edge RPC worker."""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

from experiment_common import (
    RAW_ROOT,
    ensure_layout,
    percentile,
    utc_timestamp,
    write_json,
)


def _measure(
    host: str, port: int, payload: bytes, timeout_s: float
) -> dict[str, object]:
    try:
        from vllm_omni.diffusion.lora import edge_dit_lora_wire as wire
    except ModuleNotFoundError:
        import sys

        edge_runtime = Path(__file__).parent / "edge_runtime"
        sys.path.insert(0, str(edge_runtime))
        import edge_dit_lora_wire as wire

    started_ns = time.monotonic_ns()
    socket_started_ns = time.monotonic_ns()
    connection = socket.create_connection((host, port), timeout=timeout_s)
    connect_ms = (time.monotonic_ns() - socket_started_ns) / 1_000_000
    connection.settimeout(timeout_s)
    try:
        header_started_ns = time.monotonic_ns()
        wire.send_frame(connection, b'{"op":"transport_ping"}')
        header_send_ms = (time.monotonic_ns() - header_started_ns) / 1_000_000
        payload_started_ns = time.monotonic_ns()
        wire.send_frame(connection, payload)
        payload_send_ms = (time.monotonic_ns() - payload_started_ns) / 1_000_000
        response_started_ns = time.monotonic_ns()
        response = json.loads(wire.recv_frame(connection).decode("utf-8"))
        response_receive_ms = (time.monotonic_ns() - response_started_ns) / 1_000_000
    finally:
        connection.close()
    elapsed_ms = (time.monotonic_ns() - started_ns) / 1_000_000
    if not response.get("ok") or int(response.get("request_bytes", -1)) != len(payload):
        raise RuntimeError(f"edge transport response failed validation: {response}")
    return {
        "success": True,
        "connect_ms": connect_ms,
        "header_send_ms": header_send_ms,
        "payload_send_ms": payload_send_ms,
        "response_receive_ms": response_receive_ms,
        "elapsed_ms": elapsed_ms,
        "edge_response": response,
        "effective_payload_goodput_mbps": (
            len(payload) * 8 / (payload_send_ms / 1000.0) / 1_000_000
            if payload_send_ms > 0
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--payload-bytes", type=int, required=True)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--transport-label", required=True)
    parser.add_argument("--run-id", default=utc_timestamp())
    parser.add_argument("--output-root", type=Path, default=RAW_ROOT / "network")
    args = parser.parse_args()
    if args.payload_bytes <= 0:
        raise ValueError("--payload-bytes must be positive")
    if args.warmup_runs < 0 or args.measured_runs <= 0:
        raise ValueError("invalid run counts")

    ensure_layout()
    payload = bytes(args.payload_bytes)

    def run_once() -> dict[str, object]:
        try:
            return _measure(args.host, args.port, payload, args.timeout_s)
        except Exception as exc:
            return {
                "success": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }

    warmups = [run_once() for _ in range(args.warmup_runs)]
    measured = [run_once() for _ in range(args.measured_runs)]
    successes = [row for row in measured if row["success"]]
    elapsed_ms = [float(row["elapsed_ms"]) for row in successes]
    payload_send_ms = [float(row["payload_send_ms"]) for row in successes]
    payload_goodput = [
        float(row["effective_payload_goodput_mbps"]) for row in successes
    ]
    result = {
        "measurement_kind": "measured_real_edge_worker_transport",
        "run_id": args.run_id,
        "transport_label": args.transport_label,
        "endpoint": {"host": args.host, "port": args.port},
        "payload_bytes": args.payload_bytes,
        "warmup_runs": warmups,
        "measured_runs": measured,
        "success_count": len(successes),
        "measured_run_count": args.measured_runs,
        "mean_elapsed_ms": sum(elapsed_ms) / len(elapsed_ms) if elapsed_ms else None,
        "p95_elapsed_ms": percentile(elapsed_ms, 95.0) if elapsed_ms else None,
        "mean_payload_send_ms": (
            sum(payload_send_ms) / len(payload_send_ms) if payload_send_ms else None
        ),
        "mean_payload_goodput_mbps": (
            sum(payload_goodput) / len(payload_goodput) if payload_goodput else None
        ),
    }
    output = args.output_root / args.run_id / f"{args.transport_label}.json"
    write_json(output, result)
    print(output)


if __name__ == "__main__":
    main()
