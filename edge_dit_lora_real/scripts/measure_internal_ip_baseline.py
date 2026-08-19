#!/usr/bin/env python3
"""Measure ICMP RTT and TCP connect latency between internal endpoints."""

from __future__ import annotations

import argparse
import json
import re
import socket
import statistics
import subprocess
import time
from pathlib import Path

from experiment_common import percentile, utc_timestamp, write_json


def _ping(host: str, count: int, interval_s: float) -> dict[str, object]:
    completed = subprocess.run(
        [
            "ping",
            "-c",
            str(count),
            "-i",
            str(interval_s),
            "-W",
            "2",
            host,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    output = completed.stdout + completed.stderr
    match = re.search(
        r"rtt min/avg/max/mdev = "
        r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+) ms",
        output,
    )
    loss_match = re.search(r"([0-9.]+)% packet loss", output)
    if completed.returncode != 0 or match is None or loss_match is None:
        raise RuntimeError(f"ping failed: {output.strip()}")
    return {
        "count": count,
        "packet_loss_pct": float(loss_match.group(1)),
        "min_ms": float(match.group(1)),
        "mean_ms": float(match.group(2)),
        "max_ms": float(match.group(3)),
        "mdev_ms": float(match.group(4)),
    }


def _tcp_connect(host: str, port: int, count: int) -> dict[str, object]:
    samples = []
    for _ in range(count):
        started_ns = time.perf_counter_ns()
        with socket.create_connection((host, port), timeout=3.0):
            pass
        samples.append((time.perf_counter_ns() - started_ns) / 1_000_000)
        time.sleep(0.05)
    return {
        "count": count,
        "mean_ms": statistics.fmean(samples),
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-ssh-endpoint", default="10.195.42.78:2227")
    parser.add_argument("--edge-host", default="10.204.109.116")
    parser.add_argument("--edge-ssh-port", type=int, default=80)
    parser.add_argument("--ping-count", type=int, default=20)
    parser.add_argument("--tcp-count", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = {
        "measurement_kind": "internal_ip_network_baseline",
        "run_id": utc_timestamp(),
        "provenance": "[Measured]",
        "cloud_advertised_ssh_endpoint": args.cloud_ssh_endpoint,
        "edge_ssh_endpoint": f"{args.edge_host}:{args.edge_ssh_port}",
        "icmp_rtt": _ping(args.edge_host, args.ping_count, 0.1),
        "tcp_connect_to_edge_ssh": _tcp_connect(
            args.edge_host, args.edge_ssh_port, args.tcp_count
        ),
        "definitions": {
            "icmp_rtt": "Layer-3 round-trip latency without application payload.",
            "tcp_connect": "One TCP three-way handshake to the Edge SSH port.",
        },
    }
    write_json(args.output, payload)
    print(args.output)


if __name__ == "__main__":
    main()
