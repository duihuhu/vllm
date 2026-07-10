#!/usr/bin/env python3
"""Client for real remote LoRA block benchmark."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import struct
import time


HEADER = struct.Struct("!QQ")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_frame(sock: socket.socket, request_id: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, recv_exact(sock, payload_size)


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = round((len(ordered) - 1) * q / 100)
    return ordered[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9030)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--remote-layers", type=int, nargs="+",
                        default=[4, 8, 16, 28])
    parser.add_argument("--block-sizes", type=int, nargs="+",
                        default=[1, 4, 8, 16, 28])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()

    rows = []
    request_id = 1
    with socket.create_connection((args.host, args.port), timeout=60) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for remote_layers in args.remote_layers:
            for block_size in args.block_sizes:
                if block_size > remote_layers:
                    continue
                calls = (remote_layers + block_size - 1) // block_size
                activation_bytes = args.hidden_size * args.batch * 2 * block_size
                delta_bytes = activation_bytes
                payload = struct.pack(
                    "!QQQQ", args.hidden_size, args.rank, args.batch, delta_bytes)
                payload += b"\0" * activation_bytes
                rtts = []
                compute = []
                server = []
                total = args.warmup + args.iterations
                for i in range(total):
                    start = time.perf_counter_ns()
                    send_frame(sock, request_id, payload)
                    response_id, response = recv_frame(sock)
                    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
                    if response_id != request_id:
                        raise RuntimeError("response id mismatch")
                    meta_size, got_delta = HEADER.unpack(response[:HEADER.size])
                    meta = json.loads(response[HEADER.size:HEADER.size + meta_size])
                    if i >= args.warmup:
                        rtts.append(elapsed_ms)
                        compute.append(float(meta["compute_ms"]))
                        server.append(float(meta["server_ms"]))
                    request_id += 1
                row = {
                    "benchmark": "remote_lora_block_real_compute",
                    "hidden_size": args.hidden_size,
                    "rank": args.rank,
                    "batch": args.batch,
                    "remote_layers": remote_layers,
                    "block_size": block_size,
                    "calls_per_token": calls,
                    "activation_bytes_per_call": activation_bytes,
                    "delta_bytes_per_call": delta_bytes,
                    "mean_roundtrip_ms": statistics.mean(rtts),
                    "p50_roundtrip_ms": statistics.median(rtts),
                    "p95_roundtrip_ms": pct(rtts, 95),
                    "mean_compute_ms": statistics.mean(compute),
                    "mean_server_ms": statistics.mean(server),
                    "estimated_per_token_ms": statistics.mean(rtts) * calls,
                    "iterations": args.iterations,
                }
                rows.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
        send_frame(sock, 0, b"")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
