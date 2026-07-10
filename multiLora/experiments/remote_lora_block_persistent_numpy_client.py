#!/usr/bin/env python3
"""Client for the persistent NumPy LoRA block server."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import struct
import time

import numpy as np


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


def encode_activation(rng: np.random.Generator, dtype: str, batch: int,
                      block_size: int, hidden: int) -> tuple[int, bytes]:
    x = rng.standard_normal((batch * block_size, hidden), dtype=np.float32)
    if dtype == "fp16":
        return 0, x.astype(np.float16).tobytes()
    if dtype == "int8":
        max_abs = float(np.max(np.abs(x)))
        scale = max_abs / 127.0 if max_abs else 1.0
        q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        return 1, q.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    if dtype == "int4":
        flat = x.reshape(-1)
        max_abs = float(np.max(np.abs(flat)))
        scale = max_abs / 7.0 if max_abs else 1.0
        q = np.clip(np.rint(flat / scale), -7, 7).astype(np.int8)
        if q.size % 2:
            q = np.pad(q, (0, 1))
        low = (q[0::2] & 0x0F).astype(np.uint8)
        high = ((q[1::2] & 0x0F) << 4).astype(np.uint8)
        packed = low | high
        return 2, packed.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    raise ValueError(f"unsupported dtype: {dtype}")


def run_case(sock: socket.socket, request_id: int, args: argparse.Namespace,
             remote_layers: int, block_size: int, dtype: str,
             rng: np.random.Generator) -> tuple[int, dict]:
    calls = (remote_layers + block_size - 1) // block_size
    dtype_id, activation_payload = encode_activation(
        rng, dtype, args.batch, block_size, args.hidden_size)
    payload = struct.pack(
        "!QQQQQ",
        args.hidden_size,
        args.rank,
        args.batch,
        block_size,
        dtype_id,
    ) + activation_payload
    rtts = []
    compute = []
    delta_bytes = []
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
            delta_bytes.append(float(got_delta))
        request_id += 1
    row = {
        "benchmark": "remote_lora_block_persistent_numpy",
        "hidden_size": args.hidden_size,
        "rank": args.rank,
        "batch": args.batch,
        "dtype": dtype,
        "remote_layers": remote_layers,
        "block_size": block_size,
        "calls_per_token": calls,
        "activation_bytes_per_call": len(activation_payload),
        "delta_bytes_per_call": statistics.mean(delta_bytes),
        "mean_roundtrip_ms": statistics.mean(rtts),
        "p50_roundtrip_ms": statistics.median(rtts),
        "p95_roundtrip_ms": pct(rtts, 95),
        "mean_compute_ms": statistics.mean(compute),
        "estimated_per_token_ms": statistics.mean(rtts) * calls,
        "iterations": args.iterations,
    }
    return request_id, row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9040)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--remote-layers", type=int, nargs="+",
                        default=[4, 8, 16, 28])
    parser.add_argument("--block-sizes", type=int, nargs="+",
                        default=[1, 4, 8, 16, 28])
    parser.add_argument("--dtypes", nargs="+", default=["fp16", "int8"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    request_id = 1
    with socket.create_connection((args.host, args.port), timeout=60) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for dtype in args.dtypes:
            for remote_layers in args.remote_layers:
                for block_size in args.block_sizes:
                    if block_size > remote_layers:
                        continue
                    request_id, row = run_case(
                        sock, request_id, args, remote_layers, block_size,
                        dtype, rng)
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
        send_frame(sock, 0, b"")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
