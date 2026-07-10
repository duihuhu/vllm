#!/usr/bin/env python3
"""Smoke-test multiple client connections to the CUDA LoRA worker."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import struct
import time
from pathlib import Path
from typing import Any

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


def encode_activation(x: np.ndarray, dtype: str) -> tuple[int, bytes]:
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
        return 2, (low | high).tobytes() + np.array(
            [scale], dtype=np.float32).tobytes()
    raise ValueError(f"unsupported dtype: {dtype}")


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = round((len(ordered) - 1) * q / 100)
    return ordered[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--connections", type=int, default=2)
    parser.add_argument("--requests-per-connection", type=int, default=3)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--out-size", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    dtypes = ("fp16", "int8", "int4")
    rows: list[dict[str, Any]] = []
    for connection_id in range(1, args.connections + 1):
        with socket.create_connection((args.host, args.port), timeout=60) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for local_id in range(1, args.requests_per_connection + 1):
                dtype = dtypes[(local_id - 1) % len(dtypes)]
                x = rng.standard_normal(
                    (args.batch * args.block_size, args.hidden_size),
                    dtype=np.float32,
                )
                dtype_id, activation = encode_activation(x, dtype)
                payload = struct.pack(
                    "!QQQQQQ",
                    args.hidden_size,
                    args.rank,
                    args.batch,
                    args.block_size,
                    dtype_id,
                    args.out_size,
                ) + activation
                request_id = connection_id * 1000 + local_id
                start = time.perf_counter_ns()
                send_frame(sock, request_id, payload)
                response_id, response = recv_frame(sock)
                elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
                if response_id != request_id:
                    raise RuntimeError(
                        f"response id mismatch: {response_id} != {request_id}")
                meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
                meta = json.loads(response[HEADER.size:HEADER.size + meta_size])
                rows.append({
                    "connection_id": connection_id,
                    "request_id": request_id,
                    "wire_dtype": dtype,
                    "activation_bytes": len(activation),
                    "delta_bytes": int(delta_size),
                    "roundtrip_ms": elapsed_ms,
                    "backend": str(meta.get("backend", "")),
                    "compute_ms": float(meta.get("compute_ms", 0.0)),
                    "encode_ms": float(meta.get("encode_ms", 0.0)),
                    "decode_ms": float(meta.get("decode_ms", 0.0)),
                    "gemm_ms": float(meta.get("gemm_ms", 0.0)),
                })
            send_frame(sock, 0, b"")

    result = {
        "benchmark": "remote_lora_multi_connection_smoke",
        "connections": args.connections,
        "requests_per_connection": args.requests_per_connection,
        "total_requests": len(rows),
        "hidden_size": args.hidden_size,
        "out_size": args.out_size,
        "rank": args.rank,
        "batch": args.batch,
        "block_size": args.block_size,
        "summary": {
            "mean_roundtrip_ms": statistics.mean(
                row["roundtrip_ms"] for row in rows),
            "p95_roundtrip_ms": pct([row["roundtrip_ms"] for row in rows], 95),
            "mean_compute_ms": statistics.mean(row["compute_ms"] for row in rows),
            "connections_seen": sorted({row["connection_id"] for row in rows}),
            "wire_dtype_counts": {
                dtype: sum(1 for row in rows if row["wire_dtype"] == dtype)
                for dtype in dtypes
            },
            "unique_backends": sorted({row["backend"] for row in rows}),
        },
        "rows": rows,
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
