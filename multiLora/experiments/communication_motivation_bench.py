#!/usr/bin/env python3
"""Measure cloud-edge activation/delta round-trip costs.

This is a lightweight motivation benchmark for edge-owned LoRA serving. It
does not execute real LoRA kernels. Instead, it sends fake activation bytes from
the cloud side to the edge side and receives fake delta bytes back. The goal is
to quantify how much per-token, per-layer remote execution can inflate decode
latency under a given network.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import struct
import time
from dataclasses import dataclass

import numpy as np


HEADER = struct.Struct("!QQ")


@dataclass(frozen=True)
class TrialConfig:
    hidden_size: int
    batch_size: int
    dtype: str
    remote_layers: int
    block_size: int
    warmup: int
    iterations: int
    delta_scale: float

    @property
    def dtype_np(self) -> np.dtype:
        if self.dtype == "fp16":
            return np.dtype(np.float16)
        if self.dtype == "int8":
            return np.dtype(np.int8)
        if self.dtype == "int4":
            # Packed int4: two values per byte. Represented as raw uint8 bytes.
            return np.dtype(np.uint8)
        raise ValueError(f"unsupported dtype: {self.dtype}")

    @property
    def activation_bytes(self) -> int:
        elems = self.hidden_size * self.batch_size
        if self.dtype == "int4":
            return (elems + 1) // 2
        return elems * self.dtype_np.itemsize

    @property
    def block_activation_bytes(self) -> int:
        layers_in_call = min(self.block_size, self.remote_layers)
        return self.activation_bytes * layers_in_call

    @property
    def delta_bytes(self) -> int:
        return max(1, int(self.block_activation_bytes * self.delta_scale))

    @property
    def calls_per_token(self) -> int:
        return (self.remote_layers + self.block_size - 1) // self.block_size


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed while receiving")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_frame(sock: socket.socket, request_id: int, payload: memoryview) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, recv_exact(sock, payload_size)


def run_server(args: argparse.Namespace) -> None:
    delta = np.zeros(args.max_delta_bytes, dtype=np.uint8)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(
            json.dumps({
                "event": "listening",
                "host": args.host,
                "port": args.port,
                "max_delta_bytes": args.max_delta_bytes,
            }),
            flush=True,
        )
        conn, peer = server.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(json.dumps({"event": "accepted", "peer": peer}), flush=True)
            while True:
                request_id, payload = recv_frame(conn)
                if request_id == 0 and not payload:
                    break
                if len(payload) < HEADER.size:
                    raise ValueError("payload too small for metadata")
                _, delta_bytes = HEADER.unpack(payload[:HEADER.size])
                if delta_bytes > args.max_delta_bytes:
                    raise ValueError(
                        f"requested delta {delta_bytes} exceeds max "
                        f"{args.max_delta_bytes}")
                send_frame(conn, request_id, memoryview(delta)[:delta_bytes])
        print(json.dumps({"event": "closed"}), flush=True)


def one_config(sock: socket.socket, cfg: TrialConfig) -> dict[str, object]:
    activation = np.zeros(cfg.block_activation_bytes, dtype=np.uint8)
    metadata = HEADER.pack(cfg.block_activation_bytes, cfg.delta_bytes)
    payload = metadata + memoryview(activation).tobytes()
    payload_view = memoryview(payload)

    latencies_ms = []
    total = cfg.warmup + cfg.iterations
    for i in range(total):
        request_id = i + 1
        start = time.perf_counter_ns()
        send_frame(sock, request_id, payload_view)
        response_id, delta = recv_frame(sock)
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        if response_id != request_id:
            raise RuntimeError(f"response id mismatch: {response_id} != {request_id}")
        if len(delta) != cfg.delta_bytes:
            raise RuntimeError(f"delta size mismatch: {len(delta)} != {cfg.delta_bytes}")
        if i >= cfg.warmup:
            latencies_ms.append(elapsed_ms)

    per_layer_mean_ms = statistics.mean(latencies_ms)
    per_layer_p50_ms = statistics.median(latencies_ms)
    per_layer_p95_ms = np.percentile(latencies_ms, 95).item()
    per_token_remote_ms = per_layer_mean_ms * cfg.calls_per_token

    return {
        "hidden_size": cfg.hidden_size,
        "batch_size": cfg.batch_size,
        "dtype": cfg.dtype,
        "remote_layers": cfg.remote_layers,
        "block_size": cfg.block_size,
        "calls_per_token": cfg.calls_per_token,
        "activation_bytes": cfg.activation_bytes,
        "block_activation_bytes": cfg.block_activation_bytes,
        "delta_bytes": cfg.delta_bytes,
        "bytes_per_remote_call": cfg.block_activation_bytes + cfg.delta_bytes,
        "bytes_per_remote_layer": cfg.activation_bytes * (1.0 + cfg.delta_scale),
        "mean_roundtrip_ms": per_layer_mean_ms,
        "p50_roundtrip_ms": per_layer_p50_ms,
        "p95_roundtrip_ms": per_layer_p95_ms,
        "estimated_per_token_remote_ms": per_token_remote_ms,
        "iterations": cfg.iterations,
    }


def run_client(args: argparse.Namespace) -> None:
    results = []
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for hidden_size in args.hidden_sizes:
            for dtype in args.dtypes:
                for remote_layers in args.remote_layers:
                    for block_size in args.block_sizes:
                        if block_size > remote_layers:
                            continue
                        cfg = TrialConfig(
                            hidden_size=hidden_size,
                            batch_size=args.batch_size,
                            dtype=dtype,
                            remote_layers=remote_layers,
                            block_size=block_size,
                            warmup=args.warmup,
                            iterations=args.iterations,
                            delta_scale=args.delta_scale,
                        )
                        result = one_config(sock, cfg)
                        results.append(result)
                        print(json.dumps(result, sort_keys=True), flush=True)
        send_frame(sock, 0, memoryview(b""))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    server = subparsers.add_parser("server")
    server.add_argument("--host", default="0.0.0.0")
    server.add_argument("--port", type=int, default=9010)
    server.add_argument("--max-delta-bytes", type=int, default=64 * 1024 * 1024)
    server.set_defaults(func=run_server)

    client = subparsers.add_parser("client")
    client.add_argument("--host", required=True)
    client.add_argument("--port", type=int, default=9010)
    client.add_argument("--hidden-sizes", type=int, nargs="+", default=[2048, 4096])
    client.add_argument("--batch-size", type=int, default=1)
    client.add_argument("--dtypes", nargs="+", default=["fp16", "int8", "int4"])
    client.add_argument("--remote-layers", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16, 32])
    client.add_argument("--block-sizes", type=int, nargs="+", default=[1])
    client.add_argument("--warmup", type=int, default=5)
    client.add_argument("--iterations", type=int, default=20)
    client.add_argument("--delta-scale", type=float, default=1.0)
    client.add_argument("--timeout", type=float, default=30.0)
    client.add_argument("--output")
    client.set_defaults(func=run_client)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
