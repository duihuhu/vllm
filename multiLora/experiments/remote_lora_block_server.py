#!/usr/bin/env python3
"""TCP server that measures real Jetson cuBLAS LoRA block compute plus I/O."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path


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


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, recv_exact(sock, payload_size)


def send_frame(sock: socket.socket, request_id: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def compile_bench(repo: Path) -> Path:
    binary = repo / "multiLora/experiments/cublas_lora_compute_bench"
    source = repo / "multiLora/experiments/cublas_lora_compute_bench.cu"
    if binary.exists():
        return binary
    subprocess.run([
        "/usr/local/cuda/bin/nvcc",
        "-O3",
        "-std=c++14",
        str(source),
        "-lcublas",
        "-o",
        str(binary),
    ], check=True)
    return binary


def run_compute(binary: Path, hidden: int, rank: int, batch: int) -> float:
    proc = subprocess.run([
        str(binary),
        "--hidden-sizes",
        str(hidden),
        "--ranks",
        str(rank),
        "--batches",
        str(batch),
        "--warmup",
        "5",
        "--iterations",
        "20",
    ], check=True, text=True, stdout=subprocess.PIPE)
    row = json.loads(proc.stdout.strip().splitlines()[-1])
    return float(row["mean_ms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/mnt/ssd/vllm")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9030)
    parser.add_argument("--max-delta-bytes", type=int, default=64 * 1024 * 1024)
    args = parser.parse_args()

    binary = compile_bench(Path(args.repo))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(json.dumps({"event": "listening", "port": args.port}), flush=True)
        conn, peer = server.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(json.dumps({"event": "accepted", "peer": peer}), flush=True)
            while True:
                request_id, payload = recv_frame(conn)
                if request_id == 0 and not payload:
                    break
                hidden, rank, batch, delta_bytes = struct.unpack("!QQQQ", payload[:32])
                start = time.perf_counter_ns()
                compute_ms = run_compute(binary, int(hidden), int(rank), int(batch))
                server_ms = (time.perf_counter_ns() - start) / 1_000_000
                response_meta = json.dumps({
                    "compute_ms": compute_ms,
                    "server_ms": server_ms,
                }).encode("utf-8")
                response = HEADER.pack(len(response_meta), delta_bytes)
                response += response_meta
                response += b"\0" * min(delta_bytes, args.max_delta_bytes)
                send_frame(conn, request_id, response)
        print(json.dumps({"event": "closed"}), flush=True)


if __name__ == "__main__":
    main()
