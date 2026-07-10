#!/usr/bin/env python3
"""Probe sequential vs parallel RPCs across layer0 LoRA module workers."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import statistics
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
HEADER = struct.Struct("!QQ")


MODULES = {
    "qkv_proj": {
        "manifest": EXP / "qwen3_meow_layer0_fused_qkv_manifest_20260628.json",
        "port": 9210,
        "wire_dtype": "int8",
    },
    "o_proj": {
        "manifest": EXP / "qwen3_meow_layer0_o_proj_manifest_20260628.json",
        "port": 9211,
        "wire_dtype": "int4",
    },
    "gate_up_proj": {
        "manifest": (
            EXP / "qwen3_meow_layer0_gate_up_proj_manifest_20260628.json"
        ),
        "port": 9212,
        "wire_dtype": "int8",
    },
    "down_proj": {
        "manifest": EXP / "qwen3_meow_layer0_down_proj_manifest_20260628.json",
        "port": 9213,
        "wire_dtype": "fp16",
    },
}


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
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
        quantized = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        return 1, quantized.tobytes() + np.float32(scale).tobytes()
    if dtype == "int4":
        flat = x.reshape(-1)
        max_abs = float(np.max(np.abs(flat)))
        scale = max_abs / 7.0 if max_abs else 1.0
        quantized = np.clip(np.rint(flat / scale), -7, 7).astype(np.int8)
        if quantized.size % 2:
            quantized = np.pad(quantized, (0, 1))
        low = (quantized[0::2] & 0x0F).astype(np.uint8)
        high = ((quantized[1::2] & 0x0F) << 4).astype(np.uint8)
        return 2, (low | high).tobytes() + np.float32(scale).tobytes()
    raise ValueError(f"unsupported dtype: {dtype}")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def build_requests(
    *,
    rows: int,
    block_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    if rows % block_size != 0:
        raise ValueError("rows must be divisible by block_size")
    rng = np.random.default_rng(seed)
    requests = []
    for module, config in MODULES.items():
        manifest = json.loads(config["manifest"].read_text(encoding="utf-8"))
        in_features = int(manifest["in_features"])
        out_features = int(manifest["out_features"])
        rank = int(manifest["rank"])
        wire_dtype = str(config["wire_dtype"])
        x = rng.standard_normal((rows, in_features), dtype=np.float32)
        dtype_id, activation = encode_activation(x, wire_dtype)
        payload = (
            struct.pack(
                "!QQQQQQ",
                in_features,
                rank,
                rows // block_size,
                block_size,
                dtype_id,
                out_features,
            )
            + activation
        )
        requests.append({
            "module": module,
            "port": int(config["port"]),
            "wire_dtype": wire_dtype,
            "dtype_id": dtype_id,
            "in_features": in_features,
            "out_features": out_features,
            "rank": rank,
            "rows": rows,
            "block_size": block_size,
            "activation_bytes": len(activation),
            "request_payload_bytes": len(payload),
            "payload": payload,
        })
    return requests


def call_worker(
    *,
    host: str,
    timeout_s: float,
    request_id: int,
    request: dict[str, Any],
) -> dict[str, Any]:
    with socket.create_connection(
        (host, int(request["port"])), timeout=timeout_s
    ) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        start = time.perf_counter()
        send_frame(sock, request_id, request["payload"])
        response_id, response = recv_frame(sock)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        send_frame(sock, 0, b"")
    if response_id != request_id:
        raise RuntimeError(
            f"{request['module']} response id mismatch: "
            f"{response_id} != {request_id}"
        )
    meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
    meta = json.loads(response[HEADER.size:HEADER.size + meta_size])
    return {
        **{key: value for key, value in request.items() if key != "payload"},
        "roundtrip_ms": elapsed_ms,
        "response_payload_bytes": len(response),
        "delta_bytes": int(delta_size),
        "backend": str(meta.get("backend", "")),
        "compute_ms": float(meta.get("compute_ms", 0.0)),
        "encode_ms": float(meta.get("encode_ms", 0.0)),
        "decode_ms": float(meta.get("decode_ms", 0.0)),
        "gemm_ms": float(meta.get("gemm_ms", 0.0)),
    }


class WorkerClient:

    def __init__(self, *, host: str, timeout_s: float,
                 request: dict[str, Any]) -> None:
        self.request = request
        self.sock = socket.create_connection(
            (host, int(request["port"])), timeout=timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def call(self, request_id: int) -> dict[str, Any]:
        start = time.perf_counter()
        send_frame(self.sock, request_id, self.request["payload"])
        response_id, response = recv_frame(self.sock)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if response_id != request_id:
            raise RuntimeError(
                f"{self.request['module']} response id mismatch: "
                f"{response_id} != {request_id}")
        meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
        meta = json.loads(response[HEADER.size:HEADER.size + meta_size])
        return {
            **{
                key: value
                for key, value in self.request.items()
                if key != "payload"
            },
            "roundtrip_ms": elapsed_ms,
            "response_payload_bytes": len(response),
            "delta_bytes": int(delta_size),
            "backend": str(meta.get("backend", "")),
            "compute_ms": float(meta.get("compute_ms", 0.0)),
            "encode_ms": float(meta.get("encode_ms", 0.0)),
            "decode_ms": float(meta.get("decode_ms", 0.0)),
            "gemm_ms": float(meta.get("gemm_ms", 0.0)),
        }

    def close(self) -> None:
        try:
            send_frame(self.sock, 0, b"")
        finally:
            self.sock.close()


def run_sequential(
    *,
    host: str,
    timeout_s: float,
    requests: list[dict[str, Any]],
    repeat_id: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    rows = [
        call_worker(
            host=host,
            timeout_s=timeout_s,
            request_id=repeat_id * 100 + index + 1,
            request=request,
        )
        for index, request in enumerate(requests)
    ]
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {"mode": "sequential", "repeat_id": repeat_id, "wall_ms": wall_ms,
            "rows": rows}


def run_sequential_persistent(
    *,
    clients: list[WorkerClient],
    repeat_id: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    rows = [
        client.call(repeat_id * 100 + index + 1)
        for index, client in enumerate(clients)
    ]
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {"mode": "sequential_persistent", "repeat_id": repeat_id,
            "wall_ms": wall_ms, "rows": rows}


def run_parallel(
    *,
    host: str,
    timeout_s: float,
    requests: list[dict[str, Any]],
    repeat_id: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(requests)) as pool:
        futures = [
            pool.submit(
                call_worker,
                host=host,
                timeout_s=timeout_s,
                request_id=repeat_id * 100 + index + 1,
                request=request,
            )
            for index, request in enumerate(requests)
        ]
        rows = [future.result() for future in futures]
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {"mode": "parallel", "repeat_id": repeat_id, "wall_ms": wall_ms,
            "rows": rows}


def run_parallel_persistent(
    *,
    clients: list[WorkerClient],
    repeat_id: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clients)) as pool:
        futures = [
            pool.submit(client.call, repeat_id * 100 + index + 1)
            for index, client in enumerate(clients)
        ]
        rows = [future.result() for future in futures]
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {"mode": "parallel_persistent", "repeat_id": repeat_id,
            "wall_ms": wall_ms, "rows": rows}


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    walls = [float(run["wall_ms"]) for run in runs]
    roundtrips = [
        float(row["roundtrip_ms"]) for run in runs for row in run["rows"]
    ]
    compute = [float(row["compute_ms"]) for run in runs for row in run["rows"]]
    return {
        "runs": len(runs),
        "mean_wall_ms": statistics.mean(walls) if walls else 0.0,
        "p50_wall_ms": statistics.median(walls) if walls else 0.0,
        "p95_wall_ms": percentile(walls, 95),
        "mean_rpc_roundtrip_ms": (
            statistics.mean(roundtrips) if roundtrips else 0.0
        ),
        "p95_rpc_roundtrip_ms": percentile(roundtrips, 95),
        "total_compute_ms": sum(compute),
        "mean_compute_ms": statistics.mean(compute) if compute else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--connection-mode",
        choices=["persistent", "per_call"],
        default="persistent",
    )
    parser.add_argument("--output", type=Path, default=(
        EXP / "remote_lora_module_parallelism_probe_20260629.json"
    ))
    args = parser.parse_args()

    requests = build_requests(
        rows=args.rows,
        block_size=args.block_size,
        seed=args.seed,
    )
    if args.connection_mode == "per_call":
        sequential = [
            run_sequential(
                host=args.host,
                timeout_s=args.timeout_s,
                requests=requests,
                repeat_id=repeat_id,
            )
            for repeat_id in range(args.repeats)
        ]
        parallel = [
            run_parallel(
                host=args.host,
                timeout_s=args.timeout_s,
                requests=requests,
                repeat_id=1000 + repeat_id,
            )
            for repeat_id in range(args.repeats)
        ]
    else:
        sequential_clients = [
            WorkerClient(host=args.host, timeout_s=args.timeout_s,
                         request=request)
            for request in requests
        ]
        try:
            sequential = [
                run_sequential_persistent(
                    clients=sequential_clients,
                    repeat_id=repeat_id,
                )
                for repeat_id in range(args.repeats)
            ]
        finally:
            for client in sequential_clients:
                client.close()
        parallel_clients = [
            WorkerClient(host=args.host, timeout_s=args.timeout_s,
                         request=request)
            for request in requests
        ]
        try:
            parallel = [
                run_parallel_persistent(
                    clients=parallel_clients,
                    repeat_id=1000 + repeat_id,
                )
                for repeat_id in range(args.repeats)
            ]
        finally:
            for client in parallel_clients:
                client.close()
    sequential_summary = summarize(sequential)
    parallel_summary = summarize(parallel)
    speedup = (
        sequential_summary["mean_wall_ms"] / parallel_summary["mean_wall_ms"]
        if parallel_summary["mean_wall_ms"] else 0.0
    )
    result = {
        "benchmark": "remote_lora_module_parallelism_probe",
        "date": "2026-06-29",
        "host": args.host,
        "rows": args.rows,
        "block_size": args.block_size,
        "repeats": args.repeats,
        "connection_mode": args.connection_mode,
        "modules": [
            {key: value for key, value in request.items() if key != "payload"}
            for request in requests
        ],
        "summary": {
            "sequential": sequential_summary,
            "parallel": parallel_summary,
            "parallel_speedup_vs_sequential": speedup,
        },
        "runs": sequential + parallel,
        "notes": [
            "This isolates module-worker RPC parallelism from the vLLM decode "
            "dependency chain.",
            "A speedup here supports grouped/parallel provider scheduling, but "
            "does not by itself prove full end-to-end decode speedup.",
        ],
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
