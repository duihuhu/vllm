#!/usr/bin/env python3
"""Probe a coalesced cross-module RPC proxy for Edge LoRA workers.

The server runs on Jetson and accepts one external frame containing multiple
regular worker payloads. It forwards those payloads to local CUDA workers over
persistent loopback sockets and returns a single grouped response. The client
compares this against direct 5090->Jetson sequential module RPCs.
"""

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


def append_u64(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack("!Q", value))


def read_u64(payload: bytes, offset: int) -> tuple[int, int]:
    return struct.unpack("!Q", payload[offset:offset + 8])[0], offset + 8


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


def parse_worker_response(response: bytes) -> dict[str, Any]:
    meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
    meta_start = HEADER.size
    delta_start = meta_start + meta_size
    meta = json.loads(response[meta_start:delta_start])
    return {
        "meta": meta,
        "meta_bytes": int(meta_size),
        "delta_bytes": int(delta_size),
        "response_bytes": len(response),
    }


def build_module_requests(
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


class WorkerSocket:

    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        self.host = host
        self.port = port
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.next_request_id = 1

    def call(self, payload: bytes) -> tuple[float, bytes]:
        request_id = self.next_request_id
        self.next_request_id += 1
        start = time.perf_counter()
        send_frame(self.sock, request_id, payload)
        response_id, response = recv_frame(self.sock)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if response_id != request_id:
            raise RuntimeError(
                f"worker {self.port} response id mismatch: "
                f"{response_id} != {request_id}")
        return elapsed_ms, response

    def close(self) -> None:
        try:
            send_frame(self.sock, 0, b"")
        finally:
            self.sock.close()


class ProxyWorkerPool:

    def __init__(self, worker_host: str, timeout_s: float) -> None:
        self.worker_host = worker_host
        self.timeout_s = timeout_s
        self.sockets: dict[int, WorkerSocket] = {}

    def call(self, port: int, payload: bytes) -> tuple[float, bytes]:
        if port not in self.sockets:
            self.sockets[port] = WorkerSocket(
                self.worker_host, port, self.timeout_s)
        return self.sockets[port].call(payload)

    def close(self) -> None:
        for worker in self.sockets.values():
            worker.close()
        self.sockets.clear()


def parse_coalesced_request(payload: bytes) -> list[dict[str, Any]]:
    offset = 0
    segments, offset = read_u64(payload, offset)
    out = []
    for _ in range(segments):
        port, offset = read_u64(payload, offset)
        payload_size, offset = read_u64(payload, offset)
        body = payload[offset:offset + payload_size]
        offset += payload_size
        out.append({"port": int(port), "payload": body})
    if offset != len(payload):
        raise ValueError("coalesced request has trailing bytes")
    return out


def encode_coalesced_request(requests: list[dict[str, Any]]) -> bytes:
    parts: list[bytes] = []
    append_u64(parts, len(requests))
    for request in requests:
        payload = request["payload"]
        append_u64(parts, int(request["port"]))
        append_u64(parts, len(payload))
        parts.append(payload)
    return b"".join(parts)


def encode_cxx_coalesced_payload(requests: list[dict[str, Any]]) -> bytes:
    parts: list[bytes] = []
    append_u64(parts, len(requests))
    for request in requests:
        payload = request["payload"][48:]
        append_u64(parts, int(request["in_features"]))
        append_u64(parts, int(request["rank"]))
        append_u64(parts, int(request["rows"]) // int(request["block_size"]))
        append_u64(parts, int(request["block_size"]))
        append_u64(parts, int(request["dtype_id"]))
        append_u64(parts, int(request["out_features"]))
        append_u64(parts, len(payload))
        parts.append(payload)
    body = b"".join(parts)
    return struct.pack("!QQQQQQ", 0, 0, 1, 1, 6, 0) + body


def encode_coalesced_response(
    *,
    meta: dict[str, Any],
    responses: list[dict[str, Any]],
) -> bytes:
    body_parts: list[bytes] = []
    append_u64(body_parts, len(responses))
    for response in responses:
        payload = response["response"]
        append_u64(body_parts, int(response["port"]))
        append_u64(body_parts, len(payload))
        body_parts.append(payload)
    body = b"".join(body_parts)
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    return HEADER.pack(len(meta_bytes), len(body)) + meta_bytes + body


def parse_coalesced_response(response: bytes) -> dict[str, Any]:
    meta_size, body_size = HEADER.unpack(response[:HEADER.size])
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(response[meta_start:body_start])
    body = response[body_start:body_start + body_size]
    offset = 0
    segments, offset = read_u64(body, offset)
    rows = []
    for _ in range(segments):
        port, offset = read_u64(body, offset)
        response_size, offset = read_u64(body, offset)
        worker_response = body[offset:offset + response_size]
        offset += response_size
        parsed = parse_worker_response(worker_response)
        rows.append({
            "port": int(port),
            "worker_response_bytes": len(worker_response),
            "worker_meta": parsed["meta"],
            "worker_delta_bytes": parsed["delta_bytes"],
        })
    return {
        "proxy_meta": meta,
        "segments": rows,
        "response_bytes": len(response),
    }


def serve_proxy(args: argparse.Namespace) -> None:
    pool = ProxyWorkerPool(args.worker_host, args.timeout_s)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(16)
    print(json.dumps({
        "event": "listening",
        "host": args.host,
        "port": args.port,
        "worker_host": args.worker_host,
    }), flush=True)
    accepted = 0
    try:
        while args.max_connections <= 0 or accepted < args.max_connections:
            conn, _ = server.accept()
            accepted += 1
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                while True:
                    request_id, payload = recv_frame(conn)
                    if request_id == 0 and not payload:
                        break
                    start = time.perf_counter()
                    segments = parse_coalesced_request(payload)
                    responses = []
                    local_ms = []
                    for segment in segments:
                        elapsed_ms, worker_response = pool.call(
                            int(segment["port"]), segment["payload"])
                        local_ms.append(elapsed_ms)
                        responses.append({
                            "port": int(segment["port"]),
                            "local_roundtrip_ms": elapsed_ms,
                            "response": worker_response,
                        })
                    proxy_elapsed_ms = (time.perf_counter() - start) * 1000.0
                    meta = {
                        "backend": "python_coalesced_proxy_to_cuda_workers",
                        "segment_count": len(segments),
                        "proxy_elapsed_ms": proxy_elapsed_ms,
                        "local_worker_roundtrip_sum_ms": sum(local_ms),
                        "local_worker_roundtrip_max_ms": (
                            max(local_ms) if local_ms else 0.0
                        ),
                        "request_payload_bytes": len(payload),
                    }
                    send_frame(
                        conn, request_id,
                        encode_coalesced_response(
                            meta=meta,
                            responses=responses,
                        ))
            finally:
                conn.close()
    finally:
        pool.close()
        server.close()


def direct_sequential_run(
    *,
    clients: dict[int, WorkerSocket],
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    start = time.perf_counter()
    rows = []
    for request in requests:
        elapsed_ms, response = clients[int(request["port"])].call(
            request["payload"])
        parsed = parse_worker_response(response)
        rows.append({
            "module": request["module"],
            "port": int(request["port"]),
            "roundtrip_ms": elapsed_ms,
            "response_bytes": len(response),
            "worker_meta": parsed["meta"],
            "worker_delta_bytes": parsed["delta_bytes"],
        })
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {"mode": "direct_remote_sequential", "wall_ms": wall_ms,
            "rows": rows}


def coalesced_proxy_run(
    *,
    sock: socket.socket,
    request_id: int,
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = encode_coalesced_request(requests)
    start = time.perf_counter()
    send_frame(sock, request_id, payload)
    response_id, response = recv_frame(sock)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if response_id != request_id:
        raise RuntimeError(
            f"proxy response id mismatch: {response_id} != {request_id}")
    parsed = parse_coalesced_response(response)
    return {
        "mode": "coalesced_proxy",
        "wall_ms": wall_ms,
        "request_payload_bytes": len(payload),
        **parsed,
    }


def cxx_coalesced_worker_run(
    *,
    sock: socket.socket,
    request_id: int,
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = encode_cxx_coalesced_payload(requests)
    start = time.perf_counter()
    send_frame(sock, request_id, payload)
    response_id, response = recv_frame(sock)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if response_id != request_id:
        raise RuntimeError(
            f"C++ coalesced response id mismatch: "
            f"{response_id} != {request_id}")
    parsed = parse_worker_response(response)
    return {
        "mode": "cxx_coalesced_worker",
        "wall_ms": wall_ms,
        "request_payload_bytes": len(payload),
        "response_bytes": len(response),
        "worker_meta": parsed["meta"],
        "worker_delta_bytes": parsed["delta_bytes"],
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    walls = [float(run["wall_ms"]) for run in runs]
    return {
        "runs": len(runs),
        "mean_wall_ms": statistics.mean(walls) if walls else 0.0,
        "p50_wall_ms": statistics.median(walls) if walls else 0.0,
        "p95_wall_ms": percentile(walls, 95),
        "p99_wall_ms": percentile(walls, 99),
        "max_wall_ms": max(walls) if walls else 0.0,
    }


def client_probe(args: argparse.Namespace) -> None:
    requests = build_module_requests(
        rows=args.rows,
        block_size=args.block_size,
        seed=args.seed,
    )
    direct_clients = {
        int(request["port"]): WorkerSocket(
            args.worker_host, int(request["port"]), args.timeout_s)
        for request in requests
    }
    direct_runs = []
    try:
        for _ in range(args.repeats):
            direct_runs.append(
                direct_sequential_run(clients=direct_clients, requests=requests))
    finally:
        for client in direct_clients.values():
            client.close()

    coalesced_runs = []
    if args.coalesced_mode == "proxy":
        with socket.create_connection(
            (args.proxy_host, args.proxy_port), timeout=args.timeout_s
        ) as proxy_sock:
            proxy_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for index in range(args.repeats):
                coalesced_runs.append(
                    coalesced_proxy_run(
                        sock=proxy_sock,
                        request_id=index + 1,
                        requests=requests,
                    ))
            send_frame(proxy_sock, 0, b"")
    else:
        with socket.create_connection(
            (args.worker_host, args.cxx_worker_port), timeout=args.timeout_s
        ) as worker_sock:
            worker_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for index in range(args.repeats):
                coalesced_runs.append(
                    cxx_coalesced_worker_run(
                        sock=worker_sock,
                        request_id=index + 1,
                        requests=requests,
                    ))
            send_frame(worker_sock, 0, b"")

    direct_summary = summarize(direct_runs)
    coalesced_summary = summarize(coalesced_runs)
    speedup = (
        direct_summary["mean_wall_ms"] / coalesced_summary["mean_wall_ms"]
        if coalesced_summary["mean_wall_ms"] else 0.0
    )
    result = {
        "benchmark": "remote_lora_coalesced_proxy_probe",
        "date": "2026-06-29",
        "coalesced_mode": args.coalesced_mode,
        "rows": args.rows,
        "block_size": args.block_size,
        "repeats": args.repeats,
        "modules": [
            {key: value for key, value in request.items() if key != "payload"}
            for request in requests
        ],
        "summary": {
            "direct_remote_sequential": direct_summary,
            args.coalesced_mode: coalesced_summary,
            "coalesced_speedup_vs_direct": speedup,
        },
        "runs": direct_runs + coalesced_runs,
        "notes": [
            "The proxy proves one external frame can carry multiple module "
            "worker payloads and responses.",
            "This is a protocol probe; it still uses loopback calls from the "
            "proxy to per-module CUDA workers instead of one fused C++ worker.",
        ],
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    server = subparsers.add_parser("server")
    server.add_argument("--host", default="0.0.0.0")
    server.add_argument("--port", type=int, default=9220)
    server.add_argument("--worker-host", default="127.0.0.1")
    server.add_argument("--timeout-s", type=float, default=120.0)
    server.add_argument("--max-connections", type=int, default=1)

    client = subparsers.add_parser("client")
    client.add_argument("--worker-host", default="100.119.106.3")
    client.add_argument("--proxy-host", default="100.119.106.3")
    client.add_argument("--proxy-port", type=int, default=9220)
    client.add_argument("--cxx-worker-port", type=int, default=9221)
    client.add_argument("--coalesced-mode", choices=["proxy", "cxx_worker"],
                        default="proxy")
    client.add_argument("--rows", type=int, default=3)
    client.add_argument("--block-size", type=int, default=1)
    client.add_argument("--repeats", type=int, default=8)
    client.add_argument("--seed", type=int, default=1)
    client.add_argument("--timeout-s", type=float, default=120.0)
    client.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "server":
        serve_proxy(args)
    else:
        client_probe(args)


if __name__ == "__main__":
    main()
