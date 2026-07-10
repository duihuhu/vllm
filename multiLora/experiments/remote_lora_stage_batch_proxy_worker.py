#!/usr/bin/env python3
"""Stage-batch protocol proxy for Edge LoRA CUDA module workers.

This server accepts the ``edge_lora_stage_batch_v1`` frame produced by
``LayerRoutedEdgeLoRAResidualProvider`` and forwards each segment to an existing
single-module CUDA worker. It preserves request-scope segment boundaries and does
not cache activation residuals across requests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import struct
import threading
import time
from typing import Any


HEADER = struct.Struct("!QQ")
WORKER_REQUEST_HEADER = struct.Struct("!QQQQQQ")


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
    request_id, payload_size = HEADER.unpack(recv_exact(sock, HEADER.size))
    return request_id, recv_exact(sock, payload_size)


def read_u64(payload: bytes, offset: int) -> tuple[int, int]:
    return struct.unpack("!Q", payload[offset:offset + 8])[0], offset + 8


def append_u64(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack("!Q", int(value)))


def parse_stage_batch_request(
    frame: bytes,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_size, body_size = HEADER.unpack(frame[:HEADER.size])
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(frame[meta_start:body_start])
    body = frame[body_start:body_start + body_size]
    if len(body) != body_size:
        raise ValueError("stage-batch request body truncated")
    offset = 0
    segment_count, offset = read_u64(body, offset)
    meta_segments = meta.get("segments", [])
    if int(segment_count) != len(meta_segments):
        raise ValueError("stage-batch request segment count mismatch")
    segments: list[dict[str, Any]] = []
    for meta_segment in meta_segments:
        payload_size, offset = read_u64(body, offset)
        activation_payload = body[offset:offset + payload_size]
        offset += payload_size
        if payload_size != int(meta_segment["activation_payload_size"]):
            raise ValueError("stage-batch request payload size mismatch")
        segments.append({
            **meta_segment,
            "activation_payload": activation_payload,
        })
    if offset != len(body):
        raise ValueError("stage-batch request has trailing bytes")
    return meta, segments


def encode_stage_batch_response(
    request_meta: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    worker_meta: dict[str, Any],
) -> bytes:
    body_parts: list[bytes] = []
    meta_segments: list[dict[str, Any]] = []
    append_u64(body_parts, len(segments))
    for index, segment in enumerate(segments):
        delta_payload = segment["delta_payload"]
        meta_segment = {
            key: value
            for key, value in segment.items()
            if key not in {"activation_payload", "delta_payload"}
        }
        meta_segment.setdefault("segment_index", index)
        meta_segment["body_payload_offset"] = sum(
            len(part) for part in body_parts)
        meta_segment["delta_payload_size"] = len(delta_payload)
        meta_segments.append(meta_segment)
        append_u64(body_parts, len(delta_payload))
        body_parts.append(delta_payload)
    body = b"".join(body_parts)
    meta = {
        "response_type": "edge_lora_stage_batch_v1",
        "request_type": request_meta.get("request_type"),
        "group_id": request_meta.get("group_id"),
        "dependency_stage": request_meta.get("dependency_stage"),
        "segment_count": len(segments),
        "total_delta_payload_bytes": sum(
            int(segment["delta_payload_size"]) for segment in meta_segments),
        "cache_policy": "execute_only_no_activation_cache",
        "activation_cache_read": False,
        "activation_cache_write": False,
        "worker_meta": worker_meta,
        "segments": meta_segments,
    }
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    return HEADER.pack(len(meta_bytes), len(body)) + meta_bytes + body


def parse_worker_response(response: bytes) -> tuple[dict[str, Any], bytes]:
    meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
    meta_start = HEADER.size
    delta_start = meta_start + meta_size
    meta = json.loads(response[meta_start:delta_start])
    return meta, response[delta_start:delta_start + delta_size]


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


class WorkerPool:

    def __init__(
        self,
        default_host: str,
        timeout_s: float,
        *,
        worker_per_call: bool = False,
    ) -> None:
        self.default_host = default_host
        self.timeout_s = timeout_s
        self.worker_per_call = worker_per_call
        self.sockets: dict[tuple[str, int], WorkerSocket] = {}
        self.lock = threading.Lock()

    def call(self, host: str | None, port: int, payload: bytes) -> tuple[float, bytes]:
        key = (host or self.default_host, int(port))
        if self.worker_per_call:
            worker = WorkerSocket(key[0], key[1], self.timeout_s)
            try:
                return worker.call(payload)
            finally:
                worker.close()
        with self.lock:
            if key not in self.sockets:
                self.sockets[key] = WorkerSocket(key[0], key[1], self.timeout_s)
            return self.sockets[key].call(payload)

    def close(self) -> None:
        for worker in self.sockets.values():
            worker.close()
        self.sockets.clear()


def build_worker_payload(segment: dict[str, Any]) -> bytes:
    x_shape = list(segment["x_shape"])
    rows = int(segment.get("row_count", 1))
    x_width = int(segment.get("x_width", x_shape[-1]))
    block_size = int(segment.get("block_size", 1))
    if rows % block_size != 0:
        raise ValueError("stage-batch rows must be divisible by block_size")
    output_width = int(segment["output_width"])
    rank = int(segment["rank"])
    dtype_id = int(segment["dtype_id"])
    return (
        WORKER_REQUEST_HEADER.pack(
            x_width,
            rank,
            rows // block_size,
            block_size,
            dtype_id,
            output_width,
        )
        + segment["activation_payload"]
    )


def execute_stage_batch(
    request_meta: dict[str, Any],
    segments: list[dict[str, Any]],
    pool: WorkerPool,
    *,
    segment_parallelism: int = 1,
) -> tuple[bytes, dict[str, Any]]:
    start = time.perf_counter()
    response_segments: list[dict[str, Any]] = [None] * len(segments)  # type: ignore[list-item]
    worker_metas: list[dict[str, Any]] = [None] * len(segments)  # type: ignore[list-item]
    worker_roundtrips: list[float] = [0.0] * len(segments)

    def execute_one(index: int, segment: dict[str, Any]) -> None:
        worker_payload = build_worker_payload(segment)
        worker_host = segment.get("worker_host")
        worker_port = int(segment["worker_port"])
        elapsed_ms, worker_response = pool.call(
            str(worker_host) if worker_host else None,
            worker_port,
            worker_payload,
        )
        worker_meta, delta_payload = parse_worker_response(worker_response)
        worker_roundtrips[index] = elapsed_ms
        worker_metas[index] = {
            "segment_index": int(segment.get("segment_index", 0)),
            "layer_name": segment.get("layer_name"),
            "worker_host": worker_host or pool.default_host,
            "worker_port": worker_port,
            "local_roundtrip_ms": elapsed_ms,
            "worker_meta": worker_meta,
        }
        response_segments[index] = {
            **segment,
            "delta_payload": delta_payload,
        }

    if segment_parallelism > 1 and len(segments) > 1:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(segment_parallelism, len(segments))) as executor:
            futures = [
                executor.submit(execute_one, index, segment)
                for index, segment in enumerate(segments)
            ]
            for future in futures:
                future.result()
    else:
        for index, segment in enumerate(segments):
            execute_one(index, segment)

    proxy_elapsed_ms = (time.perf_counter() - start) * 1000.0
    stage_meta = {
        "backend": "python_stage_batch_proxy_to_cuda_workers",
        "cuda_fused": False,
        "segment_count": len(segments),
        "segment_parallelism": segment_parallelism,
        "worker_per_call": pool.worker_per_call,
        "proxy_elapsed_ms": proxy_elapsed_ms,
        "local_worker_roundtrip_sum_ms": sum(worker_roundtrips),
        "local_worker_roundtrip_max_ms": (
            max(worker_roundtrips) if worker_roundtrips else 0.0),
        "request_type": request_meta.get("request_type"),
        "cache_policy": "execute_only_no_activation_cache",
        "activation_cache_read": False,
        "activation_cache_write": False,
        "quality_safe": True,
        "quality_safe_reason": "all_stage_batch_segments_forward_to_real_workers",
        "real_weight_segments": len(segments),
        "worker_metas": worker_metas,
    }
    return encode_stage_batch_response(
        request_meta,
        response_segments,  # type: ignore[arg-type]
        worker_meta=stage_meta,
    ), stage_meta


def handle_connection(
    conn: socket.socket,
    peer: Any,
    pool: WorkerPool,
    args: argparse.Namespace,
) -> None:
    print(json.dumps({"event": "accepted", "peer": peer}), flush=True)
    try:
        while True:
            try:
                request_id, payload = recv_frame(conn)
            except ConnectionError:
                break
            if request_id == 0 and not payload:
                break
            request_meta, segments = parse_stage_batch_request(payload)
            response, stage_meta = execute_stage_batch(
                request_meta,
                segments,
                pool,
                segment_parallelism=args.segment_parallelism,
            )
            print(json.dumps({
                "event": "stage_batch",
                "request_id": request_id,
                "segment_count": stage_meta["segment_count"],
                "segment_parallelism": stage_meta["segment_parallelism"],
                "worker_per_call": stage_meta["worker_per_call"],
                "proxy_elapsed_ms": stage_meta["proxy_elapsed_ms"],
                "local_worker_roundtrip_sum_ms":
                stage_meta["local_worker_roundtrip_sum_ms"],
                "local_worker_roundtrip_max_ms":
                stage_meta["local_worker_roundtrip_max_ms"],
            }, sort_keys=True), flush=True)
            send_frame(conn, request_id, response)
    finally:
        conn.close()


def serve(args: argparse.Namespace) -> None:
    pool = WorkerPool(
        args.worker_host,
        args.worker_timeout_s,
        worker_per_call=args.worker_per_call,
    )
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(args.listen_backlog)
    print(json.dumps({
        "event": "listening",
        "host": args.host,
        "port": args.port,
        "worker_host": args.worker_host,
    }), flush=True)
    accepted = 0
    try:
        while args.max_connections <= 0 or accepted < args.max_connections:
            conn, peer = server.accept()
            accepted += 1
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if args.threaded:
                thread = threading.Thread(
                    target=handle_connection,
                    args=(conn, peer, pool, args),
                    daemon=True,
                )
                thread.start()
            else:
                handle_connection(conn, peer, pool, args)
    finally:
        pool.close()
        server.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9220)
    parser.add_argument("--worker-host", default="127.0.0.1")
    parser.add_argument("--worker-timeout-s", type=float, default=120.0)
    parser.add_argument("--listen-backlog", type=int, default=16)
    parser.add_argument("--max-connections", type=int, default=0)
    parser.add_argument("--threaded", action="store_true")
    parser.add_argument("--worker-per-call", action="store_true")
    parser.add_argument("--segment-parallelism", type=int, default=1)
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
