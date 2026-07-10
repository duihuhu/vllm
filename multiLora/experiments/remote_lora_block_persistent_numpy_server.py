#!/usr/bin/env python3
"""Persistent TCP LoRA block server using in-process NumPy compute.

The server keeps synthetic LoRA weights resident and avoids per-request
subprocess startup. It is a communication/runtime prototype, not a GPU
throughput benchmark.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from functools import lru_cache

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


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, recv_exact(sock, payload_size)


def send_frame(sock: socket.socket, request_id: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def read_u64(payload: bytes, offset: int) -> tuple[int, int]:
    return struct.unpack("!Q", payload[offset:offset + 8])[0], offset + 8


def append_u64(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack("!Q", int(value)))


@lru_cache(maxsize=64)
def lora_weights(hidden: int, out_features: int, rank: int,
                 seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(
        seed + hidden * 1009 + out_features * 1117 + rank * 9176)
    a = rng.standard_normal((hidden, rank), dtype=np.float32) / np.sqrt(hidden)
    b = rng.standard_normal((rank, out_features),
                            dtype=np.float32) / np.sqrt(rank)
    return a, b


def decode_activation(dtype_id: int, payload: bytes, batch: int,
                      hidden: int, block_size: int) -> np.ndarray:
    shape = (batch * block_size, hidden)
    elements = batch * block_size * hidden
    if dtype_id == 0:
        return np.frombuffer(payload, dtype=np.float16).reshape(shape).astype(
            np.float32)
    if dtype_id == 1:
        arr = np.frombuffer(payload, dtype=np.int8, count=elements)
        scale_offset = elements
        scale = np.frombuffer(payload, dtype=np.float32, offset=scale_offset,
                              count=1)[0]
        return arr.reshape(shape).astype(np.float32) * float(scale)
    if dtype_id == 2:
        packed_size = (elements + 1) // 2
        packed = np.frombuffer(payload, dtype=np.uint8, count=packed_size)
        low = (packed & 0x0F).astype(np.int8)
        high = ((packed >> 4) & 0x0F).astype(np.int8)
        low[low >= 8] -= 16
        high[high >= 8] -= 16
        arr = np.empty(packed_size * 2, dtype=np.int8)
        arr[0::2] = low
        arr[1::2] = high
        scale = np.frombuffer(payload, dtype=np.float32, offset=packed_size,
                              count=1)[0]
        return arr[:elements].reshape(shape).astype(np.float32) * float(scale)
    raise ValueError(f"unsupported dtype_id: {dtype_id}")


def encode_delta(delta: np.ndarray, dtype_id: int) -> bytes:
    if dtype_id == 0:
        return delta.astype(np.float16).tobytes()
    if dtype_id == 1:
        max_abs = float(np.max(np.abs(delta)))
        scale = max_abs / 127.0 if max_abs else 1.0
        q = np.clip(np.rint(delta / scale), -127, 127).astype(np.int8)
        return q.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    if dtype_id == 2:
        flat = delta.reshape(-1)
        max_abs = float(np.max(np.abs(flat)))
        scale = max_abs / 7.0 if max_abs else 1.0
        q = np.clip(np.rint(flat / scale), -7, 7).astype(np.int8)
        if q.size % 2:
            q = np.pad(q, (0, 1))
        low = (q[0::2] & 0x0F).astype(np.uint8)
        high = ((q[1::2] & 0x0F) << 4).astype(np.uint8)
        packed = low | high
        return packed.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    raise ValueError(f"unsupported dtype_id: {dtype_id}")


def compute_delta(
    *,
    activation_payload: bytes,
    dtype_id: int,
    batch: int,
    block_size: int,
    hidden: int,
    rank: int,
    out_features: int,
    seed: int,
) -> tuple[bytes, dict[str, float | int]]:
    start = time.perf_counter_ns()
    decode_start = start
    x = decode_activation(
        int(dtype_id),
        activation_payload,
        int(batch),
        int(hidden),
        int(block_size),
    )
    decode_ms = (time.perf_counter_ns() - decode_start) / 1_000_000
    a, b = lora_weights(int(hidden), int(out_features), int(rank), seed)
    gemm_start = time.perf_counter_ns()
    delta = (x @ a) @ b
    gemm_ms = (time.perf_counter_ns() - gemm_start) / 1_000_000
    encode_start = time.perf_counter_ns()
    delta_payload = encode_delta(delta, int(dtype_id))
    encode_ms = (time.perf_counter_ns() - encode_start) / 1_000_000
    compute_ms = (time.perf_counter_ns() - start) / 1_000_000
    return delta_payload, {
        "compute_ms": compute_ms,
        "decode_ms": decode_ms,
        "delta_bytes": len(delta_payload),
        "encode_ms": encode_ms,
        "gemm_ms": gemm_ms,
    }


def parse_stage_batch_request(
    frame: bytes,
) -> tuple[dict, list[dict]]:
    if len(frame) < HEADER.size:
        raise ValueError("stage-batch frame is too small")
    meta_size, body_size = HEADER.unpack(frame[:HEADER.size])
    frame_size = HEADER.size + int(meta_size) + int(body_size)
    if frame_size != len(frame):
        raise ValueError("stage-batch frame size mismatch")
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    try:
        meta = json.loads(frame[meta_start:body_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("stage-batch frame metadata is not JSON") from exc
    if meta.get("request_type") != "edge_lora_stage_batch_v1":
        raise ValueError("not a stage-batch request")
    body = frame[body_start:body_start + body_size]
    offset = 0
    segment_count, offset = read_u64(body, offset)
    meta_segments = meta.get("segments", [])
    if int(segment_count) != len(meta_segments):
        raise ValueError("stage-batch segment count mismatch")
    segments = []
    for meta_segment in meta_segments:
        payload_size, offset = read_u64(body, offset)
        activation_payload = body[offset:offset + payload_size]
        offset += payload_size
        if payload_size != int(meta_segment["activation_payload_size"]):
            raise ValueError("stage-batch activation payload size mismatch")
        segments.append({
            **meta_segment,
            "activation_payload": activation_payload,
        })
    if offset != len(body):
        raise ValueError("stage-batch request has trailing bytes")
    return meta, segments


def encode_stage_batch_response(
    request_meta: dict,
    segments: list[dict],
    *,
    worker_meta: dict,
) -> bytes:
    body_parts: list[bytes] = []
    meta_segments = []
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


def handle_stage_batch_request(payload: bytes, seed: int) -> bytes:
    request_meta, segments = parse_stage_batch_request(payload)
    response_segments = []
    segment_metas = []
    start = time.perf_counter_ns()
    for segment in segments:
        row_count = int(segment["row_count"])
        block_size = int(segment.get("block_size", 1))
        if row_count % block_size != 0:
            raise ValueError("stage-batch row_count must divide block_size")
        output_shape = list(segment["output_shape"])
        delta_payload, segment_meta = compute_delta(
            activation_payload=segment["activation_payload"],
            dtype_id=int(segment["dtype_id"]),
            batch=row_count // block_size,
            block_size=block_size,
            hidden=int(segment["x_width"]),
            rank=int(segment["rank"]),
            out_features=int(output_shape[-1]),
            seed=seed + int(segment.get("segment_index", 0)),
        )
        response_segments.append({
            **segment,
            "delta_payload": delta_payload,
        })
        segment_metas.append({
            "segment_index": int(segment.get("segment_index", 0)),
            "layer_name": segment.get("layer_name"),
            **segment_meta,
        })
    compute_ms = (time.perf_counter_ns() - start) / 1_000_000
    return encode_stage_batch_response(
        request_meta,
        response_segments,
        worker_meta={
            "backend": "numpy_stage_batch_worker",
            "compute_ms": compute_ms,
            "segment_count": len(segments),
            "segment_metas": segment_metas,
        },
    )


def handle_connection(conn: socket.socket, seed: int) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        request_id, payload = recv_frame(conn)
        if request_id == 0 and not payload:
            break
        if len(payload) >= HEADER.size:
            try:
                response = handle_stage_batch_request(payload, seed)
                send_frame(conn, request_id, response)
                continue
            except ValueError:
                pass
        hidden, rank, batch, block_size, dtype_id = struct.unpack(
            "!QQQQQ", payload[:40])
        activation_payload = payload[40:]
        delta_payload, response_meta = compute_delta(
            activation_payload=activation_payload,
            dtype_id=int(dtype_id),
            batch=int(batch),
            block_size=int(block_size),
            hidden=int(hidden),
            rank=int(rank),
            out_features=int(hidden),
            seed=seed,
        )
        meta = json.dumps({
            "compute_ms": response_meta["compute_ms"],
            "decode_ms": response_meta["decode_ms"],
            "delta_bytes": len(delta_payload),
            "encode_ms": response_meta["encode_ms"],
            "gemm_ms": response_meta["gemm_ms"],
        }).encode("utf-8")
        response = HEADER.pack(len(meta), len(delta_payload))
        response += meta
        response += delta_payload
        send_frame(conn, request_id, response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9040)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(json.dumps({"event": "listening", "port": args.port}), flush=True)
        while True:
            conn, peer = server.accept()
            with conn:
                print(json.dumps({"event": "accepted", "peer": peer}),
                      flush=True)
                try:
                    handle_connection(conn, args.seed)
                except ConnectionError:
                    pass
                print(json.dumps({"event": "closed"}), flush=True)


if __name__ == "__main__":
    main()
