#!/usr/bin/env python3
"""Loopback verifier for the stage-batch proxy worker protocol."""

from __future__ import annotations

import json
import socket
import struct
import threading
from contextlib import closing
from typing import Any

from remote_lora_stage_batch_proxy_worker import (
    HEADER,
    WORKER_REQUEST_HEADER,
    WorkerPool,
    append_u64,
    execute_stage_batch,
    parse_stage_batch_request,
    recv_frame,
    send_frame,
)


def free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fake_worker(port: int, out_features: int, ready: threading.Event) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(1)
        ready.set()
        conn, _ = server.accept()
        with conn:
            while True:
                request_id, payload = recv_frame(conn)
                if request_id == 0 and not payload:
                    return
                fields = WORKER_REQUEST_HEADER.unpack(
                    payload[:WORKER_REQUEST_HEADER.size])
                rows = int(fields[2]) * int(fields[3])
                dtype_id = int(fields[4])
                assert dtype_id == 0
                assert int(fields[5]) == out_features
                delta = bytes(rows * out_features * 2)
                meta = json.dumps({
                    "backend": "fake_loopback_worker",
                    "rows": rows,
                    "out_features": out_features,
                }).encode("utf-8")
                response = HEADER.pack(len(meta), len(delta)) + meta + delta
                send_frame(conn, request_id, response)


def build_stage_request(worker_ports: list[int]) -> bytes:
    body_parts: list[bytes] = []
    meta_segments: list[dict[str, Any]] = []
    append_u64(body_parts, len(worker_ports))
    for index, port in enumerate(worker_ports):
        x_width = 2 + index
        output_width = 3 + index
        activation = bytes(x_width * 2)
        meta_segment = {
            "segment_index": index,
            "layer_name": f"model.layers.0.fake.module_{index}",
            "group_id": "layer0_fake",
            "dependency_stage": "attention_input",
            "adapter_identity": "adapter_a",
            "wire_dtype": "fp16",
            "request_ids": ["req_a"],
            "x_shape": [1, x_width],
            "output_shape": [1, output_width],
            "x_width": x_width,
            "output_width": output_width,
            "row_count": 1,
            "dtype_id": 0,
            "activation_codec_backend": "python",
            "activation_payload_bytes": len(activation),
            "activation_payload_size": len(activation),
            "cache_policy": "execute_only_no_activation_cache",
            "activation_cache_read": False,
            "activation_cache_write": False,
            "rank": 1,
            "block_size": 1,
            "worker_host": "127.0.0.1",
            "worker_port": port,
        }
        meta_segments.append(meta_segment)
        append_u64(body_parts, len(activation))
        body_parts.append(activation)
    body = b"".join(body_parts)
    meta = {
        "request_type": "edge_lora_stage_batch_v1",
        "group_id": "layer0_fake",
        "dependency_stage": "attention_input",
        "codec_backend": "python",
        "segment_count": len(worker_ports),
        "total_activation_payload_bytes": sum(
            int(segment["activation_payload_size"])
            for segment in meta_segments),
        "cache_policy": "execute_only_no_activation_cache",
        "activation_cache_read": False,
        "activation_cache_write": False,
        "segments": meta_segments,
    }
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    return HEADER.pack(len(meta_bytes), len(body)) + meta_bytes + body


def main() -> None:
    ports = [free_port(), free_port()]
    ready_events = [threading.Event(), threading.Event()]
    threads = [
        threading.Thread(
            target=fake_worker,
            args=(ports[index], 3 + index, ready_events[index]),
            daemon=True,
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for event in ready_events:
        event.wait(timeout=5.0)

    request_frame = build_stage_request(ports)
    request_meta, request_segments = parse_stage_batch_request(request_frame)
    pool = WorkerPool("127.0.0.1", 5.0)
    try:
        response_frame, stage_meta = execute_stage_batch(
            request_meta,
            request_segments,
            pool,
        )
    finally:
        pool.close()

    response_meta_size, response_body_size = HEADER.unpack(
        response_frame[:HEADER.size])
    response_meta_start = HEADER.size
    response_body_start = response_meta_start + response_meta_size
    response_meta = json.loads(response_frame[response_meta_start:response_body_start])
    body = response_frame[response_body_start:response_body_start + response_body_size]
    segment_count = struct.unpack("!Q", body[:8])[0]
    assert segment_count == 2
    assert response_meta["response_type"] == "edge_lora_stage_batch_v1"
    assert response_meta["segment_count"] == 2
    assert response_meta["worker_meta"]["backend"] == (
        "python_stage_batch_proxy_to_cuda_workers")
    assert stage_meta["segment_count"] == 2
    print(json.dumps({
        "status": "pass",
        "segment_count": segment_count,
        "backend": response_meta["worker_meta"]["backend"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
