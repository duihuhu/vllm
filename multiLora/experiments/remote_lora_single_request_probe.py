#!/usr/bin/env python3
"""Send one 6-field Edge LoRA worker request and print response metadata."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time


HEADER = struct.Struct("!QQ")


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


def activation_payload(rows: int, hidden: int, dtype_id: int) -> bytes:
    elems = rows * hidden
    if dtype_id == 0:
        return b"\0" * (elems * 2)
    if dtype_id == 1:
        return b"\0" * elems + struct.pack("<f", 1.0)
    if dtype_id == 2:
        return b"\0" * ((elems + 1) // 2) + struct.pack("<f", 1.0)
    raise ValueError(f"unsupported dtype_id: {dtype_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--in-features", type=int, default=1024)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--dtype-id", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=10.0)
    args = parser.parse_args()

    rows = args.batch * args.block_size
    payload = (
        struct.pack(
            "!QQQQQQ",
            args.in_features,
            args.rank,
            args.batch,
            args.block_size,
            args.dtype_id,
            args.out_features,
        )
        + activation_payload(rows, args.in_features, args.dtype_id)
    )
    started = time.perf_counter()
    with socket.create_connection((args.host, args.port), timeout=args.timeout_s) as sock:
        sock.settimeout(args.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_frame(sock, 1, payload)
        response_id, response = recv_frame(sock)
        send_frame(sock, 0, b"")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if response_id != 1:
        raise RuntimeError(f"response id mismatch: {response_id}")
    meta_size, delta_size = HEADER.unpack(response[: HEADER.size])
    meta = json.loads(response[HEADER.size : HEADER.size + meta_size])
    print(
        json.dumps(
            {
                "elapsed_ms": elapsed_ms,
                "meta": meta,
                "delta_size": delta_size,
                "response_bytes": len(response),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
