#!/usr/bin/env python3
"""Ping a remote edge DiT LoRA worker using the transport_ping op."""

from __future__ import annotations

import argparse
import json
import socket
import struct

FRAME_HEADER = struct.Struct("!I")


def send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(FRAME_HEADER.pack(len(payload)) + payload)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    left = size
    while left:
        chunk = sock.recv(left)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def recv_frame(sock: socket.socket) -> bytes:
    (size,) = FRAME_HEADER.unpack(recv_exact(sock, FRAME_HEADER.size))
    return recv_exact(sock, size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=9260)
    ap.add_argument("--adapter-id", default="zimage_distill_patch")
    ap.add_argument("--module-name", default="layers.0.attention.to_q")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--in-features", type=int, default=3840)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--timeout-s", type=float, default=30.0)
    args = ap.parse_args()

    header = {
        "op": "transport_ping",
        "adapter_id": args.adapter_id,
        "module_name": args.module_name,
        "rows": args.rows,
        "in_features": args.in_features,
        "out_features": args.in_features,
        "precision": args.precision,
    }
    # The worker drains a second frame before checking the op.
    dummy_payload = bytes(args.rows * args.in_features * 2)
    with socket.create_connection((args.host, args.port), timeout=args.timeout_s) as sock:
        sock.settimeout(args.timeout_s)
        send_frame(sock, json.dumps(header, sort_keys=True).encode("utf-8"))
        send_frame(sock, dummy_payload)
        reply = json.loads(recv_frame(sock).decode("utf-8"))
    print(json.dumps(reply, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
