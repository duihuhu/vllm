#!/usr/bin/env python3
"""Measure real TCP goodput between the cloud container and edge device."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from typing import Any


FRAME_HEADER = struct.Struct("!I")
CHUNK_BYTES = 1024 * 1024


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed while receiving")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_frame(connection: socket.socket, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    connection.sendall(FRAME_HEADER.pack(len(encoded)) + encoded)


def _recv_frame(connection: socket.socket) -> dict[str, Any]:
    (size,) = FRAME_HEADER.unpack(_recv_exact(connection, FRAME_HEADER.size))
    return json.loads(_recv_exact(connection, size).decode("utf-8"))


def _send_payload(connection: socket.socket, size_bytes: int) -> float:
    remaining = size_bytes
    chunk = bytes(min(CHUNK_BYTES, size_bytes))
    started = time.perf_counter()
    while remaining:
        count = min(remaining, len(chunk))
        connection.sendall(chunk[:count])
        remaining -= count
    return (time.perf_counter() - started) * 1000.0


def _recv_payload(connection: socket.socket, size_bytes: int) -> float:
    remaining = size_bytes
    started = time.perf_counter()
    while remaining:
        chunk = connection.recv(min(CHUNK_BYTES, remaining))
        if not chunk:
            raise ConnectionError("connection closed while receiving payload")
        remaining -= len(chunk)
    return (time.perf_counter() - started) * 1000.0


def _goodput_mbps(size_bytes: int, elapsed_ms: float) -> float:
    return size_bytes * 8.0 / elapsed_ms / 1000.0


def _serve(host: str, port: int, request_count: int, timeout_s: float) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        print(json.dumps({"event": "ready", "port": port}), flush=True)
        for _ in range(request_count):
            connection, _ = server.accept()
            with connection:
                connection.settimeout(timeout_s)
                header = _recv_frame(connection)
                direction = header["direction"]
                size_bytes = int(header["size_bytes"])
                if direction == "cloud_to_edge":
                    receive_ms = _recv_payload(connection, size_bytes)
                    result = {
                        "direction": direction,
                        "receiver": "edge",
                        "size_bytes": size_bytes,
                        "receiver_elapsed_ms": receive_ms,
                        "receiver_goodput_mbps": _goodput_mbps(size_bytes, receive_ms),
                    }
                    _send_frame(connection, result)
                elif direction == "edge_to_cloud":
                    send_ms = _send_payload(connection, size_bytes)
                    _send_frame(
                        connection,
                        {
                            "direction": direction,
                            "sender": "edge",
                            "size_bytes": size_bytes,
                            "sender_elapsed_ms": send_ms,
                        },
                    )
                else:
                    raise ValueError(f"unsupported direction: {direction}")


def _run_client(
    host: str,
    port: int,
    direction: str,
    size_bytes: int,
    timeout_s: float,
) -> dict[str, Any]:
    with socket.create_connection((host, port), timeout=timeout_s) as connection:
        connection.settimeout(timeout_s)
        _send_frame(
            connection,
            {"direction": direction, "size_bytes": size_bytes},
        )
        if direction == "cloud_to_edge":
            sender_elapsed_ms = _send_payload(connection, size_bytes)
            result = _recv_frame(connection)
            result["sender"] = "cloud"
            result["sender_elapsed_ms"] = sender_elapsed_ms
            return result
        receiver_elapsed_ms = _recv_payload(connection, size_bytes)
        result = _recv_frame(connection)
        result["receiver"] = "cloud"
        result["receiver_elapsed_ms"] = receiver_elapsed_ms
        result["receiver_goodput_mbps"] = _goodput_mbps(
            size_bytes, receiver_elapsed_ms
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9264)
    parser.add_argument("--edge-host", default="100.119.106.3")
    parser.add_argument(
        "--direction",
        choices=("cloud_to_edge", "edge_to_cloud", "both"),
        default="both",
    )
    parser.add_argument("--size-mib", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    args = parser.parse_args()
    if args.server:
        _serve(args.host, args.port, args.repeat * 2, args.timeout_s)
        return
    if args.size_mib < 1 or args.repeat < 1:
        raise ValueError("size-mib and repeat must be positive")
    directions = (
        ("cloud_to_edge", "edge_to_cloud")
        if args.direction == "both"
        else (args.direction,)
    )
    results = []
    for direction in directions:
        for _ in range(args.repeat):
            results.append(
                _run_client(
                    args.edge_host,
                    args.port,
                    direction,
                    args.size_mib * 1024 * 1024,
                    args.timeout_s,
                )
            )
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
