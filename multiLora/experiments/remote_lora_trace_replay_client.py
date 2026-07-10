#!/usr/bin/env python3
"""Replay trace-level scheduler decisions against the persistent LoRA worker."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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


def send_frame(sock: socket.socket, request_id: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, recv_exact(sock, payload_size)


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = round((len(ordered) - 1) * q / 100)
    return ordered[idx]


def encode_dense_activation(x: np.ndarray, dtype: str) -> tuple[int, bytes]:
    if dtype == "fp16":
        return 0, x.astype(np.float16).tobytes()
    if dtype == "int8":
        max_abs = float(np.max(np.abs(x)))
        scale = max_abs / 127.0 if max_abs else 1.0
        q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        return 1, q.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    if dtype == "int4":
        flat = x.reshape(-1)
        max_abs = float(np.max(np.abs(flat)))
        scale = max_abs / 7.0 if max_abs else 1.0
        q = np.clip(np.rint(flat / scale), -7, 7).astype(np.int8)
        if q.size % 2:
            q = np.pad(q, (0, 1))
        low = (q[0::2] & 0x0F).astype(np.uint8)
        high = ((q[1::2] & 0x0F) << 4).astype(np.uint8)
        packed = low | high
        return 2, packed.tobytes() + np.array([scale], dtype=np.float32).tobytes()
    raise ValueError(f"unsupported dtype: {dtype}")


def balanced_row_counts(rows: int,
                        mix: dict[str, int] | None = None) -> dict[str, int]:
    """Map unit-level precision mix to row-level mixed-wire segments."""
    if mix is None:
        mix = {"fp16": 5, "int8": 202, "int4": 45}
    total = sum(mix.values())
    counts = {name: int(round(rows * value / total))
              for name, value in mix.items()}
    diff = rows - sum(counts.values())
    counts["int8"] = counts.get("int8", 0) + diff
    return {name: count for name, count in counts.items() if count > 0}


def append_mixed_segment(payload: list[bytes], x: np.ndarray,
                         dtype: str) -> None:
    segment_dtype_id, segment = encode_dense_activation(x, dtype)
    payload.append(struct.pack("!QQQ", segment_dtype_id, x.shape[0],
                               len(segment)))
    payload.append(segment)


def encode_mixed_activation(rng: np.random.Generator, batch: int,
                            block_size: int, hidden: int,
                            dtype_id: int = 3) -> tuple[int, bytes]:
    mixed_dtype_id = dtype_id
    rows = batch * block_size
    x = rng.standard_normal((rows, hidden), dtype=np.float32)
    counts = balanced_row_counts(rows)
    payload = [struct.pack("!Q", len(counts))]
    offset = 0
    for dtype in ("fp16", "int8", "int4"):
        count = counts.get(dtype, 0)
        if not count:
            continue
        append_mixed_segment(payload, x[offset:offset + count], dtype)
        offset += count
    return mixed_dtype_id, b"".join(payload)


def encode_plan_mixed_activation(rng: np.random.Generator, batch: int,
                                 block_size: int, hidden: int,
                                 plan_path: Path,
                                 dtype_id: int = 3) -> tuple[int, bytes]:
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    plan = list(plan_data["plan"])
    planned_layers = sum(len(item["layers"]) for item in plan)
    if planned_layers != block_size:
        raise ValueError(
            f"mixed wire plan covers {planned_layers} layers, but "
            f"--block-size is {block_size}")
    rows = batch * block_size
    x = rng.standard_normal((rows, hidden), dtype=np.float32)
    payload = [struct.pack("!Q", len(plan))]
    offset = 0
    for item in plan:
        dtype = str(item["dtype"])
        count = batch * len(item["layers"])
        append_mixed_segment(payload, x[offset:offset + count], dtype)
        offset += count
    return dtype_id, b"".join(payload)


def encode_activation(rng: np.random.Generator, dtype: str, batch: int,
                      block_size: int, hidden: int,
                      mixed_wire_plan: Path | None = None) -> tuple[int, bytes]:
    if dtype == "mixed_plan":
        if mixed_wire_plan is None:
            raise ValueError("--mixed-wire-plan is required for mixed_plan")
        return encode_plan_mixed_activation(
            rng, batch, block_size, hidden, mixed_wire_plan)
    if dtype == "mixed_plan_grouped_current":
        if mixed_wire_plan is None:
            raise ValueError("--mixed-wire-plan is required for "
                             "mixed_plan_grouped_current")
        return encode_plan_mixed_activation(
            rng, batch, block_size, hidden, mixed_wire_plan, dtype_id=5)
    if dtype == "mixed_balanced":
        return encode_mixed_activation(rng, batch, block_size, hidden)
    if dtype == "mixed_balanced_grouped_current":
        return encode_mixed_activation(rng, batch, block_size, hidden,
                                       dtype_id=5)
    if dtype == "mixed_balanced_naive":
        return encode_mixed_activation(rng, batch, block_size, hidden,
                                       dtype_id=4)
    x = rng.standard_normal((batch * block_size, hidden), dtype=np.float32)
    return encode_dense_activation(x, dtype)


def load_decisions(trace_path: Path, policy: str, limit: int) -> list[dict[str, Any]]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    row = next(item for item in data["rows"] if item["policy"] == policy)
    decisions = list(row["sample_decisions"])
    if limit:
        decisions = decisions[:limit]
    return decisions


def wire_dtype(decision_precision: str, balanced_wire_dtype: str) -> str:
    if decision_precision in {"fp16", "int8", "int4"}:
        return decision_precision
    if decision_precision == "sensitivity_balanced":
        return balanced_wire_dtype
    raise ValueError(f"unsupported scheduler precision: {decision_precision}")


def scheduler_bytes_factor(decision: dict[str, Any],
                           hidden_size: int,
                           block_size: int,
                           batch: int) -> float:
    if "bytes_factor" in decision:
        return float(decision["bytes_factor"])
    if "activation_bytes" in decision:
        fp16_bytes = 2.0 * hidden_size * block_size * batch
        return float(decision["activation_bytes"]) / fp16_bytes
    return 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rtts = [float(row["roundtrip_ms"]) for row in rows]
    compute = [float(row["compute_ms"]) for row in rows]
    decode = [float(row.get("decode_ms", 0.0)) for row in rows]
    encode = [float(row.get("encode_ms", 0.0)) for row in rows]
    gemm = [float(row.get("gemm_ms", 0.0)) for row in rows]
    activation = [int(row["activation_bytes"]) for row in rows]
    delta = [int(row["delta_bytes"]) for row in rows]
    scheduler_bytes = [float(row["scheduler_bytes_factor"]) for row in rows]
    out = {
        "requests": len(rows),
        "mean_roundtrip_ms": statistics.mean(rtts),
        "p50_roundtrip_ms": statistics.median(rtts),
        "p95_roundtrip_ms": pct(rtts, 95),
        "mean_compute_ms": statistics.mean(compute),
        "mean_decode_ms": statistics.mean(decode),
        "mean_encode_ms": statistics.mean(encode),
        "mean_gemm_ms": statistics.mean(gemm),
        "mean_activation_bytes": statistics.mean(activation),
        "mean_delta_bytes": statistics.mean(delta),
        "mean_scheduler_bytes_factor": statistics.mean(scheduler_bytes),
        "scheduler_precision_counts": dict(Counter(
            row["scheduler_precision"] for row in rows)),
        "wire_dtype_counts": dict(Counter(row["wire_dtype"] for row in rows)),
    }
    by_dtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dtype[str(row["wire_dtype"])].append(row)
    out["by_wire_dtype"] = {
        dtype: {
            "requests": len(items),
            "mean_roundtrip_ms": statistics.mean(
                float(item["roundtrip_ms"]) for item in items),
            "p95_roundtrip_ms": pct(
                [float(item["roundtrip_ms"]) for item in items], 95),
            "mean_compute_ms": statistics.mean(
                float(item["compute_ms"]) for item in items),
            "mean_decode_ms": statistics.mean(
                float(item.get("decode_ms", 0.0)) for item in items),
            "mean_encode_ms": statistics.mean(
                float(item.get("encode_ms", 0.0)) for item in items),
            "mean_gemm_ms": statistics.mean(
                float(item.get("gemm_ms", 0.0)) for item in items),
            "mean_activation_bytes": statistics.mean(
                int(item["activation_bytes"]) for item in items),
            "mean_delta_bytes": statistics.mean(
                int(item["delta_bytes"]) for item in items),
        }
        for dtype, items in sorted(by_dtype.items())
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9040)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--policy", default="ours_dynamic_slo_quality")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--out-size", type=int,
                        help="Output feature size for non-square LoRA "
                             "modules. Defaults to --hidden-size.")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=28)
    parser.add_argument("--balanced-wire-dtype", default="int8",
                        choices=["fp16", "int8", "int4", "mixed_balanced",
                                 "mixed_balanced_grouped_current",
                                 "mixed_balanced_naive", "mixed_plan",
                                 "mixed_plan_grouped_current"])
    parser.add_argument("--mixed-wire-plan", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    decisions = load_decisions(Path(args.trace), args.policy, args.limit)
    out_size = args.out_size or args.hidden_size
    rng = np.random.default_rng(args.seed)
    rows = []
    request_id = 1
    with socket.create_connection((args.host, args.port), timeout=60) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for decision in decisions:
            dtype = wire_dtype(
                str(decision["precision"]), args.balanced_wire_dtype)
            dtype_id, activation_payload = encode_activation(
                rng, dtype, args.batch, args.block_size, args.hidden_size,
                args.mixed_wire_plan)
            payload = struct.pack(
                "!QQQQQQ",
                args.hidden_size,
                args.rank,
                args.batch,
                args.block_size,
                dtype_id,
                out_size,
            ) + activation_payload
            start = time.perf_counter_ns()
            send_frame(sock, request_id, payload)
            response_id, response = recv_frame(sock)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            if response_id != request_id:
                raise RuntimeError("response id mismatch")
            meta_size, got_delta = HEADER.unpack(response[:HEADER.size])
            meta = json.loads(response[HEADER.size:HEADER.size + meta_size])
            rows.append({
                "request_id": int(decision["request_id"]),
                "hidden_size": args.hidden_size,
                "out_size": out_size,
                "scheduler_precision": str(decision["precision"]),
                "wire_dtype": dtype,
                "scheduler_bytes_factor": scheduler_bytes_factor(
                    decision, args.hidden_size, args.block_size, args.batch),
                "scheduler_ttft_ms": float(decision["ttft_ms"]),
                "scheduler_slo_hit": bool(decision["slo_hit"]),
                "cache_hit": bool(decision["cache_hit"]),
                "activation_bytes": len(activation_payload),
                "delta_bytes": int(got_delta),
                "roundtrip_ms": elapsed_ms,
                "backend": str(meta.get("backend", "")),
                "compute_ms": float(meta["compute_ms"]),
                "meta_delta_bytes": int(meta.get("delta_bytes", 0)),
                "decode_ms": float(meta.get("decode_ms", 0.0)),
                "encode_ms": float(meta.get("encode_ms", 0.0)),
                "gemm_ms": float(meta.get("gemm_ms", 0.0)),
            })
            request_id += 1
        send_frame(sock, 0, b"")

    result = {
        "benchmark": "remote_lora_trace_replay_client",
        "trace": args.trace,
        "policy": args.policy,
        "balanced_wire_dtype": args.balanced_wire_dtype,
        "hidden_size": args.hidden_size,
        "out_size": out_size,
        "rank": args.rank,
        "batch": args.batch,
        "block_size": args.block_size,
        "summary": summarize(rows),
        "rows": rows,
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
