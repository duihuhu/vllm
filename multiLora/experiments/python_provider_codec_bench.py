"""Benchmark current Python edge-LoRA provider codec helpers."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.lora.edge_lora_provider import _decode_delta, _encode_activation


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = q / 100.0 * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def time_call(fn, warmup: int, iterations: int) -> list[float]:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def emit(op: str, dtype: str, shape_name: str, elems: int,
         payload_bytes: int, times: list[float]) -> dict[str, object]:
    row = {
        "benchmark": "python_provider_codec",
        "op": op,
        "dtype": dtype,
        "shape": shape_name,
        "elems": elems,
        "payload_bytes": payload_bytes,
        "mean_ms": statistics.fmean(times),
        "p50_ms": percentile(times, 50.0),
        "p95_ms": percentile(times, 95.0),
        "iterations": len(times),
    }
    print(json.dumps(row, sort_keys=True))
    return row


def run_case(shape_name: str, shape: tuple[int, int], warmup: int,
             iterations: int) -> list[dict[str, object]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.linspace(-2.0, 2.0, steps=shape[0] * shape[1],
                       device=device, dtype=torch.float16).reshape(shape)
    output = torch.empty_like(x)
    rows: list[dict[str, object]] = []

    encoded_payloads: dict[str, bytes] = {}
    for dtype in ("fp16", "int8", "int4"):
        def encode() -> bytes:
            _, payload, _ = _encode_activation(x, dtype)
            return payload

        payload = encode()
        encoded_payloads[dtype] = payload
        rows.append(
            emit("encode_d2h", dtype, shape_name, x.numel(), len(payload),
                 time_call(encode, warmup, iterations)))

    for dtype, payload in encoded_payloads.items():
        def decode() -> torch.Tensor:
            decoded, _ = _decode_delta(payload, output.shape, output, dtype)
            return decoded

        rows.append(
            emit("decode_h2d", dtype, shape_name, output.numel(),
                 len(payload), time_call(decode, warmup, iterations)))

    return rows


def main() -> None:
    warmup = 20
    iterations = 100
    out_path = Path(
        "multiLora/experiments/python_provider_codec_bench_20260628.jsonl")
    args = sys.argv[1:]
    while args:
        arg = args.pop(0)
        if arg == "--warmup":
            warmup = int(args.pop(0))
        elif arg == "--iterations":
            iterations = int(args.pop(0))
        elif arg == "--output":
            out_path = Path(args.pop(0))
        else:
            raise SystemExit(f"unknown argument: {arg}")

    shapes = {
        "rows1_hidden1024": (1, 1024),
        "rows1_hidden4096": (1, 4096),
        "rows1_hidden6144": (1, 6144),
        "rows7_hidden1024": (7, 1024),
        "rows7_hidden4096": (7, 4096),
        "rows7_hidden6144": (7, 6144),
    }
    all_rows: list[dict[str, object]] = []
    for name, shape in shapes.items():
        all_rows.extend(run_case(name, shape, warmup, iterations))
    out_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in all_rows) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
