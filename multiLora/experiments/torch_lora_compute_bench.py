#!/usr/bin/env python3
"""Torch benchmark for LoRA residual compute: delta = (x A) B."""

from __future__ import annotations

import argparse
import json
import statistics

import torch


def pct(values: list[float], q: float) -> float:
    t = torch.tensor(values, dtype=torch.float64)
    return float(torch.quantile(t, q / 100.0).item())


def bench_one(
    hidden: int,
    rank: int,
    batch: int,
    dtype: torch.dtype,
    device: str,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    x = torch.randn(batch, hidden, device=device, dtype=dtype)
    a = torch.randn(hidden, rank, device=device, dtype=dtype)
    b = torch.randn(rank, hidden, device=device, dtype=dtype)

    for _ in range(warmup):
        y = (x @ a) @ b
    torch.cuda.synchronize()

    latencies = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        y = (x @ a) @ b
        end.record()
        torch.cuda.synchronize()
        latencies.append(start.elapsed_time(end))

    return {
        "benchmark": "torch_lora_compute",
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "hidden_size": hidden,
        "rank": rank,
        "batch": batch,
        "mean_ms": statistics.mean(latencies),
        "p50_ms": statistics.median(latencies),
        "p95_ms": pct(latencies, 95),
        "output_norm": float(y.norm().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-sizes", type=int, nargs="+",
                        default=[2048, 4096, 5120])
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args()

    dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.dtype]

    results = []
    for hidden in args.hidden_sizes:
        for rank in args.ranks:
            for batch in args.batches:
                result = bench_one(
                    hidden=hidden,
                    rank=rank,
                    batch=batch,
                    dtype=dtype,
                    device=args.device,
                    warmup=args.warmup,
                    iterations=args.iterations,
                )
                results.append(result)
                print(json.dumps(result, sort_keys=True), flush=True)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
