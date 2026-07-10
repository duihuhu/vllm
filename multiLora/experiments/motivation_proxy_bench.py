#!/usr/bin/env python3
"""Proxy motivation benchmarks for edge-owned LoRA serving.

The benchmark uses synthetic LoRA adapter files and numpy kernels so it can run
before the full Jetson PyTorch/CUDA stack is installed. It provides early data
for three motivation claims:

1. Jetson SSD can act as a large private LoRA repository, but cold loading is
   slower than hot CPU-cache hits.
2. LoRA residual compute is small compared with cloud-edge remote RTT in a
   high-latency link.
3. Activation compression reduces bytes but introduces delta error.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def write_json(path: str | None, data: object) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)


def make_adapter(path: Path, bytes_per_adapter: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    chunk = 1024 * 1024
    remaining = bytes_per_adapter
    with path.open("wb") as f:
        while remaining:
            size = min(chunk, remaining)
            data = rng.integers(0, 256, size=size, dtype=np.uint8)
            f.write(data.tobytes())
            remaining -= size


def run_cache(args: argparse.Namespace) -> None:
    repo = Path(args.repo)
    repo.mkdir(parents=True, exist_ok=True)
    bytes_per_adapter = args.adapter_mb * 1024 * 1024
    paths = [repo / f"adapter_{i:05d}.bin" for i in range(args.adapters)]

    created = 0
    for i, path in enumerate(paths):
        if not path.exists() or path.stat().st_size != bytes_per_adapter:
            make_adapter(path, bytes_per_adapter, seed=args.seed + i)
            created += 1

    rng = random.Random(args.seed)
    hot_ids = list(range(min(args.hot_set, args.adapters)))
    cold_ids = list(range(args.adapters))
    cpu_cache: dict[int, bytes] = {}

    def load_adapter(adapter_id: int) -> tuple[float, int]:
        start = time.perf_counter_ns()
        if adapter_id in cpu_cache:
            data = cpu_cache[adapter_id]
        else:
            data = paths[adapter_id].read_bytes()
            if len(cpu_cache) >= args.cpu_cache:
                cpu_cache.pop(next(iter(cpu_cache)))
            cpu_cache[adapter_id] = data
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        return elapsed_ms, len(data)

    # Warm cache with the hot set.
    for adapter_id in hot_ids[:args.cpu_cache]:
        load_adapter(adapter_id)

    latencies = []
    hit_flags = []
    bytes_read = []
    for _ in range(args.requests):
        if rng.random() < args.hot_prob and hot_ids:
            adapter_id = rng.choice(hot_ids)
        else:
            adapter_id = rng.choice(cold_ids)
        was_hit = adapter_id in cpu_cache
        elapsed_ms, size = load_adapter(adapter_id)
        latencies.append(elapsed_ms)
        hit_flags.append(was_hit)
        bytes_read.append(size)

    result = {
        "benchmark": "cache",
        "repo": str(repo),
        "created_adapters": created,
        "adapters": args.adapters,
        "adapter_mb": args.adapter_mb,
        "hot_set": args.hot_set,
        "cpu_cache": args.cpu_cache,
        "requests": args.requests,
        "hot_prob": args.hot_prob,
        "hit_rate": sum(hit_flags) / len(hit_flags),
        "mean_load_ms": statistics.mean(latencies),
        "p50_load_ms": statistics.median(latencies),
        "p95_load_ms": percentile(latencies, 95),
        "max_load_ms": max(latencies),
        "total_payload_mb": sum(bytes_read) / 1024 / 1024,
    }
    print(json.dumps(result, sort_keys=True))
    write_json(args.output, result)


def quantize_int8(x: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(x)) / 127.0
    if scale == 0:
        return x.copy()
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q.astype(np.float32) * scale


def quantize_int4(x: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(x)) / 7.0
    if scale == 0:
        return x.copy()
    q = np.clip(np.round(x / scale), -7, 7).astype(np.int8)
    return q.astype(np.float32) * scale


def sparsify_topk(x: np.ndarray, keep_ratio: float) -> np.ndarray:
    if keep_ratio >= 1:
        return x.copy()
    flat = np.abs(x).reshape(-1)
    k = max(1, int(flat.size * keep_ratio))
    threshold = np.partition(flat, flat.size - k)[flat.size - k]
    return np.where(np.abs(x) >= threshold, x, 0.0).astype(np.float32)


def run_compute(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    results = []
    for hidden in args.hidden_sizes:
        for rank in args.ranks:
            x = rng.standard_normal((args.batch, hidden), dtype=np.float32)
            a = rng.standard_normal((hidden, rank), dtype=np.float32)
            b = rng.standard_normal((rank, hidden), dtype=np.float32)

            # Warmup.
            for _ in range(args.warmup):
                _ = (x @ a) @ b

            latencies = []
            for _ in range(args.iterations):
                start = time.perf_counter_ns()
                delta = (x @ a) @ b
                latencies.append((time.perf_counter_ns() - start) / 1_000_000)

            result = {
                "benchmark": "compute",
                "hidden_size": hidden,
                "rank": rank,
                "batch": args.batch,
                "mean_ms": statistics.mean(latencies),
                "p50_ms": statistics.median(latencies),
                "p95_ms": percentile(latencies, 95),
                "delta_norm": float(np.linalg.norm(delta)),
            }
            results.append(result)
            print(json.dumps(result, sort_keys=True))
    write_json(args.output, results)


def run_compression(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    results = []
    for hidden in args.hidden_sizes:
        for rank in args.ranks:
            x = rng.standard_normal((args.batch, hidden), dtype=np.float32)
            a = rng.standard_normal((hidden, rank), dtype=np.float32)
            b = rng.standard_normal((rank, hidden), dtype=np.float32)
            baseline = (x @ a) @ b
            baseline_norm = np.linalg.norm(baseline)

            variants = {
                "fp16": x.astype(np.float16).astype(np.float32),
                "int8": quantize_int8(x),
                "int4": quantize_int4(x),
                "sparse_50": sparsify_topk(x, 0.5),
                "sparse_25": sparsify_topk(x, 0.25),
            }
            bytes_fp16 = x.size * 2
            for name, xq in variants.items():
                delta = (xq @ a) @ b
                rel_error = np.linalg.norm(delta - baseline) / baseline_norm
                if name == "fp16":
                    bytes_payload = bytes_fp16
                elif name == "int8":
                    bytes_payload = x.size
                elif name == "int4":
                    bytes_payload = (x.size + 1) // 2
                elif name == "sparse_50":
                    bytes_payload = int(bytes_fp16 * 0.5)
                else:
                    bytes_payload = int(bytes_fp16 * 0.25)
                result = {
                    "benchmark": "compression",
                    "hidden_size": hidden,
                    "rank": rank,
                    "batch": args.batch,
                    "method": name,
                    "activation_bytes": bytes_payload,
                    "bytes_reduction_vs_fp16": 1.0 - bytes_payload / bytes_fp16,
                    "relative_delta_error": float(rel_error),
                }
                results.append(result)
                print(json.dumps(result, sort_keys=True))
    write_json(args.output, results)


def run_layer_proxy(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    # Simulate per-layer LoRA delta contributions with a skewed importance
    # distribution. This validates the top-k/random-k experiment pipeline. It is
    # not a replacement for real adapter quality evaluation.
    layer_ids = np.arange(args.layers)
    importance = np.exp(-layer_ids / args.decay)
    importance = importance / importance.sum()
    # Add mild noise so the ranking is not a perfectly smooth curve.
    noisy_importance = importance * rng.uniform(0.7, 1.3, size=args.layers)
    noisy_importance = noisy_importance / noisy_importance.sum()
    ranking = list(np.argsort(-noisy_importance))

    results = []
    for k in args.keep:
        top_layers = set(ranking[:k])
        random_scores = []
        for _ in range(args.random_trials):
            random_layers = set(rng.choice(args.layers, size=k, replace=False))
            random_scores.append(float(noisy_importance[list(random_layers)].sum()))
        early_layers = set(range(k))
        middle_start = max(0, args.layers // 2 - k // 2)
        middle_layers = set(range(middle_start, min(args.layers, middle_start + k)))
        late_layers = set(range(args.layers - k, args.layers))

        result = {
            "benchmark": "layer_proxy",
            "layers": args.layers,
            "keep": k,
            "topk_quality_retention": float(noisy_importance[list(top_layers)].sum()),
            "random_quality_retention_mean": statistics.mean(random_scores),
            "random_quality_retention_p95": percentile(random_scores, 95),
            "early_quality_retention": float(noisy_importance[list(early_layers)].sum()),
            "middle_quality_retention": float(noisy_importance[list(middle_layers)].sum()),
            "late_quality_retention": float(noisy_importance[list(late_layers)].sum()),
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    write_json(args.output, results)


def run_lora_ablation_proxy(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((args.batch, args.hidden_size), dtype=np.float32)
    layer_scale = np.exp(-np.arange(args.layers, dtype=np.float32) / args.decay)

    deltas = []
    for layer_id, scale in enumerate(layer_scale):
        a = rng.standard_normal(
            (args.hidden_size, args.rank), dtype=np.float32) * scale
        b = rng.standard_normal(
            (args.rank, args.hidden_size), dtype=np.float32) / args.rank
        deltas.append((x @ a) @ b)

    full_delta = np.sum(np.stack(deltas, axis=0), axis=0)
    full_norm = float(np.linalg.norm(full_delta))
    layer_norms = np.array([np.linalg.norm(delta) for delta in deltas])
    ranking = [int(i) for i in np.argsort(-layer_norms)]

    def eval_layers(name: str, selected: list[int], method: str = "fp32") -> dict:
        selected_deltas = []
        for layer_id in selected:
            delta = deltas[layer_id]
            if method == "int8":
                delta = quantize_int8(delta)
            elif method == "int4":
                delta = quantize_int4(delta)
            selected_deltas.append(delta)
        if selected_deltas:
            approx = np.sum(np.stack(selected_deltas, axis=0), axis=0)
        else:
            approx = np.zeros_like(full_delta)
        rel_error = float(np.linalg.norm(approx - full_delta) / full_norm)
        cosine = float(
            np.sum(approx * full_delta) /
            ((np.linalg.norm(approx) * full_norm) + 1e-12))
        quality_proxy = max(0.0, 1.0 - rel_error)
        return {
            "benchmark": "lora_ablation_proxy",
            "strategy": name,
            "layers": args.layers,
            "keep": len(selected),
            "hidden_size": args.hidden_size,
            "rank": args.rank,
            "batch": args.batch,
            "method": method,
            "relative_delta_error": rel_error,
            "cosine_to_full_delta": cosine,
            "quality_proxy": quality_proxy,
            "selected_layers": [int(layer_id) for layer_id in selected],
        }

    results = [
        eval_layers("no_lora", [], "fp32"),
        eval_layers("full_lora", list(range(args.layers)), "fp32"),
        eval_layers("full_lora_int8", list(range(args.layers)), "int8"),
        eval_layers("full_lora_int4", list(range(args.layers)), "int4"),
    ]

    for k in args.keep:
        top_layers = list(ranking[:k])
        early_layers = list(range(k))
        middle_start = max(0, args.layers // 2 - k // 2)
        middle_layers = list(range(middle_start, min(args.layers, middle_start + k)))
        late_layers = list(range(args.layers - k, args.layers))

        results.append(eval_layers(f"top{k}", top_layers, "fp32"))
        results.append(eval_layers(f"top{k}_int8", top_layers, "int8"))
        results.append(eval_layers(f"top{k}_int4", top_layers, "int4"))
        results.append(eval_layers(f"early{k}", early_layers, "fp32"))
        results.append(eval_layers(f"middle{k}", middle_layers, "fp32"))
        results.append(eval_layers(f"late{k}", late_layers, "fp32"))

        random_quality = []
        random_cosine = []
        for _ in range(args.random_trials):
            selected = [int(i) for i in rng.choice(args.layers, size=k, replace=False)]
            row = eval_layers(f"random{k}", selected, "fp32")
            random_quality.append(row["quality_proxy"])
            random_cosine.append(row["cosine_to_full_delta"])
        results.append({
            "benchmark": "lora_ablation_proxy",
            "strategy": f"random{k}",
            "layers": args.layers,
            "keep": k,
            "hidden_size": args.hidden_size,
            "rank": args.rank,
            "batch": args.batch,
            "method": "fp32",
            "quality_proxy_mean": statistics.mean(random_quality),
            "quality_proxy_p95": percentile(random_quality, 95),
            "cosine_to_full_delta_mean": statistics.mean(random_cosine),
            "cosine_to_full_delta_p95": percentile(random_cosine, 95),
            "random_trials": args.random_trials,
        })

    for row in results:
        print(json.dumps(row, sort_keys=True))
    write_json(args.output, results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    cache = subparsers.add_parser("cache")
    cache.add_argument("--repo", required=True)
    cache.add_argument("--adapters", type=int, default=128)
    cache.add_argument("--adapter-mb", type=int, default=16)
    cache.add_argument("--hot-set", type=int, default=16)
    cache.add_argument("--cpu-cache", type=int, default=16)
    cache.add_argument("--requests", type=int, default=256)
    cache.add_argument("--hot-prob", type=float, default=0.8)
    cache.add_argument("--seed", type=int, default=1)
    cache.add_argument("--output")
    cache.set_defaults(func=run_cache)

    compute = subparsers.add_parser("compute")
    compute.add_argument("--hidden-sizes", type=int, nargs="+",
                         default=[2048, 4096, 5120])
    compute.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    compute.add_argument("--batch", type=int, default=1)
    compute.add_argument("--warmup", type=int, default=5)
    compute.add_argument("--iterations", type=int, default=20)
    compute.add_argument("--seed", type=int, default=1)
    compute.add_argument("--output")
    compute.set_defaults(func=run_compute)

    compression = subparsers.add_parser("compression")
    compression.add_argument("--hidden-sizes", type=int, nargs="+",
                             default=[2048, 4096, 5120])
    compression.add_argument("--ranks", type=int, nargs="+",
                             default=[4, 8, 16, 32])
    compression.add_argument("--batch", type=int, default=1)
    compression.add_argument("--seed", type=int, default=1)
    compression.add_argument("--output")
    compression.set_defaults(func=run_compression)

    layer_proxy = subparsers.add_parser("layer-proxy")
    layer_proxy.add_argument("--layers", type=int, default=32)
    layer_proxy.add_argument("--keep", type=int, nargs="+",
                             default=[1, 2, 4, 8, 16])
    layer_proxy.add_argument("--decay", type=float, default=9.0)
    layer_proxy.add_argument("--random-trials", type=int, default=200)
    layer_proxy.add_argument("--seed", type=int, default=1)
    layer_proxy.add_argument("--output")
    layer_proxy.set_defaults(func=run_layer_proxy)

    lora_ablation = subparsers.add_parser("lora-ablation-proxy")
    lora_ablation.add_argument("--layers", type=int, default=32)
    lora_ablation.add_argument("--hidden-size", type=int, default=4096)
    lora_ablation.add_argument("--rank", type=int, default=16)
    lora_ablation.add_argument("--batch", type=int, default=1)
    lora_ablation.add_argument("--keep", type=int, nargs="+",
                               default=[1, 2, 4, 8, 16])
    lora_ablation.add_argument("--decay", type=float, default=9.0)
    lora_ablation.add_argument("--random-trials", type=int, default=200)
    lora_ablation.add_argument("--seed", type=int, default=1)
    lora_ablation.add_argument("--output")
    lora_ablation.set_defaults(func=run_lora_ablation_proxy)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
