#!/usr/bin/env python3
"""Simulate cache-aware scheduling under Zipf/Poisson LoRA workloads."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def zipf_sampler(adapters: int, alpha: float, rng: random.Random):
    weights = [1.0 / ((idx + 1) ** alpha) for idx in range(adapters)]
    total = sum(weights)
    cdf = []
    acc = 0.0
    for weight in weights:
        acc += weight / total
        cdf.append(acc)

    def sample() -> int:
        x = rng.random()
        lo, hi = 0, adapters - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return sample


def sample_output_tokens(rng: random.Random) -> int:
    # BurstGPT-like heavy-tailed decode lengths without requiring the dataset.
    value = int(rng.lognormvariate(math.log(64), 0.85))
    return max(8, min(512, value))


def generate_trace(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    sample_adapter = zipf_sampler(args.adapters, args.zipf_alpha, rng)
    now = 0.0
    trace = []
    for request_id in range(args.requests):
        now += rng.expovariate(args.arrival_rate)
        output_tokens = sample_output_tokens(rng)
        trace.append({
            "request_id": request_id,
            "arrival_s": now,
            "adapter_id": sample_adapter(),
            "output_tokens": output_tokens,
        })
    return trace


def hot_adapters(adapters: int, slots: int) -> set[int]:
    return set(range(min(adapters, slots)))


def simulate_policy(
    trace: list[dict[str, Any]],
    args: argparse.Namespace,
    policy: str,
    cold_load_ms: float,
    remote_tpot_ms: float,
) -> dict[str, Any]:
    lru: OrderedDict[int, None] = OrderedDict()
    hot_set = hot_adapters(args.adapters, args.cache_slots)
    latencies = []
    ttfts = []
    tpots = []
    load_penalties = []
    queue_delays = []
    hits = 0
    misses = 0
    worker_heap = [0.0 for _ in range(args.edge_workers)]
    total_service_ms = 0.0

    for req in trace:
        arrival_ms = float(req["arrival_s"]) * 1000.0
        adapter_id = int(req["adapter_id"])
        output_tokens = int(req["output_tokens"])
        if policy == "no_cache":
            hit = False
        elif policy == "lru":
            hit = adapter_id in lru
        elif policy == "static_hot_prefetch":
            hit = adapter_id in hot_set or adapter_id in lru
        else:
            raise ValueError(f"unknown policy: {policy}")

        if hit:
            hits += 1
            load_ms = 0.0
        else:
            misses += 1
            load_ms = cold_load_ms

        if policy == "lru":
            lru[adapter_id] = None
            lru.move_to_end(adapter_id)
            while len(lru) > args.cache_slots:
                lru.popitem(last=False)
        elif policy == "static_hot_prefetch" and adapter_id not in hot_set:
            cold_capacity = max(0, args.cache_slots - len(hot_set))
            if cold_capacity > 0:
                lru[adapter_id] = None
                lru.move_to_end(adapter_id)
                while len(lru) > cold_capacity:
                    lru.popitem(last=False)

        queue_ms = 0.0
        service_ms = 0.0
        if args.queue_model == "edge_worker":
            worker_ready_ms = heapq.heappop(worker_heap)
            queue_ms = max(0.0, worker_ready_ms - arrival_ms)
            service_ms = remote_tpot_ms / args.effective_batch_size
            if args.load_blocks_worker and not hit:
                service_ms += load_ms
            total_service_ms += service_ms
            heapq.heappush(worker_heap, arrival_ms + queue_ms + service_ms)

        ttft_ms = args.base_ttft_ms + load_ms + remote_tpot_ms + queue_ms
        tpot_ms = remote_tpot_ms
        total_ms = ttft_ms + max(0, output_tokens - 1) * tpot_ms
        ttfts.append(ttft_ms)
        tpots.append(tpot_ms)
        latencies.append(total_ms)
        load_penalties.append(load_ms)
        queue_delays.append(queue_ms)

    total = len(trace)
    first_arrival_ms = float(trace[0]["arrival_s"]) * 1000.0
    last_arrival_ms = float(trace[-1]["arrival_s"]) * 1000.0
    trace_duration_ms = max(last_arrival_ms - first_arrival_ms, 1.0)
    capacity_ms = trace_duration_ms * args.edge_workers
    return {
        "policy": policy,
        "requests": total,
        "adapter_mb": args.adapter_mb,
        "adapters": args.adapters,
        "cache_slots": args.cache_slots,
        "zipf_alpha": args.zipf_alpha,
        "arrival_rate": args.arrival_rate,
        "queue_model": args.queue_model,
        "edge_workers": args.edge_workers,
        "effective_batch_size": args.effective_batch_size,
        "load_blocks_worker": args.load_blocks_worker,
        "cold_load_ms": cold_load_ms,
        "remote_tpot_ms": remote_tpot_ms,
        "hit_rate": hits / total,
        "miss_rate": misses / total,
        "mean_ttft_ms": mean(ttfts),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "mean_tpot_ms": mean(tpots),
        "mean_total_latency_ms": mean(latencies),
        "p95_total_latency_ms": percentile(latencies, 95),
        "mean_load_penalty_ms": mean(load_penalties),
        "p95_load_penalty_ms": percentile(load_penalties, 95),
        "mean_queue_ms": mean(queue_delays),
        "p95_queue_ms": percentile(queue_delays, 95),
        "p99_queue_ms": percentile(queue_delays, 99),
        "edge_worker_utilization": (
            total_service_ms / capacity_ms
            if args.queue_model == "edge_worker" else 0.0
        ),
        "slo_ttft_attainment": sum(
            1 for value in ttfts if value <= args.ttft_slo_ms
        ) / total,
        "slo_tpot_attainment": sum(
            1 for value in tpots if value <= args.tpot_slo_ms
        ) / total,
    }


def cold_load_ms(repo: Path, adapter_mb: int) -> float:
    if adapter_mb >= 128:
        path = repo / f"cache_bench_jetson_{adapter_mb}mb_20260625.json"
    elif adapter_mb == 64:
        path = repo / "cache_bench_jetson_64mb_20260624.json"
    elif adapter_mb == 16:
        path = repo / "cache_bench_jetson_20260624.json"
    else:
        path = repo / "cache_bench_jetson_4mb_20260624.json"
    return float(load_json(path)["p95_load_ms"])


def remote_tpot_ms(repo: Path, dtype: str, remote_layers: int,
                   block_size: int) -> float:
    rows = load_json(repo / "remote_lora_block_persistent_numpy_qwen3_20260626.json")
    row = next(
        item for item in rows
        if item["dtype"] == dtype
        and item["remote_layers"] == remote_layers
        and item["block_size"] == block_size
    )
    return float(row["estimated_per_token_ms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output", required=True)
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--adapters", type=int, default=1000)
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--arrival-rate", type=float, default=8.0)
    parser.add_argument("--arrival-rates", type=float, nargs="+")
    parser.add_argument("--cache-slots", type=int, nargs="+",
                        default=[8, 32, 128])
    parser.add_argument("--adapter-mb", type=int, nargs="+",
                        default=[64, 512])
    parser.add_argument("--dtype", default="int8")
    parser.add_argument("--remote-layers", type=int, default=28)
    parser.add_argument("--block-size", type=int, default=28)
    parser.add_argument("--base-ttft-ms", type=float, default=25.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=120.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=100.0)
    parser.add_argument("--queue-model", choices=["none", "edge_worker"],
                        default="none")
    parser.add_argument("--edge-workers", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=float, default=1.0)
    parser.add_argument("--load-blocks-worker", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    repo = Path(args.repo)
    rows = []
    rtpot = remote_tpot_ms(repo, args.dtype, args.remote_layers, args.block_size)
    arrival_rates = args.arrival_rates or [args.arrival_rate]
    for arrival_rate in arrival_rates:
        trace_args = argparse.Namespace(**vars(args))
        trace_args.arrival_rate = arrival_rate
        trace = generate_trace(trace_args)
        for adapter_mb in args.adapter_mb:
            for cache_slots in args.cache_slots:
                scoped = argparse.Namespace(**vars(args))
                scoped.arrival_rate = arrival_rate
                scoped.adapter_mb = adapter_mb
                scoped.cache_slots = cache_slots
                load_ms = cold_load_ms(repo, adapter_mb)
                for policy in ["no_cache", "lru", "static_hot_prefetch"]:
                    rows.append(simulate_policy(
                        trace, scoped, policy, load_ms, rtpot))
    result = {
        "benchmark": "workload_cache_scheduler_sim",
        "trace": {
            "requests": args.requests,
            "adapters": args.adapters,
            "zipf_alpha": args.zipf_alpha,
            "arrival_rates": arrival_rates,
        },
        "remote": {
            "dtype": args.dtype,
            "remote_layers": args.remote_layers,
            "block_size": args.block_size,
            "remote_tpot_ms": rtpot,
        },
        "queue": {
            "queue_model": args.queue_model,
            "edge_workers": args.edge_workers,
            "effective_batch_size": args.effective_batch_size,
            "load_blocks_worker": args.load_blocks_worker,
        },
        "rows": rows,
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": args.output,
        "rows": len(rows),
        "remote_tpot_ms": rtpot,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
