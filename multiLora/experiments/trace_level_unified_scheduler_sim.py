#!/usr/bin/env python3
"""Trace-level proxy scheduler for edge-owned multi-LoRA serving.

The goal is not to emulate vLLM internals. It turns the measured motivation
components into explicit per-request scheduling decisions so the proposed
scheduler has a reproducible input/output artifact.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import Counter, OrderedDict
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
    value = int(rng.lognormvariate(math.log(64), 0.85))
    return max(8, min(512, value))


def generate_trace(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    sample_adapter = zipf_sampler(args.adapters, args.zipf_alpha, rng)
    now = 0.0
    trace = []
    for request_id in range(args.requests):
        now += rng.expovariate(args.arrival_rate)
        trace.append({
            "request_id": request_id,
            "arrival_s": now,
            "adapter_id": sample_adapter(),
            "output_tokens": sample_output_tokens(rng),
        })
    return trace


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


def bytes_factor_from_mix(mix: dict[str, int]) -> float:
    total = sum(mix.values())
    if total == 0:
        return 0.0
    weighted = (
        mix.get("fp16", 0) * 1.0
        + mix.get("int8", 0) * 0.5
        + mix.get("int4", 0) * 0.25
    )
    return weighted / total


def quality_table(repo: Path) -> dict[str, dict[str, Any]]:
    data = load_json(repo / "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json")
    full = next(row for row in data["precision"] if row["policy"] == "fp16")
    full_acc = float(full["target_hit_rate"])
    out = {}
    for row in data["precision"]:
        mix = row.get("precision_mix", {})
        out[str(row["policy"])] = {
            "task_accuracy": float(row["target_hit_rate"]),
            "quality_retention": (
                float(row["target_hit_rate"]) / full_acc if full_acc else 0.0
            ),
            "bytes_factor": bytes_factor_from_mix(mix),
            "precision_mix": mix,
        }
    return out


def hot_adapters(adapters: int, slots: int) -> set[int]:
    return set(range(min(adapters, slots)))


def cache_lookup(
    adapter_id: int,
    cache_policy: str,
    lru: OrderedDict[int, None],
    hot_set: set[int],
    cache_slots: int,
) -> bool:
    if cache_policy == "no_cache":
        return False
    if cache_policy == "lru":
        return adapter_id in lru
    if cache_policy == "static_hot_prefetch":
        return adapter_id in hot_set or adapter_id in lru
    raise ValueError(f"unknown cache policy: {cache_policy}")


def update_cache(
    adapter_id: int,
    cache_policy: str,
    lru: OrderedDict[int, None],
    hot_set: set[int],
    cache_slots: int,
) -> None:
    if cache_policy == "lru":
        lru[adapter_id] = None
        lru.move_to_end(adapter_id)
        while len(lru) > cache_slots:
            lru.popitem(last=False)
    elif cache_policy == "static_hot_prefetch" and adapter_id not in hot_set:
        cold_capacity = max(0, cache_slots - len(hot_set))
        if cold_capacity > 0:
            lru[adapter_id] = None
            lru.move_to_end(adapter_id)
            while len(lru) > cold_capacity:
                lru.popitem(last=False)


def scaled_remote_tpot(int8_remote_tpot_ms: float, bytes_factor: float) -> float:
    # INT8 remote_tpot is the measured anchor. Payload-dominated latency is
    # approximated by scaling relative to INT8's 0.5 byte factor.
    return int8_remote_tpot_ms * bytes_factor / 0.5


def simulate_edge_policy(
    *,
    trace: list[dict[str, Any]],
    args: argparse.Namespace,
    policy_name: str,
    cache_policy: str,
    fixed_precision: str | None,
    dynamic: bool,
    quality: dict[str, dict[str, Any]],
    int8_remote_tpot_ms: float,
    cold_ms: float,
) -> dict[str, Any]:
    lru: OrderedDict[int, None] = OrderedDict()
    hot_set = hot_adapters(args.adapters, args.cache_slots)
    worker_heap = [0.0 for _ in range(args.edge_workers)]
    decisions = []
    total_service_ms = 0.0
    hits = 0
    misses = 0

    for req in trace:
        arrival_ms = float(req["arrival_s"]) * 1000.0
        adapter_id = int(req["adapter_id"])
        output_tokens = int(req["output_tokens"])
        hit = cache_lookup(adapter_id, cache_policy, lru, hot_set, args.cache_slots)
        load_ms = 0.0 if hit else cold_ms
        if hit:
            hits += 1
        else:
            misses += 1

        worker_ready_ms = heapq.heappop(worker_heap)
        queue_ms = max(0.0, worker_ready_ms - arrival_ms)

        def predicted_ttft(precision: str) -> float:
            q = quality[precision]
            remote = scaled_remote_tpot(int8_remote_tpot_ms, q["bytes_factor"])
            return args.base_ttft_ms + load_ms + remote + queue_ms

        if dynamic:
            # Prefer the quality-preserving profile. If the current queue/cold
            # load already violates the SLO, use INT4 as a latency rescue knob.
            precision = "sensitivity_balanced"
            if predicted_ttft(precision) > args.ttft_slo_ms:
                precision = "int4"
        else:
            if fixed_precision is None:
                raise ValueError("fixed_precision is required unless dynamic")
            precision = fixed_precision

        q = quality[precision]
        remote_tpot = scaled_remote_tpot(int8_remote_tpot_ms, q["bytes_factor"])
        service_ms = remote_tpot / args.effective_batch_size
        if args.load_blocks_worker and not hit:
            service_ms += load_ms
        heapq.heappush(worker_heap, arrival_ms + queue_ms + service_ms)
        total_service_ms += service_ms
        update_cache(adapter_id, cache_policy, lru, hot_set, args.cache_slots)

        ttft_ms = args.base_ttft_ms + load_ms + remote_tpot + queue_ms
        total_ms = ttft_ms + max(0, output_tokens - 1) * remote_tpot
        decisions.append({
            "request_id": int(req["request_id"]),
            "arrival_ms": arrival_ms,
            "adapter_id": adapter_id,
            "cache_hit": hit,
            "precision": precision,
            "bytes_factor": q["bytes_factor"],
            "quality_retention": q["quality_retention"],
            "load_ms": load_ms,
            "queue_ms": queue_ms,
            "remote_tpot_ms": remote_tpot,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "slo_hit": ttft_ms <= args.ttft_slo_ms,
        })

    return summarize_decisions(
        policy_name=policy_name,
        decisions=decisions,
        trace=trace,
        total_service_ms=total_service_ms,
        edge_workers=args.edge_workers,
        hits=hits,
        misses=misses,
    )


def summarize_decisions(
    *,
    policy_name: str,
    decisions: list[dict[str, Any]],
    trace: list[dict[str, Any]],
    total_service_ms: float,
    edge_workers: int,
    hits: int,
    misses: int,
) -> dict[str, Any]:
    ttfts = [float(row["ttft_ms"]) for row in decisions]
    queues = [float(row["queue_ms"]) for row in decisions]
    bytes_factors = [float(row["bytes_factor"]) for row in decisions]
    qualities = [float(row["quality_retention"]) for row in decisions]
    precision_counts = Counter(str(row["precision"]) for row in decisions)
    first_arrival_ms = float(trace[0]["arrival_s"]) * 1000.0
    last_arrival_ms = float(trace[-1]["arrival_s"]) * 1000.0
    duration_ms = max(last_arrival_ms - first_arrival_ms, 1.0)
    total = len(decisions)
    return {
        "policy": policy_name,
        "requests": total,
        "mean_ttft_ms": mean(ttfts),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "mean_queue_ms": mean(queues),
        "p95_queue_ms": percentile(queues, 95),
        "slo_ttft_attainment": (
            sum(1 for row in decisions if row["slo_hit"]) / total
        ),
        "cache_hit_rate": hits / total,
        "cache_miss_rate": misses / total,
        "mean_bytes_factor": mean(bytes_factors),
        "mean_quality_retention": mean(qualities),
        "precision_counts": dict(precision_counts),
        "edge_worker_utilization": total_service_ms / (duration_ms * edge_workers),
        "sample_decisions": decisions[:200],
    }


def simulate_cloud_policy(
    trace: list[dict[str, Any]],
    policy_name: str,
    precision: str,
    quality: dict[str, dict[str, Any]],
    base_ttft_ms: float,
    ttft_slo_ms: float,
    privacy_exposure: float,
) -> dict[str, Any]:
    q = quality[precision]
    decisions = [
        {
            "request_id": int(req["request_id"]),
            "arrival_ms": float(req["arrival_s"]) * 1000.0,
            "adapter_id": int(req["adapter_id"]),
            "cache_hit": True,
            "precision": precision,
            "bytes_factor": 0.0,
            "quality_retention": q["quality_retention"],
            "load_ms": 0.0,
            "queue_ms": 0.0,
            "remote_tpot_ms": 0.0,
            "ttft_ms": base_ttft_ms,
            "total_ms": base_ttft_ms,
            "slo_hit": base_ttft_ms <= ttft_slo_ms,
        }
        for req in trace
    ]
    summary = summarize_decisions(
        policy_name=policy_name,
        decisions=decisions,
        trace=trace,
        total_service_ms=0.0,
        edge_workers=1,
        hits=len(trace),
        misses=0,
    )
    summary["privacy_exposure"] = privacy_exposure
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output", required=True)
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--adapters", type=int, default=1000)
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--arrival-rate", type=float, default=8.0)
    parser.add_argument("--adapter-mb", type=int, default=512)
    parser.add_argument("--cache-slots", type=int, default=128)
    parser.add_argument("--base-ttft-ms", type=float, default=25.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=120.0)
    parser.add_argument("--edge-workers", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=float, default=4.0)
    parser.add_argument("--load-blocks-worker", action="store_true")
    parser.add_argument("--remote-layers", type=int, default=28)
    parser.add_argument("--block-size", type=int, default=28)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    repo = Path(args.repo)
    trace = generate_trace(args)
    quality = quality_table(repo)
    cold_ms = cold_load_ms(repo, args.adapter_mb)
    int8_remote = remote_tpot_ms(repo, "int8", args.remote_layers, args.block_size)

    rows = [
        simulate_cloud_policy(
            trace, "no_lora", "none", quality, args.base_ttft_ms,
            args.ttft_slo_ms, privacy_exposure=0.0),
        simulate_cloud_policy(
            trace, "all_cloud_full_lora", "fp16", quality, args.base_ttft_ms,
            args.ttft_slo_ms, privacy_exposure=1.0),
    ]

    edge_policies = [
        ("edge_no_cache_int8_batch1", "no_cache", "int8", False, 1.0),
        ("edge_hot_prefetch_int8_batch4", "static_hot_prefetch", "int8", False,
         args.effective_batch_size),
        ("edge_hot_prefetch_int4_batch4", "static_hot_prefetch", "int4", False,
         args.effective_batch_size),
        ("edge_hot_prefetch_balanced_batch4", "static_hot_prefetch",
         "sensitivity_balanced", False, args.effective_batch_size),
        ("ours_dynamic_slo_quality", "static_hot_prefetch", None, True,
         args.effective_batch_size),
    ]
    for name, cache_policy, precision, dynamic, effective_batch in edge_policies:
        scoped = argparse.Namespace(**vars(args))
        scoped.effective_batch_size = effective_batch
        rows.append(simulate_edge_policy(
            trace=trace,
            args=scoped,
            policy_name=name,
            cache_policy=cache_policy,
            fixed_precision=precision,
            dynamic=dynamic,
            quality=quality,
            int8_remote_tpot_ms=int8_remote,
            cold_ms=cold_ms,
        ))
        rows[-1]["privacy_exposure"] = 0.0

    result = {
        "benchmark": "trace_level_unified_scheduler_sim",
        "scenario": {
            "requests": args.requests,
            "adapters": args.adapters,
            "zipf_alpha": args.zipf_alpha,
            "arrival_rate": args.arrival_rate,
            "adapter_mb": args.adapter_mb,
            "cache_slots": args.cache_slots,
            "base_ttft_ms": args.base_ttft_ms,
            "ttft_slo_ms": args.ttft_slo_ms,
            "edge_workers": args.edge_workers,
            "effective_batch_size": args.effective_batch_size,
            "load_blocks_worker": args.load_blocks_worker,
            "int8_remote_tpot_ms": int8_remote,
            "cold_load_ms": cold_ms,
        },
        "quality_source": (
            "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json"
        ),
        "rows": rows,
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": args.output,
        "policies": [row["policy"] for row in rows],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
