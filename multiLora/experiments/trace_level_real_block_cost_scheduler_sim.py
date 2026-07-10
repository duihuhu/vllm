#!/usr/bin/env python3
"""Trace scheduler using real adapter module-shape block cost projections."""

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


def load_quality(repo: Path) -> dict[str, float]:
    data = load_json(repo / "quality_expansion_qwen2p5_3b_gsm8k_summary_20260628.json")
    rows = {str(row["policy"]): row["summary"] for row in data["results"]}
    fp16 = float(rows["fp16"]["target_hit_rate"])
    return {
        "none": float(rows["none"]["target_hit_rate"]) / fp16,
        "full_fp16": 1.0,
        "full_int8": float(rows["int8"]["target_hit_rate"]) / fp16,
        "full_int4": float(rows["int4"]["target_hit_rate"]) / fp16,
        "balanced": float(rows["sensitivity_balanced"]["target_hit_rate"]) / fp16,
        "strict": float(rows["sensitivity_strict"]["target_hit_rate"]) / fp16,
        "aggressive": float(rows["sensitivity_aggressive"]["target_hit_rate"]) / fp16,
    }


def hot_adapters(adapters: int, slots: int) -> set[int]:
    return set(range(min(adapters, slots)))


def cache_lookup(
    adapter_id: int,
    lru: OrderedDict[int, None],
    hot_set: set[int],
    cache_slots: int,
) -> bool:
    return adapter_id in hot_set or adapter_id in lru


def update_cache(
    adapter_id: int,
    lru: OrderedDict[int, None],
    hot_set: set[int],
    cache_slots: int,
) -> None:
    if adapter_id in hot_set:
        return
    cold_capacity = max(0, cache_slots - len(hot_set))
    if cold_capacity <= 0:
        return
    lru[adapter_id] = None
    lru.move_to_end(adapter_id)
    while len(lru) > cold_capacity:
        lru.popitem(last=False)


def projection_index(block_cost: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (str(row["dtype"]), int(row["block_layers"])): row
        for row in block_cost["block_projection"]
    }


def cost_from_projection(
    projection: dict[tuple[str, int], dict[str, Any]],
    dtype: str,
    block_layers: int,
    active_layers: int,
    total_layers: int,
) -> dict[str, float]:
    row = projection[(dtype, block_layers)]
    layer_fraction = active_layers / total_layers
    return {
        "remote_tpot_ms": float(row["projected_token_remote_ms"]) * layer_fraction,
        "service_ms": float(row["projected_token_compute_ms"]) * layer_fraction,
        "wire_bytes": float(row["projected_token_wire_bytes"]) * layer_fraction,
        "block_layers": float(block_layers),
        "active_layers": float(active_layers),
    }


def build_policy_costs(
    block_cost: dict[str, Any],
    quality: dict[str, float],
) -> dict[str, dict[str, float | str]]:
    total_layers = int(block_cost["assumptions"]["layers"])
    projection = projection_index(block_cost)
    costs: dict[str, dict[str, float | str]] = {}

    def add(name: str, dtype: str, block_layers: int, active_layers: int,
            quality_key: str) -> None:
        cost = cost_from_projection(
            projection, dtype, block_layers, active_layers, total_layers)
        costs[name] = {
            **cost,
            "dtype": dtype,
            "quality_retention": quality[quality_key],
        }

    add("full_int8_b36", "int8", 36, total_layers, "full_int8")
    add("full_int4_b36", "int4", 36, total_layers, "full_int4")
    add("balanced_b12", "int8", 12, 8, "balanced")
    add("balanced_b18", "int8", 18, 8, "balanced")
    add("partial_int8_k8_b12", "int8", 12, 8, "full_int8")
    add("partial_int4_k8_b12", "int4", 12, 8, "full_int4")
    add("partial_int8_k16_b18", "int8", 18, 16, "full_int8")
    add("partial_int4_k16_b18", "int4", 18, 16, "full_int4")
    return costs


def summarize(
    policy: str,
    decisions: list[dict[str, Any]],
    trace: list[dict[str, Any]],
    total_service_ms: float,
    edge_workers: int,
    hits: int,
    misses: int,
) -> dict[str, Any]:
    ttfts = [float(row["ttft_ms"]) for row in decisions]
    queues = [float(row["queue_ms"]) for row in decisions]
    qualities = [float(row["quality_retention"]) for row in decisions]
    bytes_values = [float(row["wire_bytes"]) for row in decisions]
    first_arrival_ms = float(trace[0]["arrival_s"]) * 1000.0
    last_arrival_ms = float(trace[-1]["arrival_s"]) * 1000.0
    duration_ms = max(last_arrival_ms - first_arrival_ms, 1.0)
    return {
        "policy": policy,
        "requests": len(decisions),
        "mean_ttft_ms": mean(ttfts),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "mean_queue_ms": mean(queues),
        "p95_queue_ms": percentile(queues, 95),
        "slo_ttft_attainment": (
            sum(1 for row in decisions if row["slo_hit"]) / len(decisions)
        ),
        "cache_hit_rate": hits / len(decisions),
        "cache_miss_rate": misses / len(decisions),
        "mean_wire_bytes": mean(bytes_values),
        "mean_quality_retention": mean(qualities),
        "decision_counts": dict(Counter(str(row["decision"]) for row in decisions)),
        "dtype_counts": dict(Counter(str(row["dtype"]) for row in decisions)),
        "edge_worker_utilization": total_service_ms / (duration_ms * edge_workers),
        "sample_decisions": decisions[:200],
    }


def simulate_cloud(
    trace: list[dict[str, Any]],
    policy: str,
    quality_retention: float,
    base_ttft_ms: float,
    ttft_slo_ms: float,
    privacy_exposure: float,
) -> dict[str, Any]:
    decisions = []
    for req in trace:
        decisions.append({
            "request_id": int(req["request_id"]),
            "arrival_ms": float(req["arrival_s"]) * 1000.0,
            "adapter_id": int(req["adapter_id"]),
            "cache_hit": True,
            "decision": policy,
            "dtype": "cloud",
            "wire_bytes": 0.0,
            "quality_retention": quality_retention,
            "load_ms": 0.0,
            "queue_ms": 0.0,
            "remote_tpot_ms": 0.0,
            "service_ms": 0.0,
            "ttft_ms": base_ttft_ms,
            "slo_hit": base_ttft_ms <= ttft_slo_ms,
        })
    row = summarize(policy, decisions, trace, 0.0, 1, len(trace), 0)
    row["privacy_exposure"] = privacy_exposure
    return row


def simulate_edge(
    *,
    trace: list[dict[str, Any]],
    args: argparse.Namespace,
    policy: str,
    candidate_names: list[str],
    dynamic: bool,
    costs: dict[str, dict[str, float | str]],
    cold_ms: float,
) -> dict[str, Any]:
    lru: OrderedDict[int, None] = OrderedDict()
    hot_set = hot_adapters(args.adapters, args.cache_slots)
    worker_heap = [0.0 for _ in range(args.edge_workers)]
    decisions = []
    hits = 0
    misses = 0
    total_service_ms = 0.0

    for req in trace:
        arrival_ms = float(req["arrival_s"]) * 1000.0
        adapter_id = int(req["adapter_id"])
        hit = cache_lookup(adapter_id, lru, hot_set, args.cache_slots)
        load_ms = 0.0 if hit else cold_ms
        if hit:
            hits += 1
        else:
            misses += 1
        worker_ready_ms = heapq.heappop(worker_heap)
        queue_ms = max(0.0, worker_ready_ms - arrival_ms)

        def predicted(name: str) -> float:
            return (
                args.base_ttft_ms + load_ms + queue_ms
                + float(costs[name]["remote_tpot_ms"])
            )

        if dynamic:
            feasible = [
                name for name in candidate_names
                if predicted(name) <= args.ttft_slo_ms
            ]
            if feasible:
                decision = max(
                    feasible,
                    key=lambda name: (
                        float(costs[name]["quality_retention"]),
                        -float(costs[name]["remote_tpot_ms"]),
                    ),
                )
            else:
                decision = min(
                    candidate_names,
                    key=lambda name: (
                        predicted(name),
                        -float(costs[name]["quality_retention"]),
                    ),
                )
        else:
            decision = candidate_names[0]

        cost = costs[decision]
        remote_tpot = float(cost["remote_tpot_ms"])
        service_ms = (
            float(cost["service_ms"]) if args.service_model == "compute"
            else remote_tpot
        ) / args.effective_batch_size
        if args.load_blocks_worker and not hit:
            service_ms += load_ms
        heapq.heappush(worker_heap, arrival_ms + queue_ms + service_ms)
        total_service_ms += service_ms
        update_cache(adapter_id, lru, hot_set, args.cache_slots)

        ttft_ms = args.base_ttft_ms + load_ms + queue_ms + remote_tpot
        decisions.append({
            "request_id": int(req["request_id"]),
            "arrival_ms": arrival_ms,
            "adapter_id": adapter_id,
            "cache_hit": hit,
            "decision": decision,
            "dtype": str(cost["dtype"]),
            "wire_bytes": float(cost["wire_bytes"]),
            "quality_retention": float(cost["quality_retention"]),
            "load_ms": load_ms,
            "queue_ms": queue_ms,
            "remote_tpot_ms": remote_tpot,
            "service_ms": service_ms,
            "ttft_ms": ttft_ms,
            "slo_hit": ttft_ms <= args.ttft_slo_ms,
            "block_layers": float(cost["block_layers"]),
            "active_layers": float(cost["active_layers"]),
        })
    row = summarize(policy, decisions, trace, total_service_ms,
                    args.edge_workers, hits, misses)
    row["privacy_exposure"] = 0.0
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--block-cost", required=True)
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
    parser.add_argument("--effective-batch-size", type=float, default=8.0)
    parser.add_argument("--service-model", default="remote_tpot",
                        choices=["remote_tpot", "compute"])
    parser.add_argument("--load-blocks-worker", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    repo = Path(args.repo)
    trace = generate_trace(args)
    quality = load_quality(repo)
    block_cost = load_json(Path(args.block_cost))
    costs = build_policy_costs(block_cost, quality)
    cold_ms = cold_load_ms(repo, args.adapter_mb)

    rows = [
        simulate_cloud(trace, "no_lora", quality["none"], args.base_ttft_ms,
                       args.ttft_slo_ms, privacy_exposure=0.0),
        simulate_cloud(trace, "all_cloud_full_lora", quality["full_fp16"],
                       args.base_ttft_ms, args.ttft_slo_ms,
                       privacy_exposure=1.0),
        simulate_edge(
            trace=trace,
            args=args,
            policy="realblock_full_int8_b36",
            candidate_names=["full_int8_b36"],
            dynamic=False,
            costs=costs,
            cold_ms=cold_ms,
        ),
        simulate_edge(
            trace=trace,
            args=args,
            policy="realblock_full_int4_b36",
            candidate_names=["full_int4_b36"],
            dynamic=False,
            costs=costs,
            cold_ms=cold_ms,
        ),
        simulate_edge(
            trace=trace,
            args=args,
            policy="realblock_partial_int8_k8_b12",
            candidate_names=["partial_int8_k8_b12"],
            dynamic=False,
            costs=costs,
            cold_ms=cold_ms,
        ),
        simulate_edge(
            trace=trace,
            args=args,
            policy="realblock_balanced_b12",
            candidate_names=["balanced_b12"],
            dynamic=False,
            costs=costs,
            cold_ms=cold_ms,
        ),
        simulate_edge(
            trace=trace,
            args=args,
            policy="realblock_dynamic_slo_quality",
            candidate_names=[
                "balanced_b12",
                "partial_int8_k16_b18",
                "partial_int8_k8_b12",
                "partial_int4_k8_b12",
            ],
            dynamic=True,
            costs=costs,
            cold_ms=cold_ms,
        ),
    ]

    result = {
        "benchmark": "trace_level_real_block_cost_scheduler_sim",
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
            "service_model": args.service_model,
            "load_blocks_worker": args.load_blocks_worker,
            "cold_load_ms": cold_ms,
            "cost_source": args.block_cost,
            "quality_source": "quality_expansion_qwen2p5_3b_gsm8k_summary_20260628.json",
        },
        "policy_costs": costs,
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
