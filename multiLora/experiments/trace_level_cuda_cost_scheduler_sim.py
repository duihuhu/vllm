#!/usr/bin/env python3
"""Trace-level scheduler proxy anchored by persistent CUDA worker measurements."""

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


def measured_costs(repo: Path) -> dict[str, dict[int, dict[str, float]]]:
    sweep = load_json(
        repo / "remote_lora_trace_replay_cuda_mixed_wire_batch_sweep_20260626.json"
    )
    by_variant: dict[str, dict[int, dict[str, float]]] = {
        "int8_wire": {},
        "mixed_wire": {},
    }
    for row in sweep["rows"]:
        batch = int(row["batch"])
        variant = str(row["variant"])
        by_variant[variant][batch] = {
            "remote_tpot_ms": float(row["mean_roundtrip_ms"]),
            "service_ms": float(row["mean_compute_ms"]),
            "bytes": float(row["mean_activation_bytes"]),
        }

    backend = load_json(repo / "remote_lora_trace_replay_cuda_backend_summary_20260626.json")
    for row in backend["rows"]:
        name = str(row["name"])
        if name == "cuda_fixed_int4_b8":
            by_variant.setdefault("int4_wire", {})[8] = {
                "remote_tpot_ms": float(row["mean_roundtrip_ms"]),
                "service_ms": float(row["mean_compute_ms"]),
                "bytes": float(row["mean_activation_bytes"]),
            }
        elif name == "cuda_fixed_int8_b8":
            by_variant.setdefault("fixed_int8_wire", {})[8] = {
                "remote_tpot_ms": float(row["mean_roundtrip_ms"]),
                "service_ms": float(row["mean_compute_ms"]),
                "bytes": float(row["mean_activation_bytes"]),
            }
    return by_variant


def choose_batch_cost(
    costs: dict[str, dict[int, dict[str, float]]],
    variant: str,
    effective_batch_size: float,
) -> dict[str, float]:
    batch = int(effective_batch_size)
    if batch not in costs[variant]:
        raise ValueError(f"missing measured cost for {variant} batch={batch}")
    return costs[variant][batch]


def precision_cost_variant(precision: str, balanced_wire: str) -> str:
    if precision == "int4":
        # We only measured fixed INT4 for batch=8. For other batches, the dynamic
        # replay's INT4 requests are included inside int8/mixed variants. Use the
        # mixed/int8 policy costs for scheduler-level comparison outside batch=8.
        return "int4_wire"
    if precision == "int8":
        return "fixed_int8_wire"
    if precision == "sensitivity_balanced":
        return "mixed_wire" if balanced_wire == "mixed" else "int8_wire"
    raise ValueError(f"unsupported precision: {precision}")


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
    bytes_values = [float(row["activation_bytes"]) for row in decisions]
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
        "mean_activation_bytes": mean(bytes_values),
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
            "activation_bytes": 0.0,
            "quality_retention": q["quality_retention"],
            "load_ms": 0.0,
            "queue_ms": 0.0,
            "remote_tpot_ms": 0.0,
            "service_ms": 0.0,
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


def simulate_edge_policy(
    *,
    trace: list[dict[str, Any]],
    args: argparse.Namespace,
    policy_name: str,
    cache_policy: str,
    fixed_precision: str | None,
    dynamic: bool,
    balanced_wire: str,
    quality: dict[str, dict[str, Any]],
    costs: dict[str, dict[int, dict[str, float]]],
    cold_ms: float,
) -> dict[str, Any]:
    lru: OrderedDict[int, None] = OrderedDict()
    hot_set = hot_adapters(args.adapters, args.cache_slots)
    worker_heap = [0.0 for _ in range(args.edge_workers)]
    decisions = []
    total_service_ms = 0.0
    hits = 0
    misses = 0

    balanced_cost = choose_batch_cost(costs, "mixed_wire" if balanced_wire == "mixed" else "int8_wire", args.effective_batch_size)
    int4_cost = choose_batch_cost(costs, "int4_wire", 8.0)
    int8_cost = choose_batch_cost(costs, "fixed_int8_wire", 8.0)

    def cost_for_precision(precision: str) -> dict[str, float]:
        if precision == "sensitivity_balanced":
            return balanced_cost
        if precision == "int4":
            return int4_cost
        if precision == "int8":
            return int8_cost
        raise ValueError(f"unsupported precision: {precision}")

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
            remote = cost_for_precision(precision)["remote_tpot_ms"]
            return args.base_ttft_ms + load_ms + remote + queue_ms

        if dynamic:
            precision = "sensitivity_balanced"
            if predicted_ttft(precision) > args.ttft_slo_ms:
                precision = "int4"
        else:
            if fixed_precision is None:
                raise ValueError("fixed_precision is required unless dynamic")
            precision = fixed_precision

        q = quality[precision]
        cost = cost_for_precision(precision)
        if args.service_model == "compute":
            service_ms = cost["service_ms"] / args.effective_batch_size
        elif args.service_model == "remote_tpot":
            service_ms = cost["remote_tpot_ms"] / args.effective_batch_size
        else:
            raise ValueError(f"unknown service model: {args.service_model}")
        if args.load_blocks_worker and not hit:
            service_ms += load_ms
        heapq.heappush(worker_heap, arrival_ms + queue_ms + service_ms)
        total_service_ms += service_ms
        update_cache(adapter_id, cache_policy, lru, hot_set, args.cache_slots)

        remote_tpot = cost["remote_tpot_ms"]
        ttft_ms = args.base_ttft_ms + load_ms + remote_tpot + queue_ms
        total_ms = ttft_ms + max(0, output_tokens - 1) * remote_tpot
        decisions.append({
            "request_id": int(req["request_id"]),
            "arrival_ms": arrival_ms,
            "adapter_id": adapter_id,
            "cache_hit": hit,
            "precision": precision,
            "activation_bytes": cost["bytes"],
            "quality_retention": q["quality_retention"],
            "load_ms": load_ms,
            "queue_ms": queue_ms,
            "remote_tpot_ms": remote_tpot,
            "service_ms": service_ms,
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
    parser.add_argument("--effective-batch-size", type=float, default=8.0)
    parser.add_argument("--service-model", default="remote_tpot",
                        choices=["remote_tpot", "compute"])
    parser.add_argument("--load-blocks-worker", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    repo = Path(args.repo)
    trace = generate_trace(args)
    quality = quality_table(repo)
    costs = measured_costs(repo)
    cold_ms = cold_load_ms(repo, args.adapter_mb)

    rows = [
        simulate_cloud_policy(
            trace, "no_lora", "none", quality, args.base_ttft_ms,
            args.ttft_slo_ms, privacy_exposure=0.0),
        simulate_cloud_policy(
            trace, "all_cloud_full_lora", "fp16", quality, args.base_ttft_ms,
            args.ttft_slo_ms, privacy_exposure=1.0),
    ]

    policies = [
        ("edge_hot_prefetch_int8_cuda", "static_hot_prefetch", "int8", False, "int8"),
        ("edge_hot_prefetch_int4_cuda", "static_hot_prefetch", "int4", False, "int8"),
        ("edge_hot_prefetch_balanced_int8wire_cuda", "static_hot_prefetch", "sensitivity_balanced", False, "int8"),
        ("edge_hot_prefetch_balanced_mixedwire_cuda", "static_hot_prefetch", "sensitivity_balanced", False, "mixed"),
        ("ours_dynamic_int8wire_cuda", "static_hot_prefetch", None, True, "int8"),
        ("ours_dynamic_mixedwire_cuda", "static_hot_prefetch", None, True, "mixed"),
    ]
    for name, cache_policy, precision, dynamic, balanced_wire in policies:
        row = simulate_edge_policy(
            trace=trace,
            args=args,
            policy_name=name,
            cache_policy=cache_policy,
            fixed_precision=precision,
            dynamic=dynamic,
            balanced_wire=balanced_wire,
            quality=quality,
            costs=costs,
            cold_ms=cold_ms,
        )
        row["privacy_exposure"] = 0.0
        row["balanced_wire"] = balanced_wire
        rows.append(row)

    result = {
        "benchmark": "trace_level_cuda_cost_scheduler_sim",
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
            "cost_sources": [
                "remote_lora_trace_replay_cuda_backend_summary_20260626.json",
                "remote_lora_trace_replay_cuda_mixed_wire_batch_sweep_20260626.json",
            ],
        },
        "quality_source": "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json",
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
