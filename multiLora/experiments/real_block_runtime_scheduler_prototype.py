#!/usr/bin/env python3
"""Minimal runtime-style scheduler prototype using real block cost data."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass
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
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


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


def generate_requests(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    sample_adapter = zipf_sampler(args.adapters, args.zipf_alpha, rng)
    now = 0.0
    requests = []
    for request_id in range(args.requests):
        now += rng.expovariate(args.arrival_rate)
        requests.append({
            "request_id": request_id,
            "arrival_ms": now * 1000.0,
            "adapter_id": sample_adapter(),
        })
    return requests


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
    }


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
        "remote_ms": float(row["projected_token_remote_ms"]) * layer_fraction,
        "compute_ms": float(row["projected_token_compute_ms"]) * layer_fraction,
        "wire_bytes": float(row["projected_token_wire_bytes"]) * layer_fraction,
        "block_layers": float(block_layers),
        "active_layers": float(active_layers),
    }


def build_candidates(block_cost: dict[str, Any],
                     quality: dict[str, float]) -> dict[str, dict[str, Any]]:
    total_layers = int(block_cost["assumptions"]["layers"])
    projection = projection_index(block_cost)
    candidates: dict[str, dict[str, Any]] = {}

    def add(name: str, dtype: str, block_layers: int, active_layers: int,
            quality_key: str, placement: str) -> None:
        cost = cost_from_projection(
            projection, dtype, block_layers, active_layers, total_layers)
        candidates[name] = {
            **cost,
            "name": name,
            "dtype": dtype,
            "quality_retention": quality[quality_key],
            "placement": placement,
        }

    add("full_int8_b36", "int8", 36, total_layers, "full_int8", "full")
    add("full_int4_b36", "int4", 36, total_layers, "full_int4", "full")
    add("balanced_k8_b12", "int8", 12, 8, "balanced", "quality_balanced_k8")
    add("partial_int8_k8_b12", "int8", 12, 8, "full_int8", "partial_k8")
    add("partial_int4_k8_b12", "int4", 12, 8, "full_int4", "partial_k8")
    add("partial_int8_k16_b18", "int8", 18, 16, "full_int8", "partial_k16")
    add("partial_int4_k16_b18", "int4", 18, 16, "full_int4", "partial_k16")
    return candidates


@dataclass
class RuntimeConfig:
    base_ttft_ms: float
    ttft_slo_ms: float
    cache_slots: int
    edge_workers: int
    effective_batch_size: float
    cold_load_ms: float
    load_blocks_worker: bool
    service_model: str
    adapters: int


class RuntimeScheduler:
    def __init__(self, config: RuntimeConfig,
                 candidates: dict[str, dict[str, Any]]) -> None:
        self.config = config
        self.candidates = candidates
        self.hot_set = set(range(min(config.adapters, config.cache_slots)))
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.worker_heap = [0.0 for _ in range(config.edge_workers)]

    def cache_hit(self, adapter_id: int) -> bool:
        return adapter_id in self.hot_set or adapter_id in self.lru

    def update_cache(self, adapter_id: int) -> None:
        if adapter_id in self.hot_set:
            return
        cold_capacity = max(0, self.config.cache_slots - len(self.hot_set))
        if cold_capacity <= 0:
            return
        self.lru[adapter_id] = None
        self.lru.move_to_end(adapter_id)
        while len(self.lru) > cold_capacity:
            self.lru.popitem(last=False)

    def choose(self, load_ms: float, queue_ms: float) -> dict[str, Any]:
        names = [
            "balanced_k8_b12",
            "partial_int8_k16_b18",
            "partial_int8_k8_b12",
            "partial_int4_k8_b12",
        ]

        def predicted(name: str) -> float:
            return (
                self.config.base_ttft_ms
                + load_ms
                + queue_ms
                + float(self.candidates[name]["remote_ms"])
            )

        feasible = [name for name in names if predicted(name) <= self.config.ttft_slo_ms]
        if feasible:
            name = max(
                feasible,
                key=lambda item: (
                    float(self.candidates[item]["quality_retention"]),
                    -float(self.candidates[item]["remote_ms"]),
                ),
            )
        else:
            name = min(
                names,
                key=lambda item: (
                    predicted(item),
                    -float(self.candidates[item]["quality_retention"]),
                ),
            )
        return self.candidates[name]

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        arrival_ms = float(request["arrival_ms"])
        adapter_id = int(request["adapter_id"])
        hit = self.cache_hit(adapter_id)
        load_ms = 0.0 if hit else self.config.cold_load_ms
        worker_ready_ms = heapq.heappop(self.worker_heap)
        queue_ms = max(0.0, worker_ready_ms - arrival_ms)
        decision = self.choose(load_ms, queue_ms)
        remote_ms = float(decision["remote_ms"])
        service_ms = (
            float(decision["compute_ms"])
            if self.config.service_model == "compute"
            else remote_ms
        ) / self.config.effective_batch_size
        if self.config.load_blocks_worker and not hit:
            service_ms += load_ms
        heapq.heappush(self.worker_heap, arrival_ms + queue_ms + service_ms)
        self.update_cache(adapter_id)
        ttft_ms = self.config.base_ttft_ms + load_ms + queue_ms + remote_ms
        return {
            "request_id": int(request["request_id"]),
            "arrival_ms": arrival_ms,
            "adapter_id": adapter_id,
            "cache_hit": hit,
            "load_ms": load_ms,
            "queue_ms": queue_ms,
            "chosen_policy": str(decision["name"]),
            "chosen_precision": str(decision["dtype"]),
            "chosen_placement": str(decision["placement"]),
            "active_layers": float(decision["active_layers"]),
            "block_layers": float(decision["block_layers"]),
            "remote_ms": remote_ms,
            "compute_ms": float(decision["compute_ms"]),
            "wire_bytes": float(decision["wire_bytes"]),
            "quality_retention": float(decision["quality_retention"]),
            "service_ms": service_ms,
            "ttft_ms": ttft_ms,
            "slo_hit": ttft_ms <= self.config.ttft_slo_ms,
        }


def summarize(rows: list[dict[str, Any]], config: RuntimeConfig) -> dict[str, Any]:
    ttfts = [float(row["ttft_ms"]) for row in rows]
    queues = [float(row["queue_ms"]) for row in rows]
    qualities = [float(row["quality_retention"]) for row in rows]
    bytes_values = [float(row["wire_bytes"]) for row in rows]
    first_arrival = float(rows[0]["arrival_ms"])
    last_arrival = float(rows[-1]["arrival_ms"])
    duration_ms = max(last_arrival - first_arrival, 1.0)
    total_service = sum(float(row["service_ms"]) for row in rows)
    return {
        "requests": len(rows),
        "mean_ttft_ms": mean(ttfts),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p99_ttft_ms": percentile(ttfts, 99),
        "slo_ttft_attainment": sum(1 for row in rows if row["slo_hit"]) / len(rows),
        "mean_queue_ms": mean(queues),
        "p95_queue_ms": percentile(queues, 95),
        "cache_hit_rate": sum(1 for row in rows if row["cache_hit"]) / len(rows),
        "mean_quality_retention": mean(qualities),
        "mean_wire_bytes": mean(bytes_values),
        "policy_counts": dict(Counter(str(row["chosen_policy"]) for row in rows)),
        "precision_counts": dict(Counter(str(row["chosen_precision"]) for row in rows)),
        "placement_counts": dict(Counter(str(row["chosen_placement"]) for row in rows)),
        "edge_worker_utilization": total_service / (duration_ms * config.edge_workers),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--block-cost", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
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
    quality = load_quality(repo)
    block_cost = load_json(Path(args.block_cost))
    candidates = build_candidates(block_cost, quality)
    config = RuntimeConfig(
        base_ttft_ms=args.base_ttft_ms,
        ttft_slo_ms=args.ttft_slo_ms,
        cache_slots=args.cache_slots,
        edge_workers=args.edge_workers,
        effective_batch_size=args.effective_batch_size,
        cold_load_ms=cold_load_ms(repo, args.adapter_mb),
        load_blocks_worker=args.load_blocks_worker,
        service_model=args.service_model,
        adapters=args.adapters,
    )
    scheduler = RuntimeScheduler(config, candidates)
    requests = generate_requests(args)
    decisions = [scheduler.handle_request(request) for request in requests]
    summary = summarize(decisions, config)
    result = {
        "benchmark": "real_block_runtime_scheduler_prototype",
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
            "block_cost": args.block_cost,
        },
        "candidate_policies": candidates,
        "summary": summary,
        "decisions": decisions,
    }
    summary_result = {
        "benchmark": "real_block_runtime_scheduler_prototype_summary",
        "date": "2026-06-28",
        "source": args.output,
        "scenario": result["scenario"],
        "summary": summary,
        "candidate_policies": candidates,
        "interpretation": [
            "This is a runtime-style request loop: cache state, worker queue, and decisions evolve request by request.",
            "It is still outside vLLM; the output schema is intended to become the scheduler/decode-loop boundary.",
        ],
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    Path(args.summary_output).write_text(
        json.dumps(summary_result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
