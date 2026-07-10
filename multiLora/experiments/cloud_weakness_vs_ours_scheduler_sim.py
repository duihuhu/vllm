#!/usr/bin/env python3
"""Compare cache-limited all-cloud LoRA serving with edge-owned scheduling.

This is a trace-level proxy for the workload where all-cloud is weakest:
many private adapters, Zipf hot/cold switching, request-rate pressure, and
limited cloud LoRA residency. It reuses measured TTFT/TPOT/load/cost numbers
from the local experiment artifacts and keeps the caveat explicit: this is not
yet a production vLLM serving benchmark.
"""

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
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize_provider_trace(path: Path) -> dict[str, float]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty provider trace: {path}")
    roundtrip_ms = [float(row["provider_roundtrip_ms"]) for row in rows]
    compute_ms = [float(row.get("compute_ms", 0.0)) for row in rows]
    request_bytes = [float(row.get("request_payload_bytes", 0.0)) for row in rows]
    response_bytes = [float(row.get("response_payload_bytes", 0.0)) for row in rows]
    return {
        "calls": float(len(rows)),
        "mean_roundtrip_ms": mean(roundtrip_ms),
        "p95_roundtrip_ms": percentile(roundtrip_ms, 95),
        "p99_roundtrip_ms": percentile(roundtrip_ms, 99),
        "mean_compute_ms": mean(compute_ms),
        "mean_wire_bytes": mean(
            [req + resp for req, resp in zip(request_bytes, response_bytes)]
        ),
    }


def zipf_sampler(adapters: int, alpha: float, rng: random.Random):
    weights = [1.0 / ((idx + 1) ** alpha) for idx in range(adapters)]
    total = sum(weights)
    cdf: list[float] = []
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


def generate_trace(
    *,
    adapters: int,
    requests: int,
    arrival_rate: float,
    zipf_alpha: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sample_adapter = zipf_sampler(adapters, zipf_alpha, rng)
    now = 0.0
    trace: list[dict[str, Any]] = []
    for request_id in range(requests):
        now += rng.expovariate(arrival_rate)
        trace.append({
            "request_id": request_id,
            "arrival_s": now,
            "adapter_id": sample_adapter(),
            "output_tokens": sample_output_tokens(rng),
        })
    return trace


def cache_hit(
    adapter_id: int,
    *,
    policy: str,
    lru: OrderedDict[int, None],
    hot_set: set[int],
) -> bool:
    if policy == "all_hot":
        return True
    if policy == "lru":
        return adapter_id in lru
    if policy == "hot_prefetch":
        return adapter_id in hot_set or adapter_id in lru
    raise ValueError(f"unknown cache policy {policy}")


def update_cache(
    adapter_id: int,
    *,
    policy: str,
    lru: OrderedDict[int, None],
    hot_set: set[int],
    slots: int,
) -> None:
    if policy == "all_hot":
        return
    if policy == "lru":
        lru[adapter_id] = None
        lru.move_to_end(adapter_id)
        while len(lru) > slots:
            lru.popitem(last=False)
        return
    if policy == "hot_prefetch":
        if adapter_id in hot_set:
            return
        cold_capacity = max(0, slots - len(hot_set))
        if cold_capacity > 0:
            lru[adapter_id] = None
            lru.move_to_end(adapter_id)
            while len(lru) > cold_capacity:
                lru.popitem(last=False)
        return
    raise ValueError(f"unknown cache policy {policy}")


def hot_set(adapters: int, slots: int) -> set[int]:
    return set(range(min(adapters, slots)))


@dataclass(frozen=True)
class ServingPolicy:
    name: str
    placement: str
    cache_policy: str
    cache_slots: int
    workers: int
    base_ttft_ms: float
    hot_tpot_ms: float
    service_ms: float
    adapter_load_ms: float
    load_blocks_worker: bool
    quality_retention: float
    privacy_exposure: float
    cloud_adapter_memory_gib: float
    edge_adapter_memory_gib: float
    wire_bytes: float
    notes: str


def simulate_policy(
    trace: list[dict[str, Any]],
    policy: ServingPolicy,
    *,
    adapters: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> dict[str, Any]:
    lru: OrderedDict[int, None] = OrderedDict()
    prefetched = hot_set(adapters, policy.cache_slots)
    worker_heap = [0.0 for _ in range(max(policy.workers, 1))]
    decisions: list[dict[str, Any]] = []
    total_service_ms = 0.0
    hits = 0
    misses = 0
    for req in trace:
        arrival_ms = float(req["arrival_s"]) * 1000.0
        adapter_id = int(req["adapter_id"])
        output_tokens = int(req["output_tokens"])
        hit = cache_hit(
            adapter_id,
            policy=policy.cache_policy,
            lru=lru,
            hot_set=prefetched,
        )
        load_ms = 0.0 if hit else policy.adapter_load_ms
        if hit:
            hits += 1
        else:
            misses += 1
        update_cache(
            adapter_id,
            policy=policy.cache_policy,
            lru=lru,
            hot_set=prefetched,
            slots=policy.cache_slots,
        )
        worker_ready_ms = heapq.heappop(worker_heap)
        queue_ms = max(0.0, worker_ready_ms - arrival_ms)
        service_ms = policy.service_ms
        if policy.load_blocks_worker:
            service_ms += load_ms
        total_service_ms += service_ms
        heapq.heappush(worker_heap, arrival_ms + queue_ms + service_ms)
        ttft_ms = policy.base_ttft_ms + load_ms + queue_ms
        tpot_ms = policy.hot_tpot_ms
        total_ms = ttft_ms + max(0, output_tokens - 1) * tpot_ms
        decisions.append({
            "request_id": int(req["request_id"]),
            "arrival_ms": arrival_ms,
            "adapter_id": adapter_id,
            "output_tokens": output_tokens,
            "cache_hit": hit,
            "load_ms": load_ms,
            "queue_ms": queue_ms,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "total_ms": total_ms,
            "slo_ttft_hit": ttft_ms <= ttft_slo_ms,
            "slo_tpot_hit": tpot_ms <= tpot_slo_ms,
        })

    ttft = [float(row["ttft_ms"]) for row in decisions]
    tpot = [float(row["tpot_ms"]) for row in decisions]
    total = [float(row["total_ms"]) for row in decisions]
    queue = [float(row["queue_ms"]) for row in decisions]
    loads = [float(row["load_ms"]) for row in decisions]
    first_arrival_ms = float(trace[0]["arrival_s"]) * 1000.0
    last_arrival_ms = float(trace[-1]["arrival_s"]) * 1000.0
    duration_s = max((last_arrival_ms - first_arrival_ms) / 1000.0, 1e-9)
    capacity_ms = max(duration_s * 1000.0 * max(policy.workers, 1), 1.0)
    requests = len(decisions)
    return {
        "policy": policy.name,
        "placement": policy.placement,
        "requests": requests,
        "mean_ttft_ms": mean(ttft),
        "p50_ttft_ms": percentile(ttft, 50),
        "p95_ttft_ms": percentile(ttft, 95),
        "p99_ttft_ms": percentile(ttft, 99),
        "mean_tpot_ms": mean(tpot),
        "p95_tpot_ms": percentile(tpot, 95),
        "mean_total_ms": mean(total),
        "p95_total_ms": percentile(total, 95),
        "p99_total_ms": percentile(total, 99),
        "throughput_req_s": requests / duration_s,
        "slo_ttft_attainment": (
            sum(1 for row in decisions if row["slo_ttft_hit"]) / requests
        ),
        "slo_tpot_attainment": (
            sum(1 for row in decisions if row["slo_tpot_hit"]) / requests
        ),
        "cache_hit_rate": hits / requests,
        "cache_miss_rate": misses / requests,
        "mean_load_ms": mean(loads),
        "p95_load_ms": percentile(loads, 95),
        "mean_queue_ms": mean(queue),
        "p95_queue_ms": percentile(queue, 95),
        "p99_queue_ms": percentile(queue, 99),
        "worker_utilization": total_service_ms / capacity_ms,
        "cloud_adapter_memory_gib": policy.cloud_adapter_memory_gib,
        "edge_adapter_memory_gib": policy.edge_adapter_memory_gib,
        "mean_wire_bytes": policy.wire_bytes,
        "quality_retention": policy.quality_retention,
        "privacy_exposure": policy.privacy_exposure,
        "adapter_load_events": misses,
        "mean_adapter_load_transfer_mb": (
            0.0 if hits == requests else policy.adapter_load_ms
        ),
        "notes": policy.notes,
        "sample_decisions": decisions[:64],
    }


def load_all_cloud_3b_metrics(repo: Path) -> dict[str, float]:
    data = load_json(repo / "all_edge_vs_cloud_qwen2p5_3b_gsm8k_summary_20260629.json")
    row = data["rows"]["cloud_5090_lora_sanitized"]
    steady = row["steady_excluding_first_run"]
    return {
        "ttft_ms": float(steady["mean_ttft_ms"]),
        "tpot_ms": float(steady["mean_tpot_ms"]),
        "service_ms": float(steady["mean_tpot_ms"]),
        "lora_load_ms": float(row["lora_load_s"]) * 1000.0,
        "peak_memory_reserved_gib": float(row["peak_memory_reserved_gib"]),
    }


def load_our_costs(repo: Path, mode: str) -> dict[str, float]:
    real = load_json(repo / "trace_level_real_block_cost_scheduler_summary_20260628.json")
    policy_costs = real["policy_costs"]
    if mode == "current_measured":
        cost = policy_costs["partial_int4_k8_b12"]
        return {
            "remote_tpot_ms": float(cost["remote_tpot_ms"]),
            "service_ms": float(cost["service_ms"]),
            "wire_bytes": float(cost["wire_bytes"]),
            "quality_retention": float(cost["quality_retention"]),
            "source": "trace_level_real_block_cost_scheduler_summary:partial_int4_k8_b12",
        }
    if mode == "optimized_target":
        grouped = load_json(
            repo / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
        )
        b8_grouped = next(row for row in grouped["rows"] if row["name"] == "b8_grouped")
        # Optimized target assumes production fused codec plus partial placement can
        # keep the edge path around the measured grouped batch-8 RTT scale.
        return {
            "remote_tpot_ms": float(b8_grouped["mean_roundtrip_ms"]),
            "service_ms": float(b8_grouped["mean_compute_ms"]),
            "wire_bytes": float(b8_grouped["mean_activation_bytes"]),
            "quality_retention": 1.0,
            "source": "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary:b8_grouped",
        }
    if mode in {"provider_gap_grouped_mean", "provider_gap_grouped_p95"}:
        gap = load_json(repo / "vllm_edge_provider_gap_analysis_20260629.json")
        projection = gap["grouped_projection"]
        grouped = gap["grouped_anchor"]
        grouped_summary = load_json(
            repo / "remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json"
        )
        grouped_row = next(
            row for row in grouped_summary["rows"]
            if row["name"] == grouped["name"]
        )
        if mode == "provider_gap_grouped_mean":
            remote_ttft_ms = float(
                projection["projected_provider_time_mean_anchor_ms"]
            )
            remote_tpot_ms = float(grouped["mean_roundtrip_ms"])
        else:
            remote_ttft_ms = float(
                projection["projected_provider_time_p95_anchor_ms"]
            )
            remote_tpot_ms = float(grouped["p95_roundtrip_ms"])
        return {
            "remote_ttft_ms": remote_ttft_ms,
            "remote_tpot_ms": remote_tpot_ms,
            "service_ms": float(grouped_row["mean_compute_ms"]),
            "wire_bytes": float(grouped_row["mean_activation_bytes"]),
            "quality_retention": 1.0,
            "source": f"vllm_edge_provider_gap_analysis:{mode}",
        }
    if mode in {
        "production_targeted_8016_mean",
        "production_targeted_8016_p95",
        "production_targeted_8016_long_mean",
        "production_targeted_8016_long_p95",
        "production_targeted_8016_long_p99",
    }:
        if "_long_" in mode:
            trace_path = (
                repo /
                "openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl"
            )
        else:
            trace_path = (
                repo /
                "openai_edge_8016_targeted_break_qkv_trace_20260630.jsonl"
            )
        trace = summarize_provider_trace(trace_path)
        if mode in {
            "production_targeted_8016_mean",
            "production_targeted_8016_long_mean",
        }:
            remote_ms = trace["mean_roundtrip_ms"]
        elif mode in {
            "production_targeted_8016_p95",
            "production_targeted_8016_long_p95",
        }:
            remote_ms = trace["p95_roundtrip_ms"]
        else:
            remote_ms = trace["p99_roundtrip_ms"]
        return {
            "remote_ttft_ms": remote_ms,
            "remote_tpot_ms": remote_ms,
            "service_ms": trace["mean_compute_ms"],
            "wire_bytes": trace["mean_wire_bytes"],
            "quality_retention": 1.0,
            "source": f"{trace_path.name}:{mode}",
            "provider_trace_summary": trace,
        }
    raise ValueError(f"unknown our mode {mode}")


def scale_remote_costs(costs: dict[str, Any], scale: float) -> dict[str, Any]:
    scaled = dict(costs)
    for key in ("remote_ttft_ms", "remote_tpot_ms"):
        if key in scaled:
            scaled[key] = float(scaled[key]) * scale
    scaled["source"] = f"{costs['source']};remote_cost_scale={scale:.3f}"
    scaled["remote_cost_scale"] = scale
    return scaled


def cloud_adapter_memory_gib(adapter_mb: int, slots: int) -> float:
    return adapter_mb * slots / 1024.0


def build_policies(
    *,
    repo: Path,
    adapters: int,
    adapter_mb: int,
    cloud_cache_slots: int,
    edge_cache_slots: int,
    cloud_workers: int,
    edge_workers: int,
    our_mode: str,
    edge_load_ms: float,
    remote_cost_scale: float,
    cloud_load_ms_override: float | None,
    cloud_load_blocks_worker: bool,
) -> tuple[list[ServingPolicy], dict[str, Any]]:
    cloud = load_all_cloud_3b_metrics(repo)
    ours = scale_remote_costs(load_our_costs(repo, our_mode),
                              remote_cost_scale)
    cloud_cache_slots = min(cloud_cache_slots, adapters)
    edge_cache_slots = min(edge_cache_slots, adapters)
    cloud_mem = cloud_adapter_memory_gib(adapter_mb, cloud_cache_slots)
    edge_mem = cloud_adapter_memory_gib(adapter_mb, edge_cache_slots)
    base_cloud_mem = float(cloud["peak_memory_reserved_gib"])
    policies = [
        ServingPolicy(
            name="all_cloud_unlimited_hot_cache",
            placement="all_cloud",
            cache_policy="all_hot",
            cache_slots=adapters,
            workers=cloud_workers,
            base_ttft_ms=float(cloud["ttft_ms"]),
            hot_tpot_ms=float(cloud["tpot_ms"]),
            service_ms=float(cloud["service_ms"]),
            adapter_load_ms=0.0,
            load_blocks_worker=False,
            quality_retention=1.0,
            privacy_exposure=1.0,
            cloud_adapter_memory_gib=cloud_adapter_memory_gib(adapter_mb, adapters),
            edge_adapter_memory_gib=0.0,
            wire_bytes=0.0,
            notes="Optimistic all-cloud upper bound: every LoRA is hot in cloud memory.",
        ),
        ServingPolicy(
            name="all_cloud_cache_limited_lru",
            placement="all_cloud",
            cache_policy="lru",
            cache_slots=cloud_cache_slots,
            workers=cloud_workers,
            base_ttft_ms=float(cloud["ttft_ms"]),
            hot_tpot_ms=float(cloud["tpot_ms"]),
            service_ms=float(cloud["service_ms"]),
            adapter_load_ms=(
                float(cloud["lora_load_ms"])
                if cloud_load_ms_override is None
                else cloud_load_ms_override
            ),
            load_blocks_worker=cloud_load_blocks_worker,
            quality_retention=1.0,
            privacy_exposure=1.0,
            cloud_adapter_memory_gib=base_cloud_mem + cloud_mem,
            edge_adapter_memory_gib=0.0,
            wire_bytes=0.0,
            notes="All-cloud with limited LoRA residency; cache miss pays measured PEFT LoRA load cost.",
        ),
        ServingPolicy(
            name=f"ours_edge_owned_{our_mode}",
            placement="cloud_base_edge_lora",
            cache_policy="hot_prefetch",
            cache_slots=edge_cache_slots,
            workers=edge_workers,
            base_ttft_ms=(
                float(cloud["ttft_ms"])
                + float(ours.get("remote_ttft_ms", ours["remote_tpot_ms"]))
            ),
            hot_tpot_ms=float(cloud["tpot_ms"]) + float(ours["remote_tpot_ms"]),
            service_ms=float(ours["service_ms"]),
            adapter_load_ms=edge_load_ms,
            load_blocks_worker=False,
            quality_retention=float(ours["quality_retention"]),
            privacy_exposure=0.0,
            cloud_adapter_memory_gib=base_cloud_mem,
            edge_adapter_memory_gib=edge_mem,
            wire_bytes=float(ours["wire_bytes"]),
            notes=(
                "Cloud runs the base model; edge owns LoRA and uses hot prefetch. "
                f"Cost mode source: {ours['source']}."
            ),
        ),
    ]
    metadata = {
        "cloud_3b_lora_hot": cloud,
        "our_cost": ours,
        "cloud_lora_memory_gib": cloud_mem,
        "edge_lora_memory_gib": edge_mem,
    }
    return policies, metadata


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy = {row["policy"]: row for row in rows}
    cloud_hot = by_policy["all_cloud_unlimited_hot_cache"]
    cloud_limited = by_policy["all_cloud_cache_limited_lru"]
    ours = next(row for row in rows if row["policy"].startswith("ours_edge_owned"))
    return {
        "ours_vs_cloud_hot": {
            "mean_ttft_delta_ms": ours["mean_ttft_ms"] - cloud_hot["mean_ttft_ms"],
            "p95_ttft_delta_ms": ours["p95_ttft_ms"] - cloud_hot["p95_ttft_ms"],
            "throughput_ratio": ours["throughput_req_s"] / cloud_hot["throughput_req_s"],
            "slo_delta": ours["slo_ttft_attainment"] - cloud_hot["slo_ttft_attainment"],
            "privacy_exposure_delta": ours["privacy_exposure"] - cloud_hot["privacy_exposure"],
        },
        "ours_vs_cloud_cache_limited": {
            "mean_ttft_delta_ms": ours["mean_ttft_ms"] - cloud_limited["mean_ttft_ms"],
            "p95_ttft_delta_ms": ours["p95_ttft_ms"] - cloud_limited["p95_ttft_ms"],
            "p99_ttft_delta_ms": ours["p99_ttft_ms"] - cloud_limited["p99_ttft_ms"],
            "slo_delta": ours["slo_ttft_attainment"] - cloud_limited["slo_ttft_attainment"],
            "cloud_adapter_memory_saved_gib": (
                cloud_limited["cloud_adapter_memory_gib"]
                - ours["cloud_adapter_memory_gib"]
            ),
            "privacy_exposure_delta": (
                ours["privacy_exposure"] - cloud_limited["privacy_exposure"]
            ),
            "ours_better_p95": ours["p95_ttft_ms"] < cloud_limited["p95_ttft_ms"],
            "ours_better_slo": (
                ours["slo_ttft_attainment"]
                > cloud_limited["slo_ttft_attainment"]
            ),
        },
    }


def run_scenario(args: argparse.Namespace, adapters: int,
                 arrival_rate: float) -> dict[str, Any]:
    repo = Path(args.repo)
    edge_load_ms = float(load_json(repo / "cache_bench_jetson_512mb_20260625.json")[
        "p95_load_ms"
    ])
    trace = generate_trace(
        adapters=adapters,
        requests=args.requests,
        arrival_rate=arrival_rate,
        zipf_alpha=args.zipf_alpha,
        seed=args.seed + adapters * 1000 + int(arrival_rate * 100),
    )
    policies, metadata = build_policies(
        repo=repo,
        adapters=adapters,
        adapter_mb=args.adapter_mb,
        cloud_cache_slots=args.cloud_cache_slots,
        edge_cache_slots=args.edge_cache_slots,
        cloud_workers=args.cloud_workers,
        edge_workers=args.edge_workers,
        our_mode=args.our_mode,
        edge_load_ms=edge_load_ms,
        remote_cost_scale=args.remote_cost_scale,
        cloud_load_ms_override=args.cloud_load_ms_override,
        cloud_load_blocks_worker=args.cloud_load_blocks_worker,
    )
    rows = [
        simulate_policy(
            trace,
            policy,
            adapters=adapters,
            ttft_slo_ms=args.ttft_slo_ms,
            tpot_slo_ms=args.tpot_slo_ms,
        )
        for policy in policies
    ]
    return {
        "scenario": {
            "adapters": adapters,
            "arrival_rate": arrival_rate,
            "requests": args.requests,
            "zipf_alpha": args.zipf_alpha,
            "adapter_mb": args.adapter_mb,
            "cloud_cache_slots": min(args.cloud_cache_slots, adapters),
            "edge_cache_slots": min(args.edge_cache_slots, adapters),
            "cloud_workers": args.cloud_workers,
            "edge_workers": args.edge_workers,
            "our_mode": args.our_mode,
            "ttft_slo_ms": args.ttft_slo_ms,
            "tpot_slo_ms": args.tpot_slo_ms,
        },
        "measured_inputs": metadata,
        "rows": rows,
        "comparison": compare(rows),
    }


def summarize_scenarios(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    wins = [
        s for s in scenarios
        if s["comparison"]["ours_vs_cloud_cache_limited"]["ours_better_p95"]
    ]
    slo_wins = [
        s for s in scenarios
        if s["comparison"]["ours_vs_cloud_cache_limited"]["ours_better_slo"]
    ]
    return {
        "scenarios": len(scenarios),
        "ours_better_p95_vs_cache_limited_cloud": len(wins),
        "ours_better_slo_vs_cache_limited_cloud": len(slo_wins),
        "caveat": (
            "Trace-level proxy. all_cloud_unlimited_hot_cache is the raw latency "
            "upper bound; all_cloud_cache_limited_lru exposes the multi-adapter "
            "weakness by charging measured LoRA load cost on cache misses."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output", required=True)
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--adapter-counts", type=int, nargs="+",
                        default=[10, 50, 100])
    parser.add_argument("--arrival-rates", type=float, nargs="+",
                        default=[2.0, 4.0, 8.0, 16.0])
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--adapter-mb", type=int, default=512)
    parser.add_argument("--cloud-cache-slots", type=int, default=8)
    parser.add_argument("--edge-cache-slots", type=int, default=128)
    parser.add_argument("--cloud-workers", type=int, default=1)
    parser.add_argument("--edge-workers", type=int, default=1)
    parser.add_argument("--cloud-load-ms-override", type=float)
    parser.add_argument("--cloud-load-blocks-worker", action="store_true")
    parser.add_argument("--remote-cost-scale", type=float, default=1.0)
    parser.add_argument("--our-mode",
                        choices=[
                            "current_measured",
                            "optimized_target",
                            "provider_gap_grouped_mean",
                            "provider_gap_grouped_p95",
                            "production_targeted_8016_mean",
                            "production_targeted_8016_p95",
                            "production_targeted_8016_long_mean",
                            "production_targeted_8016_long_p95",
                            "production_targeted_8016_long_p99",
                        ],
                        default="optimized_target")
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    scenarios = [
        run_scenario(args, adapters, arrival_rate)
        for adapters in args.adapter_counts
        for arrival_rate in args.arrival_rates
    ]
    result = {
        "benchmark": "cloud_weakness_vs_ours_scheduler_sim",
        "date": "2026-06-29",
        "summary": summarize_scenarios(scenarios),
        "scenarios": scenarios,
    }
    output = Path(args.output)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "scenarios": len(scenarios),
        **result["summary"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
