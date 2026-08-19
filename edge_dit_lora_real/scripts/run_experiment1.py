#!/usr/bin/env python3
"""Experiment 1: working-set, cache, and capacity trace study."""

from __future__ import annotations

import argparse
import random
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, percentile, read_json, utc_timestamp, write_json, write_jsonl


REAL_REPLAY_PATH = PROCESSED_ROOT / "experiment4_real_replay.json"


def _load_measured_edge_runtime() -> tuple[float | None, dict[str, Any]]:
    if not REAL_REPLAY_PATH.exists():
        return None, {}
    try:
        replay = read_json(REAL_REPLAY_PATH)
        cloud_edge = replay["modes"]["cloud_edge"]
        if not bool(cloud_edge.get("success", False)):
            return None, {"source": str(REAL_REPLAY_PATH), "available": False}
        if int(cloud_edge.get("completed_requests", 0)) <= 0:
            return None, {"source": str(REAL_REPLAY_PATH), "available": False}
        request_ms = float(cloud_edge["mean_request_ms"])
        transport = cloud_edge.get("request_transport", {}) or {}
        return request_ms, {
            "source": str(REAL_REPLAY_PATH),
            "available": True,
            "request_runtime_ms": request_ms,
            "request_transport": transport,
            "runtime_source": "experiment4_real_replay.modes.cloud_edge.mean_request_ms",
        }
    except (KeyError, TypeError, ValueError):
        return None, {"source": str(REAL_REPLAY_PATH), "available": False}


def weighted_sample_zipf(n: int, alpha: float, rng: random.Random) -> int:
    if alpha <= 0:
        return rng.randrange(n)
    weights = [1.0 / ((idx + 1) ** alpha) for idx in range(n)]
    total = sum(weights)
    x = rng.random() * total
    acc = 0.0
    for idx, weight in enumerate(weights):
        acc += weight
        if x <= acc:
            return idx
    return n - 1


def generate_requests(
    *,
    working_set_ids: list[int],
    request_count: int,
    arrival_rate: float,
    zipf_alpha: float,
    seed: int,
    prompt_template: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    now = 0.0
    requests = []
    for request_id in range(request_count):
        now += rng.expovariate(arrival_rate)
        if zipf_alpha <= 0:
            lora_id = rng.choice(working_set_ids)
        else:
            offset = weighted_sample_zipf(len(working_set_ids), zipf_alpha, rng)
            lora_id = working_set_ids[offset]
        requests.append(
            {
                "request_id": request_id,
                "arrival_time": now,
                "lora_id": lora_id,
                "prompt": prompt_template.format(lora_id=lora_id),
                "width": 1024,
                "height": 1024,
                "steps": 9,
                "seed": 42 + request_id,
            }
        )
    return requests


def distinct_inflight(rows: deque[tuple[float, int]], now: float) -> int:
    while rows and rows[0][0] <= now:
        rows.popleft()
    return len({lora_id for _, lora_id in rows})


def _capacity_reason(p95_latency_ms: float, error_rate: float, warm_single_request_ms: float) -> str:
    p95_ok = p95_latency_ms < warm_single_request_ms * 1.5
    error_ok = error_rate < 0.01
    if p95_ok and error_ok:
        return "pass"
    if not p95_ok and not error_ok:
        return "both_failed"
    if not p95_ok:
        return "p95_too_high"
    return "error_rate_too_high"


@dataclass(frozen=True)
class Mode:
    name: str
    placement: str
    miss_penalty_source: str
    keeps_full_lora_in_cloud: bool
    cloud_hbm_multiplier: float
    cpu_ram_multiplier: float


MODES = [
    Mode(
        name="pure_cloud_gpu_resident",
        placement="cloud",
        miss_penalty_source="full_load_and_h2d_ms",
        keeps_full_lora_in_cloud=True,
        cloud_hbm_multiplier=1.0,
        cpu_ram_multiplier=0.0,
    ),
    Mode(
        name="pure_cloud_vllm_omni_cpu_cache",
        placement="cloud",
        miss_penalty_source="cpu_to_gpu_ms",
        keeps_full_lora_in_cloud=False,
        cloud_hbm_multiplier=0.20,
        cpu_ram_multiplier=1.0,
    ),
    Mode(
        name="cloud_edge_ideal",
        placement="cloud_edge_ideal",
        miss_penalty_source="none",
        keeps_full_lora_in_cloud=False,
        cloud_hbm_multiplier=0.0,
        cpu_ram_multiplier=0.0,
    ),
]


def run_mode(
    *,
    requests: list[dict[str, Any]],
    manifest_by_id: dict[int, dict[str, Any]],
    family_costs: dict[str, dict[str, Any]],
    mode: Mode,
    cache_slots: int,
    warm_single_request_ms: float,
    service_jitter_ms: float,
    edge_request_runtime_ms: float | None = None,
    edge_runtime_source: str | None = None,
    edge_transport_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cache: OrderedDict[int, None] = OrderedDict()
    rows = []
    current_ready_ms = 0.0
    eviction_count = 0
    hit_count = 0
    miss_count = 0
    load_latencies = []
    inflight = deque()
    cloud_hbm_peaks = []
    cpu_ram_peaks = []
    errors = 0
    for req in requests:
        arrival_ms = float(req["arrival_time"]) * 1000.0
        lora_id = int(req["lora_id"])
        adapter = manifest_by_id[lora_id]
        family = family_costs[adapter["source_adapter"]]
        in_cache = lora_id in cache if cache_slots > 0 else False
        if mode.name == "cloud_edge_ideal":
            in_cache = True
        if in_cache:
            hit_count += 1
        else:
            miss_count += 1
        load_ms = 0.0
        if not in_cache:
            if mode.miss_penalty_source == "full_load_and_h2d_ms":
                load_ms = float(family["load_ms"]["mean"]) + float(
                    family["cpu_to_gpu_ms"]["mean"]
                )
            elif mode.miss_penalty_source == "cpu_to_gpu_ms":
                load_ms = float(family["cpu_to_gpu_ms"]["mean"])
            elif mode.miss_penalty_source == "none":
                load_ms = 0.0
            load_latencies.append(load_ms)
            if cache_slots > 0 and mode.name != "cloud_edge_ideal":
                if len(cache) >= cache_slots and cache:
                    cache.popitem(last=False)
                    eviction_count += 1
                cache[lora_id] = None
        elif lora_id in cache:
            cache.move_to_end(lora_id)
        start_ms = max(current_ready_ms, arrival_ms)
        service_ms = warm_single_request_ms + load_ms + service_jitter_ms
        if mode.name == "cloud_edge_ideal" and edge_request_runtime_ms is not None:
            service_ms = max(edge_request_runtime_ms, load_ms + service_jitter_ms)
        done_ms = start_ms + service_ms
        current_ready_ms = done_ms
        inflight.append((done_ms, lora_id))
        concurrent_distinct = distinct_inflight(inflight, arrival_ms)
        active_hbm = 0.0
        active_cpu = 0.0
        for cached_lora_id in cache.keys():
            fam = family_costs[manifest_by_id[cached_lora_id]["source_adapter"]]
            active_hbm += float(fam["hbm_bytes"]) * mode.cloud_hbm_multiplier
            active_cpu += float(fam["hbm_bytes"]) * mode.cpu_ram_multiplier
        cloud_hbm_peaks.append(active_hbm)
        cpu_ram_peaks.append(active_cpu)
        latency_ms = done_ms - arrival_ms
        if latency_ms > warm_single_request_ms * 3.0:
            errors += 1
        row = {
            "request_id": req["request_id"],
            "arrival_ms": arrival_ms,
            "start_ms": start_ms,
            "done_ms": done_ms,
            "latency_ms": latency_ms,
            "lora_id": lora_id,
            "cache_hit": in_cache,
            "lora_load_latency_ms": load_ms,
            "concurrent_distinct_loras": concurrent_distinct,
            "cloud_hbm_usage_bytes": active_hbm,
            "cpu_ram_usage_bytes": active_cpu,
        }
        if mode.name == "cloud_edge_ideal":
            edge_transport = edge_transport_meta or {}
            row["edge_request_runtime_ms"] = edge_request_runtime_ms
            row["edge_runtime_source"] = edge_runtime_source
            row["edge_transport"] = edge_transport
        rows.append(row)
    latencies = [float(row["latency_ms"]) for row in rows]
    total_time_s = max(rows[-1]["done_ms"] - rows[0]["arrival_ms"], 1.0) / 1000.0
    p95_latency_ms = percentile(latencies, 95)
    error_rate = errors / len(rows)
    capacity_pass = p95_latency_ms < warm_single_request_ms * 1.5 and error_rate < 0.01
    measured_edge_capacity_gain = None
    if mode.name == "cloud_edge_ideal" and edge_request_runtime_ms is not None:
        measured_edge_capacity_gain = max(
            warm_single_request_ms / max(edge_request_runtime_ms, 1e-6) - 1.0,
            0.0,
        )
    return {
        "mode": mode.name,
        "placement": mode.placement,
        "requests": len(rows),
        "cache_slots": cache_slots,
        "concurrent_distinct_loras_peak": max(
            (int(row["concurrent_distinct_loras"]) for row in rows), default=0
        ),
        "cache_hit_rate": hit_count / len(rows),
        "cache_miss_rate": miss_count / len(rows),
        "eviction_count": eviction_count,
        "mean_lora_load_latency_ms": mean(load_latencies) if load_latencies else 0.0,
        "max_gpu_hbm_usage_bytes": max(cloud_hbm_peaks, default=0.0),
        "max_cpu_ram_usage_bytes": max(cpu_ram_peaks, default=0.0),
        "throughput_req_s": len(rows) / total_time_s,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": p95_latency_ms,
        "p99_latency_ms": percentile(latencies, 99),
        "error_rate": error_rate,
        "capacity_pass": capacity_pass,
        "capacity_reason": _capacity_reason(p95_latency_ms, error_rate, warm_single_request_ms),
        "max_sustainable_arrival_rate": 0.0,
        "measured_edge_capacity_gain": measured_edge_capacity_gain,
        "edge_request_runtime_ms": edge_request_runtime_ms,
        "edge_runtime_source": edge_runtime_source,
        "edge_transport": edge_transport_meta,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=PROCESSED_ROOT / "lora_manifest.json")
    ap.add_argument(
        "--adapter-loads",
        type=Path,
        default=PROCESSED_ROOT / "adapter_load_measurements.json",
    )
    ap.add_argument("--working-set-sizes", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--cache-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--zipf-alphas", type=float, nargs="+", default=[0.0, 0.8, 1.2])
    ap.add_argument("--request-count", type=int, default=2000)
    ap.add_argument("--arrival-rates", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--warm-single-request-ms",
        type=float,
        default=2500.0,
        help="Queueing service baseline used for capacity thresholding.",
    )
    ap.add_argument("--service-jitter-ms", type=float, default=20.0)
    args = ap.parse_args()
    ensure_layout()
    manifest = read_json(args.manifest)
    adapter_loads = read_json(args.adapter_loads)
    manifest_by_id = {int(row["lora_id"]): row for row in manifest["entries"]}
    family_costs = {row["source_adapter"]: row for row in adapter_loads["rows"]}
    run_id = utc_timestamp()
    edge_request_runtime_ms, edge_runtime_meta = _load_measured_edge_runtime()
    all_summaries = []
    capacity_rows = []
    capacity_gain_rows = []
    for ws in args.working_set_sizes:
        working_set_ids = list(range(ws))
        for alpha in args.zipf_alphas:
            for arrival_rate in args.arrival_rates:
                requests = generate_requests(
                    working_set_ids=working_set_ids,
                    request_count=args.request_count,
                    arrival_rate=arrival_rate,
                    zipf_alpha=alpha,
                    seed=args.seed + ws * 100 + int(alpha * 100) + int(arrival_rate * 1000),
                    prompt_template="a detailed portrait using adapter {lora_id}",
                )
                trace_dir = (
                    RAW_ROOT
                    / "exp1"
                    / run_id
                    / f"ws{ws}_alpha{alpha}_lambda{arrival_rate}"
                )
                write_jsonl(trace_dir / "requests.jsonl", requests)
                for cache_slots in args.cache_sizes:
                    for mode in MODES:
                        result = run_mode(
                            requests=requests,
                            manifest_by_id=manifest_by_id,
                            family_costs=family_costs,
                            mode=mode,
                            cache_slots=cache_slots,
                            warm_single_request_ms=args.warm_single_request_ms,
                            service_jitter_ms=args.service_jitter_ms,
                            edge_request_runtime_ms=(
                                edge_request_runtime_ms if mode.name == "cloud_edge_ideal" else None
                            ),
                            edge_runtime_source=(
                                edge_runtime_meta.get("runtime_source") if mode.name == "cloud_edge_ideal" else None
                            ),
                            edge_transport_meta=(
                                edge_runtime_meta.get("request_transport") if mode.name == "cloud_edge_ideal" else None
                            ),
                        )
                        summary = {
                            "run_id": run_id,
                            "working_set_size": ws,
                            "zipf_alpha": alpha,
                            "arrival_rate": arrival_rate,
                            "cache_slots": cache_slots,
                            **{k: v for k, v in result.items() if k != "rows"},
                        }
                        all_summaries.append(summary)
                        write_json(
                            trace_dir / f"{mode.name}_cache{cache_slots}.json",
                            {"summary": summary, "rows": result["rows"]},
                        )
    for ws in args.working_set_sizes:
        for alpha in args.zipf_alphas:
            for cache_slots in args.cache_sizes:
                mode_rows = {}
                for mode in MODES:
                    candidates = [
                        row
                        for row in all_summaries
                        if row["working_set_size"] == ws
                        and float(row["zipf_alpha"]) == float(alpha)
                        and row["cache_slots"] == cache_slots
                        and row["mode"] == mode.name
                    ]
                    passed = [row for row in candidates if row["capacity_pass"]]
                    max_sustainable_arrival_rate = max(
                        (float(row["arrival_rate"]) for row in passed),
                        default=0.0,
                    )
                    for row in candidates:
                        row["max_sustainable_arrival_rate"] = max_sustainable_arrival_rate
                    mode_rows[mode.name] = {
                        "mode": mode.name,
                        "placement": mode.placement,
                        "max_sustainable_arrival_rate": max_sustainable_arrival_rate,
                        "passes": len(passed),
                        "total_scenes": len(candidates),
                        "best_throughput_req_s": max((float(row["throughput_req_s"]) for row in candidates), default=0.0),
                        "best_p95_latency_ms": min((float(row["p95_latency_ms"]) for row in candidates), default=0.0),
                        "best_error_rate": min((float(row["error_rate"]) for row in candidates), default=0.0),
                    }
                    capacity_rows.append(
                        {
                            "working_set_size": ws,
                            "zipf_alpha": alpha,
                            "cache_slots": cache_slots,
                            **mode_rows[mode.name],
                        }
                    )
                baseline = mode_rows["pure_cloud_gpu_resident"]
                edge = mode_rows["cloud_edge_ideal"]
                capacity_gain_rows.append(
                    {
                        "working_set_size": ws,
                        "zipf_alpha": alpha,
                        "cache_slots": cache_slots,
                        "baseline_mode": "pure_cloud_gpu_resident",
                        "edge_mode": "cloud_edge_ideal",
                        "baseline_max_sustainable_arrival_rate": baseline["max_sustainable_arrival_rate"],
                        "edge_max_sustainable_arrival_rate": edge["max_sustainable_arrival_rate"],
                        "capacity_gain_abs": edge["max_sustainable_arrival_rate"] - baseline["max_sustainable_arrival_rate"],
                        "capacity_gain_ratio": (
                            edge["max_sustainable_arrival_rate"] / baseline["max_sustainable_arrival_rate"]
                            if baseline["max_sustainable_arrival_rate"] > 0
                            else None
                        ),
                        "baseline_best_throughput_req_s": baseline["best_throughput_req_s"],
                        "edge_best_throughput_req_s": edge["best_throughput_req_s"],
                        "baseline_best_p95_latency_ms": baseline["best_p95_latency_ms"],
                        "edge_best_p95_latency_ms": edge["best_p95_latency_ms"],
                        "baseline_best_error_rate": baseline["best_error_rate"],
                        "edge_best_error_rate": edge["best_error_rate"],
                        "measured_edge_request_runtime_ms": edge.get("edge_request_runtime_ms"),
                        "measured_edge_runtime_source": edge.get("edge_runtime_source"),
                        "measured_edge_capacity_gain": edge.get("measured_edge_capacity_gain"),
                        "measured_edge_transport": edge.get("edge_transport"),
                    }
                )
    payload = {
        "run_id": run_id,
        "config": {
            "working_set_sizes": args.working_set_sizes,
            "cache_sizes": args.cache_sizes,
            "zipf_alphas": args.zipf_alphas,
            "request_count": args.request_count,
            "arrival_rates": args.arrival_rates,
            "warm_single_request_ms": args.warm_single_request_ms,
            "service_jitter_ms": args.service_jitter_ms,
        },
        "rows": all_summaries,
        "capacity_rows": capacity_rows,
        "capacity_gain_rows": capacity_gain_rows,
    }
    write_json(RAW_ROOT / "exp1" / run_id / "summary.json", payload)
    write_json(PROCESSED_ROOT / "experiment1_summary.json", payload)
    print(PROCESSED_ROOT / "experiment1_summary.json")


if __name__ == "__main__":
    main()
