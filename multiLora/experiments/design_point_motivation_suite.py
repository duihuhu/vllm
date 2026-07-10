#!/usr/bin/env python3
"""Build motivation evidence tables for each proposed design point.

This script is intentionally lightweight: it composes existing measured
microbenchmarks into design-point level summaries that can be cited in the
topic/storyline document.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import OrderedDict, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    weight = pos - lo
    return values[lo] * (1.0 - weight) + values[hi] * weight


def summarize_precision(compression_path: Path) -> dict[str, Any]:
    rows = load_json(compression_path)
    by_unit: dict[tuple[int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        unit = (int(row["layer"]), str(row["module"]))
        by_unit[unit][str(row["method"])] = row

    units = []
    for unit, methods in sorted(by_unit.items()):
        if {"fp16", "int8", "int4"} <= set(methods):
            fp16 = methods["fp16"]
            units.append({
                "layer": unit[0],
                "module": unit[1],
                "fp16_bytes": float(fp16["activation_bytes"]),
                "int8_bytes": float(fp16["activation_bytes"]) * (
                    1.0 - float(methods["int8"]["bytes_reduction_vs_fp16"])
                ),
                "int4_bytes": float(fp16["activation_bytes"]) * (
                    1.0 - float(methods["int4"]["bytes_reduction_vs_fp16"])
                ),
                "int8_error": float(methods["int8"]["relative_delta_error"]),
                "int4_error": float(methods["int4"]["relative_delta_error"]),
            })

    def select(policy: str, unit: dict[str, Any], rng: random.Random) -> str:
        if policy == "all_fp16":
            return "fp16"
        if policy == "all_int8":
            return "int8"
        if policy == "all_int4":
            return "int4"
        if policy == "random_mixed":
            return rng.choice(["fp16", "int8", "int4"])
        if policy == "sensitivity_strict":
            return "int8" if unit["int8_error"] <= 0.03 else "fp16"
        if policy == "sensitivity_balanced":
            if unit["int4_error"] <= 0.10:
                return "int4"
            if unit["int8_error"] <= 0.05:
                return "int8"
            return "fp16"
        if policy == "sensitivity_aggressive":
            if unit["int4_error"] <= 0.25:
                return "int4"
            if unit["int8_error"] <= 0.08:
                return "int8"
            return "fp16"
        raise ValueError(f"unknown policy: {policy}")

    policies = [
        "all_fp16",
        "all_int8",
        "all_int4",
        "random_mixed",
        "sensitivity_strict",
        "sensitivity_balanced",
        "sensitivity_aggressive",
    ]
    fp16_total_bytes = sum(unit["fp16_bytes"] for unit in units)
    rng = random.Random(7)
    summaries = []
    for policy in policies:
        errors = []
        bytes_total = 0.0
        mix = {"fp16": 0, "int8": 0, "int4": 0}
        selected_units = []
        for unit in units:
            precision = select(policy, unit, rng)
            mix[precision] += 1
            if precision == "fp16":
                err = 0.0
                bytes_total += unit["fp16_bytes"]
            elif precision == "int8":
                err = unit["int8_error"]
                bytes_total += unit["int8_bytes"]
            else:
                err = unit["int4_error"]
                bytes_total += unit["int4_bytes"]
            errors.append(err)
            selected_units.append({
                "layer": unit["layer"],
                "module": unit["module"],
                "precision": precision,
                "relative_delta_error": err,
            })
        summaries.append({
            "policy": policy,
            "units": len(units),
            "bytes_factor_vs_fp16": bytes_total / fp16_total_bytes,
            "bytes_reduction_vs_fp16": 1.0 - bytes_total / fp16_total_bytes,
            "mean_relative_delta_error": mean(errors),
            "p95_relative_delta_error": percentile(errors, 95),
            "max_relative_delta_error": max(errors),
            "precision_mix": mix,
        })
    int4_units = sorted(units, key=lambda row: row["int4_error"])
    int8_units = sorted(units, key=lambda row: row["int8_error"], reverse=True)
    return {
        "source": str(compression_path),
        "unit_count": len(units),
        "policy_summaries": summaries,
        "least_int4_sensitive_units": int4_units[:10],
        "most_int8_sensitive_units": int8_units[:10],
    }


def summarize_quality(repo: Path) -> dict[str, Any]:
    paths = [
        repo / "real_lora_meow_ablation_20260625/real_lora_ablation_suite_summary.json",
        repo / "real_lora_woof_ablation_20260625/real_lora_ablation_suite_summary.json",
        repo / "real_lora_oink_ablation_20260625/real_lora_ablation_suite_summary.json",
        repo / "medium_large_manifest_results_20260625/qwen2p5_1p5b_csc_lora_k8/real_lora_ablation_suite_summary.json",
        repo / "medium_large_manifest_results_3b7b_20260625/qwen2p5_3b_gsm8k_lora_k8/real_lora_ablation_suite_summary.json",
        repo / "medium_large_manifest_results_3b7b_20260625/qwen2p5_7b_csc_lora_k8/real_lora_ablation_suite_summary.json",
    ]
    out = []
    for path in paths:
        data = load_json(path)
        summaries = data["summaries"]
        full = next(row for row in summaries if row["strategy"] == "full")
        none = next(row for row in summaries if row["strategy"] == "none")
        partial = [
            row for row in summaries
            if row["strategy"] not in {"full", "none"}
        ]
        best = max(partial, key=lambda row: row["target_hit_rate"])
        worst = min(partial, key=lambda row: row["target_hit_rate"])
        out.append({
            "experiment": path.parent.name,
            "none_hit_rate": none["target_hit_rate"],
            "full_hit_rate": full["target_hit_rate"],
            "best_partial_strategy": best["strategy"],
            "best_partial_hit_rate": best["target_hit_rate"],
            "worst_partial_strategy": worst["strategy"],
            "worst_partial_hit_rate": worst["target_hit_rate"],
            "best_partial_retention_vs_full": (
                best["target_hit_rate"] / full["target_hit_rate"]
                if full["target_hit_rate"] else 0.0
            ),
            "spread_between_partial_strategies": (
                best["target_hit_rate"] - worst["target_hit_rate"]
            ),
        })
    return {
        "experiments": out,
        "mean_partial_spread": mean(
            row["spread_between_partial_strategies"] for row in out
        ),
    }


def find_comm_row(rows: list[dict[str, Any]], hidden: int, dtype: str,
                  batch: int, block: int) -> dict[str, Any]:
    candidates = [
        row for row in rows
        if row["hidden_size"] == hidden
        and row["dtype"] == dtype
        and row["batch_size"] == batch
        and row["block_size"] == block
        and row["remote_layers"] == 32
    ]
    if not candidates:
        raise ValueError(
            f"missing comm row hidden={hidden} dtype={dtype} "
            f"batch={batch} block={block}"
        )
    return candidates[0]


def summarize_communication(repo: Path) -> dict[str, Any]:
    b1 = load_json(
        repo / "comm_bench_overlay_scaling_h2048_5120_b1_20260625.json")
    b8 = load_json(
        repo / "comm_bench_overlay_scaling_h4096_5120_b8_20260625.json")
    selected = []
    for rows, batch in [(b1, 1), (b8, 8)]:
        for hidden in [4096, 5120]:
            for dtype in ["fp16", "int8"]:
                for block in ([1, 32] if batch == 1 else [32]):
                    row = find_comm_row(rows, hidden, dtype, batch, block)
                    selected.append({
                        "hidden_size": hidden,
                        "batch_size": batch,
                        "dtype": dtype,
                        "block_size": block,
                        "bytes_per_remote_call": row["bytes_per_remote_call"],
                        "mean_roundtrip_ms": row["mean_roundtrip_ms"],
                        "estimated_per_token_remote_ms": (
                            row["estimated_per_token_remote_ms"]
                        ),
                    })
    fp16_b8 = find_comm_row(b8, 5120, "fp16", 8, 32)
    int8_b8 = find_comm_row(b8, 5120, "int8", 8, 32)
    fp16_b1 = find_comm_row(b1, 5120, "fp16", 1, 32)
    int8_b1 = find_comm_row(b1, 5120, "int8", 1, 32)
    return {
        "selected_rows": selected,
        "block32_vs_layerwise_speedup_5120_fp16_b1": (
            find_comm_row(b1, 5120, "fp16", 1, 1)[
                "estimated_per_token_remote_ms"
            ] / fp16_b1["estimated_per_token_remote_ms"]
        ),
        "int8_rtt_reduction_5120_b1_block32": (
            fp16_b1["mean_roundtrip_ms"] - int8_b1["mean_roundtrip_ms"]
        ) / fp16_b1["mean_roundtrip_ms"],
        "int8_rtt_reduction_5120_b8_block32": (
            fp16_b8["mean_roundtrip_ms"] - int8_b8["mean_roundtrip_ms"]
        ) / fp16_b8["mean_roundtrip_ms"],
    }


def summarize_batching(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    selected = []
    for hidden, rank in [(4096, 64), (5120, 64), (5120, 32)]:
        single = next(
            row for row in rows
            if row["hidden_size"] == hidden
            and row["rank"] == rank
            and row["adapters"] == 1
            and row["requests_per_adapter"] == 1
        )
        batched = next(
            row for row in rows
            if row["hidden_size"] == hidden
            and row["rank"] == rank
            and row["adapters"] == 16
            and row["requests_per_adapter"] == 8
        )
        selected.append({
            "hidden_size": hidden,
            "rank": rank,
            "single_per_request_us": single["per_request_us"],
            "batched_per_request_us": batched["per_request_us"],
            "speedup": (
                single["per_request_us"] / batched["per_request_us"]
            ),
            "batched_total_requests": batched["total_requests"],
            "batched_step_ms": batched["mean_ms"],
        })
    return {
        "source": str(path),
        "selected_rows": selected,
        "mean_speedup": mean(row["speedup"] for row in selected),
    }


def zipf_ids(adapters: int, requests: int, alpha: float,
             rng: random.Random) -> list[int]:
    weights = [1.0 / ((idx + 1) ** alpha) for idx in range(adapters)]
    total = sum(weights)
    probs = [weight / total for weight in weights]
    cdf = []
    acc = 0.0
    for prob in probs:
        acc += prob
        cdf.append(acc)
    ids = []
    for _ in range(requests):
        x = rng.random()
        lo, hi = 0, adapters - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        ids.append(lo)
    return ids


def simulate_lru(ids: list[int], cache_slots: int, cold_ms: float) -> dict[str, Any]:
    cache: OrderedDict[int, None] = OrderedDict()
    penalties = []
    hits = 0
    for adapter_id in ids:
        if adapter_id in cache:
            hits += 1
            penalties.append(0.0)
            cache.move_to_end(adapter_id)
        else:
            penalties.append(cold_ms)
            cache[adapter_id] = None
            if len(cache) > cache_slots:
                cache.popitem(last=False)
    return {
        "cache_slots": cache_slots,
        "hit_rate": hits / len(ids),
        "mean_load_penalty_ms": mean(penalties),
        "p95_load_penalty_ms": percentile(penalties, 95),
        "misses": len(ids) - hits,
    }


def summarize_cache(repo: Path) -> dict[str, Any]:
    measured = {}
    for size in [16, 64, 128, 256, 512]:
        path = (
            repo / f"cache_bench_jetson_{size}mb_20260625.json"
            if size >= 128
            else repo / (
                "cache_bench_jetson_20260624.json"
                if size == 16
                else "cache_bench_jetson_64mb_20260624.json"
            )
        )
        data = load_json(path)
        measured[size] = data["p95_load_ms"]
    rng = random.Random(11)
    ids = zipf_ids(adapters=1000, requests=5000, alpha=1.2, rng=rng)
    rows = []
    for adapter_mb in [16, 64, 512]:
        for slots in [8, 32, 128]:
            row = simulate_lru(ids, slots, measured[adapter_mb])
            row.update({
                "adapter_mb": adapter_mb,
                "adapters": 1000,
                "requests": 5000,
                "zipf_alpha": 1.2,
                "cold_load_ms": measured[adapter_mb],
            })
            rows.append(row)
    return {
        "measured_p95_load_ms": measured,
        "zipf_lru_simulation": rows,
    }


def summarize_policy_pareto(repo: Path) -> dict[str, Any]:
    comm = summarize_communication(repo)
    cache = summarize_cache(repo)
    quality = summarize_quality(repo)
    batching = summarize_batching(
        repo / "cublas_multi_lora_batch_jetson_20260625.jsonl")
    precision = summarize_precision(
        repo / "real_activation_compression_qwen3_meow_20260625.json")

    block32_5120_fp16 = next(
        row for row in comm["selected_rows"]
        if row["hidden_size"] == 5120
        and row["batch_size"] == 1
        and row["dtype"] == "fp16"
        and row["block_size"] == 32
    )
    block32_5120_int8 = next(
        row for row in comm["selected_rows"]
        if row["hidden_size"] == 5120
        and row["batch_size"] == 1
        and row["dtype"] == "int8"
        and row["block_size"] == 32
    )
    layerwise_5120_fp16 = next(
        row for row in comm["selected_rows"]
        if row["hidden_size"] == 5120
        and row["batch_size"] == 1
        and row["dtype"] == "fp16"
        and row["block_size"] == 1
    )
    block32_5120_int8_b8 = next(
        row for row in comm["selected_rows"]
        if row["hidden_size"] == 5120
        and row["batch_size"] == 8
        and row["dtype"] == "int8"
        and row["block_size"] == 32
    )
    batch_speedup = min(
        row["speedup"] for row in batching["selected_rows"]
        if row["hidden_size"] == 5120
    )
    balanced_precision = next(
        row for row in precision["policy_summaries"]
        if row["policy"] == "sensitivity_balanced"
    )
    strict_precision = next(
        row for row in precision["policy_summaries"]
        if row["policy"] == "sensitivity_strict"
    )
    q3b = next(
        row for row in quality["experiments"]
        if row["experiment"] == "qwen2p5_3b_gsm8k_lora_k8"
    )
    cache_512_128 = next(
        row for row in cache["zipf_lru_simulation"]
        if row["adapter_mb"] == 512 and row["cache_slots"] == 128
    )
    cache_512_8 = next(
        row for row in cache["zipf_lru_simulation"]
        if row["adapter_mb"] == 512 and row["cache_slots"] == 8
    )

    rows = [
        {
            "policy": "no_lora",
            "latency_ms": 0.0,
            "quality_retention": 0.0,
            "privacy_exposure": 0.0,
            "bytes_factor": 0.0,
            "notes": "quality lower bound",
        },
        {
            "policy": "all_cloud_full_lora",
            "latency_ms": 0.0,
            "quality_retention": 1.0,
            "privacy_exposure": 1.0,
            "bytes_factor": 0.0,
            "notes": "quality/latency upper bound, worst privacy",
        },
        {
            "policy": "all_edge_per_layer_fp16",
            "latency_ms": layerwise_5120_fp16["estimated_per_token_remote_ms"],
            "quality_retention": 1.0,
            "privacy_exposure": 0.0,
            "bytes_factor": 1.0,
            "notes": "negative baseline",
        },
        {
            "policy": "all_edge_block_fp16",
            "latency_ms": block32_5120_fp16["estimated_per_token_remote_ms"],
            "quality_retention": 1.0,
            "privacy_exposure": 0.0,
            "bytes_factor": 1.0,
            "notes": "block-wise only",
        },
        {
            "policy": "all_edge_block_int8",
            "latency_ms": block32_5120_int8["estimated_per_token_remote_ms"],
            "quality_retention": 1.0 - 0.0209,
            "privacy_exposure": 0.0,
            "bytes_factor": 0.5,
            "notes": "fixed INT8",
        },
        {
            "policy": "quality_aware_edge8_int8",
            "latency_ms": block32_5120_int8["estimated_per_token_remote_ms"],
            "quality_retention": q3b["best_partial_retention_vs_full"],
            "privacy_exposure": 0.0,
            "bytes_factor": 0.5 * 8 / 32,
            "notes": "uses observed best partial retention on 3B GSM8K",
        },
        {
            "policy": "precision_aware_balanced",
            "latency_ms": block32_5120_fp16["estimated_per_token_remote_ms"] * (
                balanced_precision["bytes_factor_vs_fp16"]
            ),
            "quality_retention": 1.0 - balanced_precision[
                "mean_relative_delta_error"
            ],
            "privacy_exposure": 0.0,
            "bytes_factor": balanced_precision["bytes_factor_vs_fp16"],
            "notes": "sensitivity-balanced FP16/INT8/INT4",
        },
        {
            "policy": "precision_aware_strict",
            "latency_ms": block32_5120_fp16["estimated_per_token_remote_ms"] * (
                strict_precision["bytes_factor_vs_fp16"]
            ),
            "quality_retention": 1.0 - strict_precision[
                "mean_relative_delta_error"
            ],
            "privacy_exposure": 0.0,
            "bytes_factor": strict_precision["bytes_factor_vs_fp16"],
            "notes": "sensitivity-strict FP16/INT8",
        },
        {
            "policy": "batching_aware_block_int8_b8",
            "latency_ms": block32_5120_int8_b8["estimated_per_token_remote_ms"]
            / batch_speedup,
            "quality_retention": 1.0 - 0.0209,
            "privacy_exposure": 0.0,
            "bytes_factor": 0.5,
            "notes": "proxy amortizes batch=8 block latency by measured compute speedup",
        },
        {
            "policy": "cache_unaware_512mb",
            "latency_ms": block32_5120_int8["estimated_per_token_remote_ms"]
            + cache_512_8["mean_load_penalty_ms"],
            "quality_retention": 1.0 - 0.0209,
            "privacy_exposure": 0.0,
            "bytes_factor": 0.5,
            "notes": "Zipf LRU, 8 cache slots",
        },
        {
            "policy": "cache_aware_512mb",
            "latency_ms": block32_5120_int8["estimated_per_token_remote_ms"]
            + cache_512_128["mean_load_penalty_ms"],
            "quality_retention": 1.0 - 0.0209,
            "privacy_exposure": 0.0,
            "bytes_factor": 0.5,
            "notes": "Zipf LRU, 128 cache slots",
        },
    ]
    for row in rows:
        row["slo_pass_100ms"] = row["latency_ms"] <= 100.0
        row["slo_pass_250ms"] = row["latency_ms"] <= 250.0
        row["slo_pass_500ms"] = row["latency_ms"] <= 500.0
    return {
        "rows": rows,
        "caveat": (
            "This is a measured-data proxy table, not an end-to-end serving "
            "measurement. It combines measured RTT, cache, quality, precision, "
            "and batching evidence to plan the next implementation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    repo = Path(args.repo)
    result = {
        "suite": "design_point_motivation_suite",
        "precision_aware_transport": summarize_precision(
            repo / "real_activation_compression_qwen3_meow_20260625.json"),
        "quality_aware_placement": summarize_quality(repo),
        "block_and_payload_transport": summarize_communication(repo),
        "multi_lora_batching": summarize_batching(
            repo / "cublas_multi_lora_batch_jetson_20260625.jsonl"),
        "cache_aware_scheduling": summarize_cache(repo),
        "policy_pareto_proxy": summarize_policy_pareto(repo),
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": args.output,
        "sections": sorted(result),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
