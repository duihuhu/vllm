#!/usr/bin/env python3
"""Placement/Pareto simulator using measured motivation benchmark data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: str) -> object:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_roundtrip_ms(comm: list[dict], hidden: int, dtype: str) -> float:
    row = next(
        r for r in comm
        if r["hidden_size"] == hidden
        and r["dtype"] == dtype
        and r["remote_layers"] == 1
    )
    return float(row["mean_roundtrip_ms"])


def block_roundtrip_ms(blockwise_comm: list[dict], hidden: int, dtype: str,
                       remote_layers: int, block_size: int) -> float | None:
    rows = [
        r for r in blockwise_comm
        if r["hidden_size"] == hidden
        and r["dtype"] == dtype
        and r["remote_layers"] == remote_layers
        and r["block_size"] == block_size
    ]
    if not rows:
        return None
    return float(rows[0]["estimated_per_token_remote_ms"])


def get_compute_ms(compute: list[dict], hidden: int, rank: int, batch: int) -> float:
    candidates = [
        r for r in compute
        if r["hidden_size"] == hidden and r["rank"] == rank and r["batch"] == batch
    ]
    if not candidates:
        return 0.03
    return float(candidates[0]["mean_ms"])


def compression_error(compression: list[dict], hidden: int, rank: int,
                      method: str) -> float:
    rows = [
        r for r in compression
        if r["hidden_size"] == hidden
        and r["rank"] == rank
        and r["method"] == method
    ]
    return float(rows[0]["relative_delta_error"]) if rows else 0.0


def cache_p95_ms(cache_files: list[str]) -> dict[int, float]:
    out = {}
    for path in cache_files:
        data = load_json(path)
        out[int(data["adapter_mb"])] = float(data["p95_load_ms"])
    return out


def simulate(args: argparse.Namespace) -> list[dict]:
    comm = load_json(args.comm)
    blockwise_comm = load_json(args.blockwise_comm) if args.blockwise_comm else []
    compute = load_json(args.compute)
    compression = load_json(args.compression)
    cache = cache_p95_ms(args.cache)

    roundtrip = get_roundtrip_ms(comm, args.hidden_size, args.dtype)
    compute_ms = get_compute_ms(compute, args.hidden_size, args.rank, args.batch)
    comp_err = compression_error(compression, args.hidden_size, args.rank,
                                 args.compression_method)
    adapter_load_ms = cache.get(args.adapter_mb, max(cache.values()))

    # Proxy model:
    # - Quality contribution follows a skewed cumulative profile measured by
    #   synthetic layer proxy: top 8/32 layers retain about 0.62 quality.
    # - Privacy exposure is fraction of LoRA layers/weights uploaded to cloud.
    # - Latency is per-token additional latency from remote LoRA calls plus
    #   one-time cold cache cost when applicable.
    quality_by_remote = {
        0: 0.0,
        1: 0.12,
        2: 0.23,
        4: 0.39,
        8: 0.62,
        16: 0.86,
        32: 1.0,
    }

    strategies = []

    def add(name: str, remote_layers: int, cloud_layers: int,
            compressed: bool, cold_cache: bool,
            block_size: int | None = None) -> None:
        edge_retained = quality_by_remote.get(
            remote_layers, remote_layers / args.layers)
        if cloud_layers + remote_layers >= args.layers:
            cloud_retained = max(0.0, 1.0 - edge_retained)
        elif cloud_layers == args.layers:
            cloud_retained = 1.0
        else:
            cloud_retained = 0.0

        edge_quality = edge_retained
        if compressed and remote_layers > 0:
            edge_quality = max(0.0, edge_quality * (1.0 - comp_err))
        quality = min(1.0, cloud_retained + edge_quality)
        block_latency_ms = None
        if block_size is not None and remote_layers > 0:
            block_latency_ms = block_roundtrip_ms(
                blockwise_comm, args.hidden_size, args.dtype, remote_layers,
                block_size)
        if block_latency_ms is None:
            latency_ms = remote_layers * (roundtrip + compute_ms)
        else:
            latency_ms = block_latency_ms + remote_layers * compute_ms
        if cold_cache and remote_layers > 0:
            latency_ms += adapter_load_ms
        privacy_exposure = cloud_layers / args.layers
        strategies.append({
            "strategy": name,
            "hidden_size": args.hidden_size,
            "rank": args.rank,
            "dtype": args.dtype,
            "compression_method": args.compression_method if compressed else "none",
            "remote_layers": remote_layers,
            "block_size": block_size or 1,
            "cloud_layers": cloud_layers,
            "cold_cache": cold_cache,
            "roundtrip_ms": roundtrip,
            "compute_ms": compute_ms,
            "cache_p95_ms": adapter_load_ms if cold_cache else 0.0,
            "extra_latency_ms_per_token_proxy": latency_ms,
            "quality_proxy": quality,
            "privacy_exposure_proxy": privacy_exposure,
            "slo_violation_proxy": latency_ms > args.tpot_budget_ms,
        })

    add("no_lora", remote_layers=0, cloud_layers=0, compressed=False,
        cold_cache=False)
    add("all_cloud", remote_layers=0, cloud_layers=args.layers,
        compressed=False, cold_cache=False)
    add("all_edge_full_remote_hot", remote_layers=args.layers, cloud_layers=0,
        compressed=False, cold_cache=False)
    add("all_edge_full_remote_cold", remote_layers=args.layers, cloud_layers=0,
        compressed=False, cold_cache=True)
    add("selective_edge_top4", remote_layers=4, cloud_layers=0,
        compressed=True, cold_cache=False)
    add("selective_edge_top8", remote_layers=8, cloud_layers=0,
        compressed=True, cold_cache=False)
    add("hybrid_cloud24_edge8", remote_layers=8, cloud_layers=24,
        compressed=True, cold_cache=False)
    add("hybrid_cloud16_edge16", remote_layers=16, cloud_layers=16,
        compressed=True, cold_cache=False)

    if blockwise_comm:
        add("all_edge_block32_hot", remote_layers=args.layers, cloud_layers=0,
            compressed=False, cold_cache=False, block_size=args.layers)
        add("all_edge_block32_cold", remote_layers=args.layers, cloud_layers=0,
            compressed=False, cold_cache=True, block_size=args.layers)
        add("hybrid_cloud24_edge8_block8", remote_layers=8, cloud_layers=24,
            compressed=True, cold_cache=False, block_size=8)
        add("hybrid_cloud16_edge16_block16", remote_layers=16, cloud_layers=16,
            compressed=True, cold_cache=False, block_size=16)

    return strategies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comm", required=True)
    parser.add_argument("--blockwise-comm")
    parser.add_argument("--compute", required=True)
    parser.add_argument("--compression", required=True)
    parser.add_argument("--cache", nargs="+", required=True)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--dtype", default="int8")
    parser.add_argument("--compression-method", default="int8")
    parser.add_argument("--adapter-mb", type=int, default=16)
    parser.add_argument("--tpot-budget-ms", type=float, default=100.0)
    parser.add_argument("--output")
    args = parser.parse_args()

    rows = simulate(args)
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
