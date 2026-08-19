#!/usr/bin/env python3
"""Run repeatable Poisson/Zipf/LRU logical-LoRA cache simulations."""

from __future__ import annotations

import argparse
import json

from common import OUTPUT_ROOT, load_calibration, load_config, simulate_lru, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = load_config()
    core = json.loads((OUTPUT_ROOT / "core_results.json").read_text())
    calibration = load_calibration()
    sizes = [row["measured_resident_bytes"] for row in core["inventory"]]
    load_seconds = [
        row["cpu_to_gpu_ms_mean"] / 1000 for row in calibration["adapter_load"]
    ]
    slots = {
        "pure_cloud_single": core["capacity"]["rtx5090_single"]["capacities"][
            "median"
        ],
        "cluster_replicated": core["capacity"]["rtx5090_cluster_replicated"][
            "capacities"
        ]["median"],
        "cluster_sharded": core["capacity"]["rtx5090_cluster_sharded"][
            "capacities"
        ]["median"],
        "jetson_adapter_only": core["capacity"]["jetson_adapter_only"][
            "capacities"
        ]["median"],
    }
    results = {}
    trace_written = False
    trace_path = OUTPUT_ROOT / "cache_workload_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as handle:
        for catalog_size in config["workload"]["cache_catalog_sizes"]:
            catalog_results = {}
            for mode, cache_slots in slots.items():
                result = simulate_lru(
                    catalog_size=catalog_size,
                    cache_slots=cache_slots,
                    sizes=sizes,
                    load_seconds=load_seconds,
                    duration_s=config["workload"]["duration_s"],
                    arrival_rate=config["workload"]["arrival_rate"],
                    alpha=config["workload"]["zipf_alpha"],
                    seed=args.seed,
                )
                trace = result.pop("trace")
                catalog_results[mode] = result
                if catalog_size == 30 and mode == "pure_cloud_single":
                    for item in trace:
                        item["logical_catalog_size"] = 30
                        item["source"] = "size-trace simulation from two real LoRAs"
                        handle.write(json.dumps(item) + "\n")
                    trace_written = True
            results[str(catalog_size)] = catalog_results
    payload = {
        "logical_lora_count_note": (
            "Catalog IDs are logical; sizes sample the two real LoRAs with replacement."
        ),
        "cache_policy": "LRU",
        "arrival_process": "Poisson",
        "popularity": "Zipf(alpha=1.1)",
        "trace_written": trace_written,
        "capacity_slots": slots,
        "catalog_results": results,
        "source": "estimated",
    }
    write_json(OUTPUT_ROOT / "cache_benefit.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
