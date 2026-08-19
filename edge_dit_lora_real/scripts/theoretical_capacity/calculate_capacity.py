#!/usr/bin/env python3
"""Calculate calibrated LoRA capacity, throughput, cost, and energy."""

from __future__ import annotations

import argparse
import json
import math
import statistics

from common import (
    GIB,
    MIB,
    OUTPUT_ROOT,
    ensure_layout,
    load_calibration,
    load_config,
    load_inventory,
    percentile,
    safe_floor,
    value,
    write_json,
)


def network_time(byte_count: float, gbps: float, rpc_count: int, rtt_ms: float) -> float:
    return byte_count * 8 / (gbps * 1e9) + rpc_count * rtt_ms / 1000


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "p95": percentile(values, 95),
        "max": max(values),
    }


def _capacities(pool_bytes: float, sizes: dict[str, float], scale: int = 1) -> dict:
    return {name: safe_floor(pool_bytes, size) * scale for name, size in sizes.items()}


def _mode(name: str, latency_s: float, throughput: float, duration_s: float, source: str) -> dict:
    completed = math.floor(duration_s * throughput)
    return {
        "name": name,
        "p50_s": value(latency_s, "s", source, "latency lower bound", {}),
        "p95_s": value(latency_s, "s", source, "no queueing sensitivity", {}),
        "throughput_req_s": value(throughput, "request/s", source, "stage bottleneck", {}),
        "completed_600s": value(
            completed, "request", source, "floor(duration * throughput)", {}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    ensure_layout()
    cfg = load_config()
    inventory = load_inventory()
    calibration = load_calibration()
    edge_measurements_path = OUTPUT_ROOT / "edge_lora_measurements.json"
    edge_measurements = (
        json.loads(edge_measurements_path.read_text(encoding="utf-8"))
        if edge_measurements_path.is_file()
        else {}
    )
    measured_by_name = {
        row["name"]: row for row in calibration.get("adapter_load", [])
    }
    for entry in inventory:
        measured = measured_by_name.get(entry["name"], {})
        entry["measured_resident_bytes"] = measured.get(
            "resident_bytes", entry["tensor_bytes_bf16"]
        )
        entry["resident_source"] = measured.get("source", "estimated")
    sizes = _stats([entry["measured_resident_bytes"] for entry in inventory])
    hw = cfg["hardware"]
    assumptions = cfg["assumptions"]
    cloud_total = hw["cloud_gpu_memory_gib"] * GIB
    cloud_safe = cloud_total * (1 - hw["safety_margin_fraction"])
    base_runtime = 16 * GIB
    request_increment = 2 * GIB
    memory_source = "estimated"
    memory_path = OUTPUT_ROOT / "memory_measurements.json"
    if memory_path.is_file():
        memory = json.loads(memory_path.read_text(encoding="utf-8"))
        base = memory.get("base_pipeline", {})
        if base:
            base_runtime = base["base_runtime_allocated_bytes"]
            request_increment = base.get("resolutions", {}).get("1024", {}).get(
                "activation_reserve_allocated_bytes", request_increment
            )
            memory_source = base.get("source", "measured")
    else:
        write_json(
            memory_path,
            {
                "base_pipeline": {
                    "base_runtime_allocated_bytes": base_runtime,
                    "resolutions": {
                        "1024": {
                            "activation_reserve_allocated_bytes": request_increment,
                            "source": "estimated",
                        }
                    },
                    "source": "estimated",
                    "note": "Fresh full-pipeline memory calibration not yet available.",
                },
                "adapter_measurements": calibration.get("adapter_load", []),
                "source": "mixed",
            },
        )
    cloud_pool = max(0, cloud_safe - base_runtime - request_increment)
    cloud_single_request_slots = safe_floor(
        cloud_safe - base_runtime,
        request_increment + sizes["median"],
    )
    cloud_cluster_request_slots = cloud_single_request_slots * hw["cloud_gpu_count"]
    cloud_candidate_c_max = max(
        candidate
        for candidate in (4, 8, 16, 32, 64)
        if candidate <= cloud_cluster_request_slots
    )
    edge_total = hw["edge_memory_gib"] * GIB
    edge_common_reserve = (
        hw["edge_system_reserve_gib"] + hw["edge_page_cache_reserve_gib"]
    ) * GIB
    edge_runtime_bytes = assumptions["edge_lora_runtime_gib"] * GIB
    edge_runtime_source = "assumed"
    observed_edge_lora_resident_bytes = [
        row.get("allocated_delta_bytes", 0)
        for row in edge_measurements.get("results", [])
        if row.get("source") == "measured"
    ]
    edge_adapter_pool = max(0, edge_total - edge_common_reserve - edge_runtime_bytes)
    edge_full_pool = max(
        0,
        edge_total
        - edge_common_reserve
        - assumptions["edge_full_model_plus_activation_gib"] * GIB,
    )
    capacity = {
        "rtx5090_single": {
            "pool_bytes": cloud_pool,
            "capacities": _capacities(cloud_pool, sizes),
            "source": memory_source,
        },
        "rtx5090_cluster_replicated": {
            "pool_bytes_per_gpu": cloud_pool,
            "capacities": _capacities(cloud_pool, sizes),
            "source": memory_source,
            "note": "Four independent replicas do not multiply distinct LoRA capacity.",
        },
        "rtx5090_cluster_sharded": {
            "pool_bytes_per_gpu": cloud_pool,
            "capacities": _capacities(cloud_pool, sizes, hw["cloud_gpu_count"]),
            "source": memory_source,
        },
        "jetson_adapter_only": {
            "pool_bytes": edge_adapter_pool,
            "capacities": _capacities(edge_adapter_pool, sizes),
            "source": edge_runtime_source,
            "edge_lora_runtime_bytes": edge_runtime_bytes,
            "observed_lora_resident_bytes": observed_edge_lora_resident_bytes,
            "note": (
                "The 2 GiB runtime reserve is an assumption. Measured adapter "
                "residency is used as the capacity denominator, not as runtime."
            ),
        },
        "jetson_full_model": {
            "pool_bytes": edge_full_pool,
            "capacities": _capacities(edge_full_pool, sizes),
            "source": "estimated",
        },
    }
    trace = calibration["remote_lora_trace"]
    net = cfg["network"]
    cloud = calibration["cloud_request"]
    pure_throughput = hw["cloud_gpu_count"] / cloud["full_request_s"]
    pure = _mode(
        "pure_cloud",
        cloud["full_request_s"],
        pure_throughput,
        cfg["workload"]["duration_s"],
        "existing_summary",
    )
    pure["c_max"] = value(
        cloud_candidate_c_max,
        "concurrent requests",
        "estimated",
        "largest fixed cluster candidate not exceeding C_memory",
        {
            "c_memory_cluster": cloud_cluster_request_slots,
            "candidates": [4, 8, 16, 32, 64],
            "note": "No fresh multi-request P95 scan was run in this pass.",
        },
    )
    edge_lora_s = max(cloud["lora_apply_s"], 0.001)
    offload = {"pure_cloud": pure}
    communication = {}
    for key, bytes_key, rpc_key in [
        ("hybrid_remote_lora_naive", "naive_bytes", "naive_rpc_count"),
        ("hybrid_remote_lora_fused", "fused_bytes", "fused_rpc_count"),
    ]:
        byte_count = trace[bytes_key]
        rpc_count = trace[rpc_key]
        planned_s = network_time(
            byte_count,
            net["planned_effective_gbps"],
            rpc_count,
            net["planned_rtt_ms"],
        )
        measured_s = byte_count * 8 / (
            net["measured_host_edge_goodput_mbps"] * 1e6
        ) + rpc_count * net["planned_rtt_ms"] / 1000
        network_limit = net["planned_effective_gbps"] * 1e9 / (8 * byte_count)
        throughput = min(
            hw["cloud_gpu_count"] / cloud["base_dit_compute_s"],
            1 / edge_lora_s,
            network_limit,
        )
        latency = cloud["base_dit_compute_s"] + edge_lora_s + planned_s
        offload[key] = _mode(
            key, latency, throughput, cfg["workload"]["duration_s"], "estimated"
        )
        offload[key]["c_max"] = value(
            0,
            "concurrent requests meeting P95<=60s",
            "estimated",
            "remote lower-bound P95 already exceeds SLO at C=1",
            {"p95_lower_bound_s": latency},
        )
        communication[key] = {
            "bytes_per_request": byte_count,
            "gib_per_request": byte_count / GIB,
            "rpc_count": rpc_count,
            "planned_serialization_and_rtt_s": planned_s,
            "measured_link_serialization_and_rtt_s": measured_s,
            "planned_network_limit_req_s": network_limit,
            "source": trace.get("source", "existing_summary"),
        }
    whole_bytes = assumptions["whole_request_input_bytes"] + assumptions[
        "whole_request_output_bytes"
    ]
    whole_io = network_time(
        whole_bytes,
        net["planned_effective_gbps"],
        1,
        net["planned_rtt_ms"],
    )
    edge_full_s = cfg["workload"]["selected_edge_full_request_s"]
    whole_throughput = pure_throughput + 1 / (edge_full_s + whole_io)
    whole_latency = edge_full_s + whole_io
    offload["hybrid_whole_request_routing"] = _mode(
        "hybrid_whole_request_routing",
        whole_latency,
        whole_throughput,
        cfg["workload"]["duration_s"],
        "estimated",
    )
    offload["hybrid_whole_request_routing"]["c_max"] = value(
        None,
        "concurrent requests",
        "blocked",
        "Jetson full-model runtime has not been measured",
        {},
    )
    offload["hybrid_whole_request_routing"]["edge_full_model_validation"] = "blocked"
    communication["hybrid_whole_request_routing"] = {
        "bytes_per_request": whole_bytes,
        "planned_io_s": whole_io,
        "source": "assumed",
    }
    count = cfg["workload"]["request_count"]
    power = calibration["power"]
    prices = cfg["cost"]
    accounting = {}
    for key, mode in offload.items():
        latency_s = mode["p50_s"]["value"]
        if key == "pure_cloud":
            active_s = count * cloud["full_request_s"]
            occupied_s = active_s
            edge_s = 0
        elif key.startswith("hybrid_remote"):
            active_s = count * cloud["base_dit_compute_s"]
            occupied_s = count * latency_s
            edge_s = count * edge_lora_s
        else:
            cloud_service = cloud["full_request_s"]
            best = min(
                range(count + 1),
                key=lambda edge_count: max(
                    math.ceil((count - edge_count) / hw["cloud_gpu_count"])
                    * cloud_service,
                    edge_count * (edge_full_s + whole_io),
                ),
            )
            edge_s = best * (edge_full_s + whole_io)
            cloud_count = count - best
            active_s = cloud_count * cloud_service
            occupied_s = active_s
            mode["ten_request_edge_assignment"] = best
        active_h = active_s / 3600
        occupied_h = occupied_s / 3600
        edge_h = edge_s / 3600
        fixed_h = hw["cloud_gpu_count"] * cfg["workload"]["duration_s"] / 3600
        energy = (
            occupied_h * power["cloud_gpu_w"] / 1000 * power["cloud_pue"]
            + edge_h * power["edge_w"] / 1000
        )
        rental_serverless = occupied_h * prices["cloud_yuan_per_gpu_hour"] + (
            edge_h * prices["edge_yuan_per_device_hour"]
        )
        rental_fixed = fixed_h * prices["cloud_yuan_per_gpu_hour"] + (
            edge_h * prices["edge_yuan_per_device_hour"]
        )
        accounting[key] = {
            "active_gpu_hour": active_h,
            "occupied_gpu_hour": occupied_h,
            "billable_gpu_hour_serverless": occupied_h,
            "billable_gpu_hour_fixed_window": fixed_h,
            "edge_device_hour": edge_h,
            "energy_upper_bound_kwh": energy,
            "rental_serverless_yuan": rental_serverless,
            "rental_fixed_window_yuan": rental_fixed,
            "electricity_yuan": energy * prices["electricity_yuan_per_kwh"],
            "source": "estimated",
        }
    assumptions_payload = {
        "config": cfg,
        "base_runtime_bytes": value(
            base_runtime, "byte", memory_source, "measured or 16 GiB fallback", {}
        ),
        "request_peak_increment_bytes": value(
            request_increment, "byte", memory_source, "1024 peak increment", {}
        ),
        "warnings": [
            "Only two unique local real LoRAs exist; larger catalogs are size simulations.",
            "Jetson full-model execution and synchronized power sampling are blocked.",
        ],
    }
    vram = {
        "cloud_single_gpu": {
            "total_bytes": cloud_total,
            "base_runtime_bytes": base_runtime,
            "request_activation_bytes": request_increment,
            "safety_reserve_bytes": cloud_total * hw["safety_margin_fraction"],
            "lora_pool_bytes": cloud_pool,
            "source": memory_source,
        },
        "jetson_adapter_only": {
            "total_bytes": edge_total,
            "system_and_page_cache_reserve_bytes": edge_common_reserve,
            "runtime_bytes": edge_runtime_bytes,
            "lora_pool_bytes": edge_adapter_pool,
            "source": edge_runtime_source,
        },
    }
    write_json(OUTPUT_ROOT / "assumptions.json", assumptions_payload)
    write_json(OUTPUT_ROOT / "vram_breakdown.json", vram)
    write_json(OUTPUT_ROOT / "lora_cache_capacity.json", capacity)
    write_json(OUTPUT_ROOT / "offload_communication.json", communication)
    write_json(OUTPUT_ROOT / "throughput_600s.json", offload)
    write_json(OUTPUT_ROOT / "cost_energy_10_requests.json", accounting)
    write_json(
        OUTPUT_ROOT / "core_results.json",
        {
            "inventory": inventory,
            "lora_size_statistics_bytes": sizes,
            "capacity": capacity,
            "vram": vram,
            "offload": offload,
            "communication": communication,
            "accounting": accounting,
        },
    )
    print(json.dumps({"sizes": sizes, "capacity": capacity}, indent=2))


if __name__ == "__main__":
    main()
