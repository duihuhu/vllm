#!/usr/bin/env python3
"""Quantify what cloud VRAM released by two real LoRAs can buy."""

from __future__ import annotations

import argparse
import json
import math
from common import GIB, MIB, OUTPUT_ROOT, load_config, safe_floor, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config = load_config()
    core = json.loads((OUTPUT_ROOT / "core_results.json").read_text())
    memory = json.loads((OUTPUT_ROOT / "memory_measurements.json").read_text())
    inventory = core["inventory"]
    gross = sum(row["measured_resident_bytes"] for row in inventory)
    metadata = config["assumptions"]["remote_metadata_mib"] * MIB
    scheduler = config["assumptions"]["remote_scheduler_state_mib"] * MIB
    fused = core["communication"]["hybrid_remote_lora_fused"]
    retained_buffers = 2 * 30 * MIB
    net = max(0, gross - metadata - scheduler - retained_buffers)
    median_size = core["lora_size_statistics_bytes"]["median"]
    request_peak = memory["base_pipeline"]["resolutions"]["1024"][
        "activation_reserve_allocated_bytes"
    ]
    cache_extra = safe_floor(net, median_size)
    request_extra = safe_floor(net, request_peak)
    median_loras_for_one_request = math.ceil(
        (request_peak + metadata + scheduler + retained_buffers) / median_size
    )
    payload = {
        "scope": "the two unique real LoRAs observed locally",
        "gross_freed_bytes": gross,
        "metadata_bytes": metadata,
        "scheduler_state_bytes": scheduler,
        "retained_send_recv_buffers_bytes": retained_buffers,
        "net_freed_bytes": net,
        "net_freed_gib": net / GIB,
        "communication_reference_bytes_per_request": fused["bytes_per_request"],
        "median_loras_to_free_one_1024_request_slot": median_loras_for_one_request,
        "allocations": {
            "cache_first": {
                "budget_bytes": net,
                "extra_median_lora_slots": cache_extra,
                "source": "estimated",
            },
            "concurrency_first": {
                "budget_bytes": net,
                "extra_1024_request_slots": request_extra,
                "source": "estimated",
            },
            "balanced_50_50": {
                "cache_budget_bytes": net / 2,
                "request_budget_bytes": net / 2,
                "extra_median_lora_slots": safe_floor(net / 2, median_size),
                "extra_1024_request_slots": safe_floor(net / 2, request_peak),
                "source": "estimated",
            },
            "quality_first": {
                "net_budget_gib": net / GIB,
                "newly_feasible_configurations": [],
                "source": "inconclusive",
                "note": "No measured multi-resolution activation-memory curve yet.",
            },
        },
        "full_model_replica_possible": net >= core["vram"]["cloud_single_gpu"][
            "base_runtime_bytes"
        ],
        "source": "mixed",
        "conclusion": (
            "Two-LoRA offload adds cache space but not one complete 1024 request slot."
            if request_extra == 0
            else "The observed LoRA set crosses one request-slot boundary."
        ),
    }
    hypotheses = [
        {
            "id": "H1",
            "hypothesis": "LoRA offload creates an extra request slot.",
            "mechanism": "Net released VRAM exceeds one request peak increment.",
            "required_condition": "net_freed >= request_peak_increment",
            "metric": "extra_1024_request_slots",
            "decision_threshold": 1,
            "decision": "supported" if request_extra >= 1 else "refuted",
            "evidence": request_extra,
            "explanation": payload["conclusion"],
        },
        {
            "id": "H2",
            "hypothesis": "A larger cache gives sustained hit-rate gains.",
            "mechanism": "Working set exceeds the pure-cloud cache.",
            "required_condition": "catalog_size > pure_cloud_cache_slots",
            "metric": "cache_hit_rate",
            "decision_threshold": "positive only above capacity boundary",
            "decision": "inconclusive",
            "evidence": "decided by cache_benefit.json",
            "explanation": "Catalog sensitivity is evaluated separately.",
        },
        {
            "id": "H3",
            "hypothesis": "Released VRAM unlocks higher resolution or batch.",
            "mechanism": "Net release crosses a measured memory threshold.",
            "required_condition": "measured multi-resolution memory curve",
            "metric": "newly_feasible_configurations",
            "decision_threshold": 1,
            "decision": "inconclusive",
            "evidence": [],
            "explanation": "Fresh full-pipeline memory calibration is required.",
        },
        {
            "id": "H4",
            "hypothesis": "Remote-LoRA lowers end-to-end latency.",
            "mechanism": "Edge compute plus communication is cheaper than cloud work saved.",
            "required_condition": "hybrid p95 < pure-cloud p95",
            "metric": "p95_latency_s",
            "decision_threshold": 0,
            "decision": "refuted",
            "evidence": core["offload"]["hybrid_remote_lora_fused"]["p95_s"],
            "explanation": "Fused planned-link lower bound already exceeds 60 seconds.",
        },
        {
            "id": "H5",
            "hypothesis": "Whole-request routing increases 600-second completions.",
            "mechanism": "Jetson completes at least one independent request.",
            "required_condition": "validated edge full-model service",
            "metric": "completed_600s",
            "decision_threshold": 1,
            "decision": "inconclusive",
            "evidence": core["offload"]["hybrid_whole_request_routing"],
            "explanation": "Sensitivity is positive, but Jetson full-model runtime is blocked.",
        },
        {
            "id": "H6",
            "hypothesis": "Fixed-window cloud GPU-hour falls after offload.",
            "mechanism": "Fewer billable GPU seconds in a fixed reservation.",
            "required_condition": "not possible under fixed 4-GPU, 600-second window",
            "metric": "billable_gpu_hour_fixed_window",
            "decision_threshold": 0.666667,
            "decision": "refuted",
            "evidence": 4 * 600 / 3600,
            "explanation": "All modes retain 0.666667 billable GPU-hour.",
        },
        {
            "id": "H7",
            "hypothesis": "Remote-LoRA reduces energy per request.",
            "mechanism": "Avoided cloud kernels exceed network-wait and edge energy.",
            "required_condition": "mode kWh and J/request below pure cloud",
            "metric": "energy_upper_bound_kwh",
            "decision_threshold": 0,
            "decision": "refuted",
            "evidence": core["accounting"]["hybrid_remote_lora_fused"],
            "explanation": "Synchronous communication keeps cloud context occupied much longer.",
        },
    ]
    write_json(OUTPUT_ROOT / "vram_value_allocation.json", payload)
    write_json(OUTPUT_ROOT / "benefit_hypotheses.json", {"hypotheses": hypotheses})
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
