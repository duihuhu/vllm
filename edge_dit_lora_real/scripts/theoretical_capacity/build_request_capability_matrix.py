#!/usr/bin/env python3
"""Build a deployment-mode request capability matrix."""

from __future__ import annotations

import argparse
import json

from common import GIB, OUTPUT_ROOT, load_config, read_json, write_csv, write_json


def _slo(latency: float) -> str:
    if latency <= 10:
        return "interactive"
    if latency <= 30:
        return "standard_online"
    if latency <= 60:
        return "offline_batch"
    return "unserviceable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config = load_config()
    core = json.loads((OUTPUT_ROOT / "core_results.json").read_text())
    memory = read_json(OUTPUT_ROOT / "memory_measurements.json")
    total = config["hardware"]["cloud_gpu_memory_gib"]
    safe = total * (1 - config["hardware"]["safety_margin_fraction"])
    base_gib = core["vram"]["cloud_single_gpu"]["base_runtime_bytes"] / GIB
    modes = {
        "pure_cloud": core["offload"]["pure_cloud"]["p95_s"]["value"],
        "hybrid_remote_lora_naive": core["offload"][
            "hybrid_remote_lora_naive"
        ]["p95_s"]["value"],
        "hybrid_remote_lora_fused": core["offload"][
            "hybrid_remote_lora_fused"
        ]["p95_s"]["value"],
        "hybrid_whole_request_routing": core["offload"][
            "hybrid_whole_request_routing"
        ]["p95_s"]["value"],
    }
    rows = []
    for mode, anchor_latency in modes.items():
        for resolution in (512, 768, 1024, 1536):
            pixel_ratio = (resolution / 1024) ** 2
            resolution_measurement = memory.get("base_pipeline", {}).get(
                "resolutions", {}
            ).get(str(resolution), {})
            for batch in (1, 2, 4):
                measured = resolution_measurement.get("batch_results", {}).get(
                    str(batch), {}
                )
                measured_success = measured.get("status") == "measured_success"
                measured_oom = measured.get("status") == "oom"
                if measured_success:
                    activation_gib = (
                        measured["activation_reserve_allocated_bytes"] / GIB
                    )
                    memory_required = base_gib + activation_gib
                    latency = measured["elapsed_ms_median"] / 1000
                    evidence = "measured_cuda_memory_and_latency"
                else:
                    activation_gib = 2 * (
                        0.35 * pixel_ratio + 0.65 * pixel_ratio**1.35
                    )
                    memory_required = base_gib + batch * activation_gib
                    latency = anchor_latency * pixel_ratio**0.85 * batch
                    evidence = "estimated_extrapolation"
                for lora_state, distinct in [
                    ("none", 0),
                    ("warm", 1),
                    ("cold", 1),
                    ("multiple", 2),
                ]:
                    status = "supported"
                    limiting = "none"
                    notes = "Measured CUDA calibration when available; otherwise extrapolated."
                    if measured_oom:
                        status = "memory-limited"
                        limiting = "cloud_vram"
                        notes = "Measured CUDA OutOfMemoryError at this resolution/batch."
                    if lora_state == "multiple":
                        status = "framework-unsupported"
                        limiting = "framework"
                        notes = "Native stacked multi-LoRA support was not validated."
                    elif memory_required > safe:
                        status = "memory-limited"
                        limiting = "cloud_vram"
                    elif mode.startswith("hybrid_remote"):
                        status = "network-limited"
                        limiting = "activation_residual_network"
                    elif mode == "hybrid_whole_request_routing":
                        status = "framework-unsupported"
                        limiting = "edge_full_model_unvalidated"
                    elif latency > 60:
                        status = "SLO-failed"
                        limiting = "compute_or_queueing"
                    rows.append(
                        {
                            "deployment_mode": mode,
                            "request_type": "z-image-generation",
                            "resolution": resolution,
                            "batch_size": batch,
                            "lora_state": lora_state,
                            "number_of_distinct_loras": distinct,
                            "memory_required_gib": round(memory_required, 4),
                            "memory_available_gib": round(safe, 4),
                            "predicted_or_measured_latency_s": round(latency, 4),
                            "slo_class": _slo(latency),
                            "status": status,
                            "limiting_resource": limiting,
                            "evidence_source": evidence,
                            "notes": notes,
                        }
                    )
    write_csv(OUTPUT_ROOT / "request_capability_matrix.csv", rows)
    summary = {
        "row_count": len(rows),
        "supported_count": sum(row["status"] == "supported" for row in rows),
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "source": "estimated",
        "warning": "1536 remains extrapolated; 512/768/1024 batch 1/2/4 use fresh CUDA calibration.",
    }
    write_json(OUTPUT_ROOT / "request_capability_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
