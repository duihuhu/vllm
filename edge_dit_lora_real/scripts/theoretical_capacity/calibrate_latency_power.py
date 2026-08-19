#!/usr/bin/env python3
"""Normalize existing real measurements into one calibration snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import LEGACY_RESULT_ROOT, OUTPUT_ROOT, load_config, percentile, write_json


def _read(name: str) -> dict:
    candidates = [OUTPUT_ROOT.parent / name, LEGACY_RESULT_ROOT / name]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _read_output(name: str) -> dict:
    path = OUTPUT_ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _resolution_row(summary: dict, resolution: int) -> dict:
    for row in summary.get("resolutions", []):
        if row.get("height") == resolution and row.get("width") == resolution:
            return row
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()
    config = load_config()
    loads = _read("adapter_load_measurements.json").get("rows", [])
    exp2 = _read("experiment2_measured_breakdown.json")
    exp2_stats = _read("experiment2_summary.json")
    exp3 = _read("experiment3_summary.json")
    final = _read("final_real_measurements.json")
    memory = _read_output("memory_measurements.json")
    row = _resolution_row(exp3, args.resolution)
    breakdown = row.get("request_breakdown", {})
    warm = exp2.get("measured_breakdown", {}).get("warm_lora", {})
    warm_summary = exp2_stats.get("summary", {}).get("warm_lora", {})
    rpc = final.get("single_real_rpc", {})
    edge_profile = rpc.get("edge_profile", {})
    measured_adapter_by_name = {}
    for item in memory.get("adapter_measurements", []):
        path_name = Path(item.get("path", "")).parent.name
        measured_adapter_by_name[path_name] = item
    adapter_load = []
    for item in loads:
        name = item.get("source_adapter")
        measured = measured_adapter_by_name.get(name, {})
        adapter_load.append(
            {
                "name": name,
                "resident_bytes": measured.get(
                    "measured_resident_bytes", item.get("hbm_bytes")
                ),
                "file_to_cpu_ms_mean": measured.get(
                    "file_to_cpu_ms", item.get("load_ms", {}).get("mean")
                ),
                "cpu_to_gpu_ms_mean": measured.get(
                    "cpu_to_gpu_ms", item.get("cpu_to_gpu_ms", {}).get("mean")
                ),
                "source": "measured" if measured else "existing_summary",
            }
        )
    exp3_source = "measured" if exp3.get("run_id") else "existing_summary"
    payload = {
        "schema_version": "1.0",
        "cloud_request": {
            "resolution": args.resolution,
            "full_request_s": warm.get("request_total_jct_ms_mean", 3066.288) / 1000,
            "base_dit_compute_s": breakdown.get("base_dit_compute_ms", 2692.189) / 1000,
            "lora_apply_s": warm_summary.get("lora_compute", {}).get(
                "mean_ms", 372.289
            )
            / 1000,
            "lora_apply_p95_s": warm_summary.get("lora_compute", {}).get(
                "p95_ms", 393.834
            )
            / 1000,
            "full_request_p95_s": warm_summary.get("total_jct", {}).get(
                "p95_ms", warm.get("request_total_jct_ms_mean", 3066.288)
            )
            / 1000,
            "breakdown_ms": breakdown,
            "source": "existing_summary" if not row else exp3_source,
        },
        "adapter_load": adapter_load,
        "remote_lora_trace": {
            "naive_bytes": row.get("naive", {}).get("total_bytes", 173479034880),
            "naive_rpc_count": row.get("naive", {}).get("message_count", 2142),
            "fused_bytes": row.get("deduplicated", {}).get(
                "total_bytes", 146087608320
            ),
            "fused_rpc_count": row.get("deduplicated", {}).get(
                "message_count", 306
            ),
            "actual_nfe": row.get("request_breakdown_raw", {})
            .get("stage_counts", {})
            .get("transformer_calls", config["model"]["steps"]),
            "hook_row_count": len(row.get("rows", [])),
            "source": exp3_source,
        },
        "single_real_edge_rpc": {
            "framed_bytes": rpc.get("tx_total_frame_bytes", 0)
            + rpc.get("rx_total_frame_bytes", 0),
            "end_to_end_s": rpc.get("total_elapsed_ms", 0) / 1000,
            "edge_gemm_ms": edge_profile.get("edge_gemm_ms"),
            "source": "measured",
            "scope": "one module residual RPC, not one full Z-Image request",
        },
        "network": {
            "planned_effective_gbps": config["network"]["planned_effective_gbps"],
            "planned_rtt_ms": config["network"]["planned_rtt_ms"],
            "measured_host_edge_goodput_mbps": config["network"][
                "measured_host_edge_goodput_mbps"
            ],
            "measured_container_edge_goodput_mbps": config["network"][
                "measured_container_edge_goodput_mbps"
            ],
            "source": "measured",
        },
        "power": {
            "cloud_gpu_w": config["hardware"]["cloud_gpu_power_w"],
            "edge_w": config["hardware"]["edge_power_w"],
            "cloud_pue": config["cost"]["cloud_pue"],
            "source": "estimated",
            "note": "Synchronized NVML/tegrastats integration is blocked; upper bounds only.",
        },
        "edge_full_request_sensitivity": config["workload"][
            "edge_full_request_s_sensitivity"
        ],
        "edge_full_model_source": "blocked",
        "memory_calibration": memory.get("base_pipeline", {}),
        "edge_probe": _read_output("edge_probe.json"),
    }
    if payload["single_real_edge_rpc"]["edge_gemm_ms"] is None:
        samples = []
        for replay in final.get("concurrency", {}).get("requests", []):
            gemm = replay.get("edge_profile", {}).get("edge_gemm_ms")
            if gemm is not None:
                samples.append(gemm)
        if samples:
            payload["single_real_edge_rpc"]["edge_gemm_ms"] = percentile(samples, 50)
    write_json(OUTPUT_ROOT / "calibration.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
