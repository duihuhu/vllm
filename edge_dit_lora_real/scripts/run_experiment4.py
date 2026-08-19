#!/usr/bin/env python3
"""Build Experiment 4 cost/energy outputs from available measured inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, read_json, utc_timestamp, write_json


def _cloud_request_runtime_ms() -> tuple[float, str, bool]:
    real_replay = PROCESSED_ROOT / "experiment4_real_replay.json"
    if real_replay.exists():
        replay = read_json(real_replay)
        try:
            pure = replay["modes"]["pure_cloud"]
            if bool(pure.get("success", False)) and int(pure.get("completed_requests", 0)) > 0:
                return float(pure["mean_request_ms"]), "experiment4_real_replay.modes.pure_cloud.mean_request_ms", True
        except (KeyError, TypeError, ValueError):
            pass

    exp2_summary = PROCESSED_ROOT / "experiment2_summary.json"
    if exp2_summary.exists():
        exp2 = read_json(exp2_summary)
        try:
            value = float(exp2["summary"]["no_lora"]["total_jct"]["mean_ms"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            return value, "experiment2_summary.no_lora.total_jct.mean_ms", False

    single = read_json(PROCESSED_ROOT / "single_request_no_lora.json")
    return float(single["generation_ms"]), "single_request_no_lora.generation_ms", False


def _cloud_edge_request_runtime_ms() -> tuple[float | None, str | None, bool, dict]:
    real_replay = PROCESSED_ROOT / "experiment4_real_replay.json"
    if real_replay.exists():
        replay = read_json(real_replay)
        try:
            cloud_edge = replay["modes"]["cloud_edge"]
            rows = cloud_edge["rows"]
            value = float(cloud_edge["mean_request_ms"])
            explicit_success = bool(cloud_edge.get("success", False))
            completed_requests = int(cloud_edge.get("completed_requests", 0))
            attempted_requests = int(cloud_edge.get("attempted_requests", 0))
            total_elapsed_ms = float(cloud_edge.get("total_elapsed_ms", 0.0))
        except (KeyError, TypeError, ValueError):
            pass
        else:
            transport_rows = cloud_edge.get("request_transport_rows") or []
            transport_summary = transport_rows[0] if transport_rows else {}
            if explicit_success and rows and completed_requests > 0:
                return value, "experiment4_real_replay.modes.cloud_edge.mean_request_ms", True, transport_summary
            if attempted_requests > 0:
                return (
                    total_elapsed_ms / attempted_requests,
                    "experiment4_real_replay.modes.cloud_edge.total_elapsed_ms_div_attempted_requests",
                    False,
                    transport_summary,
                )

    lower_bound = PROCESSED_ROOT / "experiment4_transport_summary.json"
    if lower_bound.exists():
        payload = read_json(lower_bound)
        try:
            value = float(payload["derived"]["per_request_dedup_lower_bound_ms_1024"])
        except (KeyError, TypeError, ValueError):
            return None, None, False, {}
        return value, "experiment4_transport_summary.derived.per_request_dedup_lower_bound_ms_1024", False, {}
    return None, None, False, {}


def _load_transport_validation() -> dict:
    ping_dir = RAW_ROOT / "exp4" / "transport_validation"
    checks = []
    for path in sorted(ping_dir.glob("*.json")):
        checks.append(read_json(path))
    return {"validated": bool(checks), "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cloud-gpu-price-per-hour", type=float, default=2.5)
    ap.add_argument("--edge-electricity-price-per-kwh", type=float, default=0.1)
    ap.add_argument("--cloud-power-w", type=float, default=575.0)
    ap.add_argument("--edge-power-w", type=float, default=60.0)
    ap.add_argument("--request-count", type=int, default=10)
    args = ap.parse_args()

    ensure_layout()
    run_id = utc_timestamp()
    exp1 = read_json(PROCESSED_ROOT / "experiment1_summary.json")
    exp3 = read_json(PROCESSED_ROOT / "experiment3_summary.json")
    cloud_request_runtime_ms, cloud_runtime_source, cloud_runtime_measured = _cloud_request_runtime_ms()
    (
        cloud_edge_request_runtime_ms,
        cloud_edge_runtime_source,
        cloud_edge_measured,
        cloud_edge_transport,
    ) = _cloud_edge_request_runtime_ms()
    transport_validation = _load_transport_validation()

    chosen_trace = {
        "source_run_id": exp1["run_id"],
        "working_set_size": 8,
        "zipf_alpha": 1.2,
        "request_count": args.request_count,
        "note": (
            "Representative replay slice anchored to Experiment 1 workload family. "
            "Pure Edge is intentionally skipped because the edge host does not place the base model. "
            "Cloud-Edge replay outcome is recorded as measured, partial, or lower-bound depending on runtime success."
        ),
    }

    cloud_ms = cloud_request_runtime_ms * args.request_count
    cloud_gpu_hours = cloud_ms / 1000.0 / 3600.0
    cloud_energy_kwh = args.cloud_power_w * (cloud_ms / 1000.0 / 3600.0) / 1000.0
    pure_cloud = {
        "status": "measured_cloud" if cloud_runtime_measured else "fallback_cloud",
        "cloud_gpu_hours": cloud_gpu_hours,
        "edge_gpu_hours": 0.0,
        "cloud_energy_kwh": cloud_energy_kwh,
        "edge_energy_kwh": 0.0,
        "cost_usd": cloud_gpu_hours * args.cloud_gpu_price_per_hour,
        "requests_per_cloud_gpu_hour": args.request_count / cloud_gpu_hours if cloud_gpu_hours else 0.0,
        "request_runtime_ms": cloud_request_runtime_ms,
        "request_runtime_source": cloud_runtime_source,
        "measured": cloud_runtime_measured,
    }

    exp3_1024 = next(row for row in exp3["resolutions"] if row["height"] == 1024 and row["width"] == 1024)
    best_scenario = exp3_1024["scenarios"][-1]
    cloud_edge_runtime_ms = (
        cloud_edge_request_runtime_ms
        if cloud_edge_request_runtime_ms is not None
        else best_scenario["dedup_total_jct_ms"]
    )
    cloud_edge_runtime_source = (
        cloud_edge_runtime_source
        if cloud_edge_runtime_source is not None
        else "experiment3_summary.scenarios.dedup_total_jct_ms"
    )
    cloud_edge_cloud_ms = cloud_edge_runtime_ms * args.request_count
    cloud_edge_cloud_gpu_hours = cloud_edge_cloud_ms / 1000.0 / 3600.0
    cloud_edge_cloud_energy_kwh = args.cloud_power_w * (cloud_edge_cloud_ms / 1000.0 / 3600.0) / 1000.0

    if cloud_edge_measured:
        cloud_edge_status = "measured_real_replay"
    elif cloud_edge_runtime_source == "experiment3_summary.scenarios.dedup_total_jct_ms":
        cloud_edge_status = "lower_bound_from_real_transport"
    else:
        cloud_edge_status = "fallback_lower_bound"

    edge_compute_ms = float(best_scenario.get("edge_compute_ms", 0.0))
    edge_gpu_hours = max(edge_compute_ms * args.request_count / 1000.0 / 3600.0, 0.0)
    edge_energy_kwh = edge_gpu_hours * args.edge_power_w / 1000.0
    cloud_edge = {
        "status": cloud_edge_status,
        "cloud_gpu_hours": cloud_edge_cloud_gpu_hours,
        "edge_gpu_hours": edge_gpu_hours,
        "cloud_energy_kwh": cloud_edge_cloud_energy_kwh,
        "edge_energy_kwh": edge_energy_kwh,
        "network_bytes_per_request": exp3_1024["deduplicated"]["total_bytes"],
        "estimated_total_jct_ms_per_request": cloud_edge_runtime_ms,
        "runtime_estimate_is_lower_bound": cloud_edge_status != "measured_real_replay",
        "runtime_estimate_source": {
            "cloud_request_runtime_ms_source": cloud_edge_runtime_source,
            "exp3_resolution": [1024, 1024],
            "scenario": {
                "bandwidth_gbps": best_scenario["bandwidth_gbps"],
                "rtt_ms": best_scenario["rtt_ms"],
                "serialization_ms": best_scenario["serialization_ms"],
                "dedup_transfer_ms": best_scenario["dedup_transfer_ms"],
                "dedup_total_jct_ms": best_scenario["dedup_total_jct_ms"],
            },
            "request_transport": cloud_edge_transport,
        },
        "transport_validation": transport_validation,
        "measured": cloud_edge_measured,
        "request_transport": cloud_edge_transport,
    }
    cloud_edge["cost_usd"] = cloud_edge["cloud_gpu_hours"] * args.cloud_gpu_price_per_hour + cloud_edge["edge_energy_kwh"] * args.edge_electricity_price_per_kwh
    cloud_edge["requests_per_cloud_gpu_hour"] = args.request_count / cloud_edge["cloud_gpu_hours"] if cloud_edge["cloud_gpu_hours"] else 0.0
    cloud_edge["capacity_support_status"] = "supported" if cloud_edge_measured else "unsupported_by_real_replay"

    pure_edge = {
        "status": "skipped_by_design",
        "reason": (
            "Edge-only execution is intentionally excluded from this experiment because the edge host "
            "does not place the base model; only the LoRA residual worker is deployed on Jetson."
        ),
        "cloud_gpu_hours": None,
        "edge_gpu_hours": None,
        "cloud_energy_kwh": None,
        "edge_energy_kwh": None,
        "cost_usd": None,
        "requests_per_cloud_gpu_hour": None,
    }

    payload = {
        "run_id": run_id,
        "trace": chosen_trace,
        "inputs": {
            "cloud_gpu_price_per_hour": args.cloud_gpu_price_per_hour,
            "edge_electricity_price_per_kwh": args.edge_electricity_price_per_kwh,
            "cloud_power_w": args.cloud_power_w,
            "edge_power_w": args.edge_power_w,
        },
        "modes": {
            "pure_cloud": pure_cloud,
            "cloud_edge": cloud_edge,
            "pure_edge": pure_edge,
        },
        "comparisons": {
            "cloud_edge_vs_pure_cloud": {
                "delta_cloud_gpu_hours": cloud_edge["cloud_gpu_hours"] - pure_cloud["cloud_gpu_hours"],
                "delta_edge_gpu_hours": cloud_edge["edge_gpu_hours"] - pure_cloud["edge_gpu_hours"],
                "delta_cloud_energy_kwh": cloud_edge["cloud_energy_kwh"] - pure_cloud["cloud_energy_kwh"],
                "delta_edge_energy_kwh": cloud_edge["edge_energy_kwh"] - pure_cloud["edge_energy_kwh"],
                "delta_cost_usd": cloud_edge["cost_usd"] - pure_cloud["cost_usd"],
                "delta_requests_per_cloud_gpu_hour": cloud_edge["requests_per_cloud_gpu_hour"] - pure_cloud["requests_per_cloud_gpu_hour"],
                "delta_request_runtime_ms": cloud_edge["estimated_total_jct_ms_per_request"] - pure_cloud["request_runtime_ms"],
                "capacity_support_status": cloud_edge["capacity_support_status"],
            }
        },
    }

    raw_path = RAW_ROOT / "exp4" / run_id / "experiment4_raw.json"
    processed_path = PROCESSED_ROOT / "experiment4_summary.json"
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    print(processed_path)


if __name__ == "__main__":
    main()
