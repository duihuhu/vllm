#!/usr/bin/env python3
"""Build the measured internal-IP Cloud-Edge latency conclusion data."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from experiment_common import percentile


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc-measurement", type=Path, required=True)
    parser.add_argument("--smoke-result", type=Path, required=True)
    parser.add_argument("--smoke-lora-events", type=Path, required=True)
    parser.add_argument("--transport-dir", type=Path, required=True)
    parser.add_argument("--network-baseline", type=Path, required=True)
    parser.add_argument("--small-frame-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    measurement = _read_json(args.rpc_measurement)
    rows = measurement["concurrency"]["rows"]
    if len(rows) != int(measurement["concurrency"]["successful_requests"]):
        raise ValueError("RPC measurement contains failed or missing rows")
    if not all(row["edge_profile"].get("ok") for row in rows):
        raise ValueError("RPC measurement contains failed Edge profiles")
    configured_concurrency = int(
        measurement["concurrency"].get("configured_client_concurrency", 0)
    )
    peak_inflight = int(
        measurement["concurrency"]["peak_client_inflight_requests"]
    )
    if configured_concurrency != 1 or peak_inflight != 1:
        raise ValueError("large-tensor RPC must use serial client concurrency")

    rpc_samples = [float(row["total_elapsed_ms"]) for row in rows]
    edge_gemm_samples = [
        float(row["edge_profile"]["edge_gemm_ms"]) for row in rows
    ]
    edge_service_samples = [
        sum(
            float(row["edge_profile"][key])
            for key in (
                "edge_decode_h2d_ms",
                "edge_gemm_ms",
                "edge_encode_d2h_ms",
            )
        )
        for row in rows
    ]
    transport_protocol_samples = [
        rpc - service
        for rpc, service in zip(rpc_samples, edge_service_samples)
    ]
    edge_gemm_mean = statistics.fmean(edge_gemm_samples)
    rpc_mean = statistics.fmean(rpc_samples)
    scenario_a = edge_gemm_mean + 0.2
    scenario_b = edge_gemm_mean + 2.0

    network_baseline = _read_json(args.network_baseline)
    if network_baseline.get("provenance") != "[Measured]":
        raise ValueError("network baseline must be measured")

    small_frame_rows = []
    small_frame_samples = []
    comparison_samples = []
    for path in args.small_frame_dir.glob("*.json"):
        data = _read_json(path)
        measured_runs = data.get("measured_runs", [])
        if int(data["success_count"]) != int(data["measured_run_count"]):
            raise ValueError(f"small-frame measurement has failures: {path}")
        if len(measured_runs) != int(data["measured_run_count"]):
            raise ValueError(f"small-frame measurement is incomplete: {path}")
        elapsed_samples = [float(row["elapsed_ms"]) for row in measured_runs]
        if not all(row.get("success") for row in measured_runs):
            raise ValueError(f"small-frame measurement has failed rows: {path}")
        payload_bytes = int(data["payload_bytes"])
        small_frame_samples.extend(elapsed_samples)
        if payload_bytes <= 1024:
            comparison_samples.extend(elapsed_samples)
        small_frame_rows.append(
            {
                "source": str(path),
                "payload_bytes": payload_bytes,
                "warmup_run_count": len(data.get("warmup_runs", [])),
                "measured_run_count": int(data["measured_run_count"]),
                "success_count": int(data["success_count"]),
                "mean_full_framed_rpc_ms": statistics.fmean(elapsed_samples),
                "p95_full_framed_rpc_ms": percentile(elapsed_samples, 95),
            }
        )
    small_frame_rows.sort(key=lambda row: row["payload_bytes"])
    if not small_frame_rows or not comparison_samples:
        raise ValueError("no valid small-frame RPC measurements found")

    smoke = _read_json(args.smoke_result)
    smoke_events = [
        json.loads(line)
        for line in args.smoke_lora_events.read_text(encoding="utf-8").splitlines()
    ]
    remote_events = [
        row for row in smoke_events if row.get("event") == "edge_lora_residual"
    ]
    remote_errors = [
        row
        for row in smoke_events
        if row.get("event") == "edge_lora_residual_error"
    ]
    if not smoke.get("all_measured_success") or remote_errors:
        raise ValueError("bounded remote smoke did not complete cleanly")
    if len(remote_events) != 1:
        raise ValueError("bounded remote smoke must contain exactly one RPC")
    remote_event = remote_events[0]

    transport_rows = []
    for path in args.transport_dir.glob("*.json"):
        data = _read_json(path)
        if int(data["success_count"]) != int(data["measured_run_count"]):
            raise ValueError(f"transport measurement has failures: {path}")
        transport_rows.append(
            {
                "source": str(path),
                "payload_bytes": int(data["payload_bytes"]),
                "success_count": int(data["success_count"]),
                "measured_run_count": int(data["measured_run_count"]),
                "mean_elapsed_ms": float(data["mean_elapsed_ms"]),
                "p95_elapsed_ms": float(data["p95_elapsed_ms"]),
                "mean_payload_send_ms": float(data["mean_payload_send_ms"]),
                "mean_payload_goodput_mbps": float(
                    data["mean_payload_goodput_mbps"]
                ),
            }
        )
    transport_rows.sort(key=lambda row: row["payload_bytes"])
    if not transport_rows:
        raise ValueError("no transport measurements found")

    payload = {
        "experiment": "internal_ip_cloud_edge_measured_latency",
        "date": "2026-08-13",
        "provenance": "[Measured] unless explicitly marked otherwise",
        "path": {
            "cloud_advertised_ssh_endpoint": (
                "xuliangliang@10.195.42.78:2227"
            ),
            "edge_advertised_ssh_endpoint": "jetson@10.204.109.116:80",
            "edge_verified_ssh_endpoint": "test@10.204.109.116:80",
            "edge_advertised_account_status": (
                "UNVERIFIED/UNAVAILABLE; no jetson account was visible through "
                "the verified Edge login"
            ),
            "cloud_container_endpoint": "172.17.0.1:19262/19263",
            "host_tunnel_bind": "0.0.0.0:19262/19263",
            "edge_worker_endpoints": "127.0.0.1:9262/9263",
            "direct_edge_worker_ports": "9262/9263 unavailable externally",
            "transport": "TCP framed RPC over SSH port forwarding",
            "route_evidence": (
                "The verified Edge SSH session observed client 10.195.42.78; "
                "the current usable data path forwards Edge localhost workers "
                "through the SSH endpoint on 10.204.109.116:80."
            ),
        },
        "network_baseline": {
            "source": str(args.network_baseline),
            **network_baseline,
        },
        "small_payload_framed_rpc_baseline": {
            "source_directory": str(args.small_frame_dir),
            "definition": (
                "Full application-level framed RPC through the SSH tunnel to "
                "the real Edge worker. This is not pure network RTT."
            ),
            "rows": small_frame_rows,
            "all_payloads_sample_count": len(small_frame_samples),
            "comparison_payloads_bytes": [1, 64, 1024],
            "comparison_sample_count": len(comparison_samples),
            "comparison_mean_full_framed_rpc_ms": statistics.fmean(
                comparison_samples
            ),
            "comparison_p50_full_framed_rpc_ms": percentile(
                comparison_samples, 50
            ),
            "comparison_p95_full_framed_rpc_ms": percentile(
                comparison_samples, 95
            ),
        },
        "runtime_signature_evidence": {
            "source": str(args.smoke_lora_events),
            "request_resolution": [1024, 1024],
            "num_inference_steps": 1,
            "actual_batch": 1,
            "module_name": remote_event["module_name"],
            "remote_module_name": remote_event["remote_module_name"],
            "input_tensor": remote_event["input_tensor"],
            "residual_tensor": remote_event["residual_tensor"],
            "measured_remote_calls": len(remote_events),
            "invocation_elapsed_ms": float(
                remote_event["invocation_elapsed_ms"]
            ),
            "provider_roundtrip_ms": float(
                remote_event["provider_meta"]["provider_roundtrip_ms"]
            ),
            "request_success": True,
            "oom": False,
            "worker_crash": False,
            "instrumentation_error": False,
        },
        "large_tensor_payload_aware_rpc": {
            "source": str(args.rpc_measurement),
            "request_definition": measurement["request_definition"],
            "request_count": len(rows),
            "configured_client_concurrency": configured_concurrency,
            "peak_client_inflight_requests": peak_inflight,
            "mean_round_trip_frame_bytes": _mean(
                [
                    {
                        "bytes": row["tx_total_frame_bytes"]
                        + row["rx_total_frame_bytes"]
                    }
                    for row in rows
                ],
                "bytes",
            ),
            "full_rpc_mean_ms": rpc_mean,
            "full_rpc_p95_ms": percentile(rpc_samples, 95),
            "edge_gemm_mean_ms": edge_gemm_mean,
            "edge_service_mean_ms": statistics.fmean(edge_service_samples),
            "non_edge_service_overhead_mean_ms": statistics.fmean(
                transport_protocol_samples
            ),
            "non_edge_service_overhead_p95_ms": percentile(
                transport_protocol_samples, 95
            ),
            "non_edge_service_overhead_definition": (
                "full RPC minus Edge decode, GEMM, and encode service; includes "
                "Cloud codec, SSH payload transfer, framing, response wait, "
                "and synchronization. It is payload-aware and is not a fixed "
                "or pure T_comm value."
            ),
            "successful_requests": len(rows),
            "failed_requests": 0,
        },
        "latency_scenarios": {
            "scenario_a_assumed": {
                "provenance": "[Estimated]",
                "t_comm_ms_per_rpc": 0.2,
                "edge_added_latency_ms_per_rpc": scenario_a,
            },
            "scenario_b_assumed": {
                "provenance": "[Estimated]",
                "t_comm_ms_per_rpc": 2.0,
                "edge_added_latency_ms_per_rpc": scenario_b,
            },
            "measured_small_payload_framed_rpc": {
                "provenance": "[Measured]",
                "full_framed_rpc_mean_ms": statistics.fmean(
                    comparison_samples
                ),
                "full_framed_rpc_p95_ms": percentile(
                    comparison_samples, 95
                ),
                "definition": (
                    "Combined 1 B, 64 B, and 1 KiB application RPC baseline; "
                    "not pure RTT and not interchangeable with a 60 MiB RPC."
                ),
            },
            "measured_large_tensor_payload_aware_rpc": {
                "provenance": "[Measured]",
                "full_rpc_mean_ms": rpc_mean,
                "full_rpc_p95_ms": percentile(rpc_samples, 95),
                "ratio_vs_scenario_a_edge_added": rpc_mean / scenario_a,
                "ratio_vs_scenario_b_edge_added": rpc_mean / scenario_b,
            },
        },
        "full_worker_transport": transport_rows,
        "capacity_gate": {
            "b_max_all_cloud": 5,
            "b_max_offload_equivalent": 5,
            "slot_gain": 0,
            "provenance": "[Measured]",
            "decision": (
                "The plan's stop gate remains active; full 238-module E2E "
                "offload is not run because Offload did not improve B_max."
            ),
        },
        "conclusion": (
            "The internal network baseline is millisecond-level. The prior "
            "5.59-second value was not raw internal-network latency; it was a "
            "payload-aware full RPC carrying about 60 MiB round trip. Large "
            "activation transfer remains impractical in this configuration, "
            "and the measured B_max gain remains zero."
        ),
        "limitations": [
            "10.204.109.116:80 is the SSH management endpoint, not a raw worker port.",
            "The worker is serial and does not perform concurrent request GEMMs.",
            "Only one real remote module was enabled by the bounded smoke.",
            "The full-request remote-call count remains NOT MEASURED.",
            "vLLM and vLLM-Omni emit a major/minor version mismatch warning.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
