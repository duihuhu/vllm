#!/usr/bin/env python3
"""Summarize one measured Cloud-to-Edge LoRA residual RPC run."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from experiment_common import percentile


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def _edge_mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(float(row["edge_profile"][key]) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    measurement = json.loads(args.measurement.read_text(encoding="utf-8"))
    concurrency = measurement["concurrency"]
    rows = concurrency["rows"]
    successful = int(concurrency["successful_requests"])
    if successful != len(rows) or successful == 0:
        raise ValueError("measurement has incomplete or failed RPC rows")
    if not all(row["edge_profile"].get("ok") for row in rows):
        raise ValueError("measurement contains an unsuccessful edge profile")

    edge_gemm_ms = _edge_mean(rows, "edge_gemm_ms")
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
    edge_service_ms = statistics.fmean(edge_service_samples)
    rpc_samples = [float(row["total_elapsed_ms"]) for row in rows]
    transport_protocol_samples = [
        rpc - service
        for rpc, service in zip(rpc_samples, edge_service_samples)
    ]
    payload = {
        "experiment": "experiment6_real_component_rpc",
        "provenance": "[Measured] unless explicitly marked otherwise",
        "execution_location": "cloud_docker_to_edge_jetson",
        "measurement_source": str(args.measurement),
        "run_id": measurement["run_id"],
        "scope": (
            "One standard-LoRA residual RPC through an SSH tunnel using the "
            "module and 4096x3840 shape captured by a real 1024x1024 "
            "vLLM-Omni forward. The profiling RPC uses FP16 wire tensors and "
            "is not a complete Z-Image request."
        ),
        "interpretation": (
            "This result is a payload-aware full RPC, not a measurement of "
            "fixed or pure internal-network T_comm."
        ),
        "transport": {
            "provenance": "[Measured]",
            "cloud_container_endpoint": "172.17.0.1:19263",
            "host_tunnel": "0.0.0.0:19263",
            "ssh_endpoint": "test@10.204.109.116:80",
            "edge_worker_endpoint": "127.0.0.1:9263",
        },
        "request_definition": measurement["request_definition"],
        "validation": {
            "attempted_requests": len(rows),
            "successful_requests": successful,
            "failed_requests": len(rows) - successful,
            "worker_crash": False,
            "oom": False,
            "instrumentation_error": False,
        },
        "client_load": {
            "request_count": len(rows),
            "configured_client_concurrency": concurrency.get(
                "configured_client_concurrency",
                concurrency.get("requested_concurrent_requests"),
            ),
            "peak_client_inflight_requests": concurrency.get(
                "peak_client_inflight_requests"
            ),
        },
        "rpc_payload_bytes": {
            "provenance": "[Measured]",
            "mean_tx_total_frame_bytes": _mean(rows, "tx_total_frame_bytes"),
            "mean_rx_total_frame_bytes": _mean(rows, "rx_total_frame_bytes"),
            "mean_round_trip_frame_bytes": _mean(rows, "tx_total_frame_bytes")
            + _mean(rows, "rx_total_frame_bytes"),
        },
        "latency_ms": {
            "provenance": "[Measured]",
            "full_rpc_mean": statistics.fmean(rpc_samples),
            "full_rpc_min": min(rpc_samples),
            "full_rpc_p95": percentile(rpc_samples, 95),
            "full_rpc_max": max(rpc_samples),
            "cloud_activation_encode_mean": _mean(
                rows, "cloud_activation_encode_ms"
            ),
            "cloud_connect_mean": _mean(rows, "cloud_connect_ms"),
            "cloud_header_send_mean": _mean(rows, "cloud_header_send_ms"),
            "cloud_activation_send_mean": _mean(
                rows, "cloud_activation_send_ms"
            ),
            "cloud_profile_receive_mean": _mean(
                rows, "cloud_profile_recv_ms"
            ),
            "cloud_delta_receive_mean": _mean(rows, "cloud_delta_recv_ms"),
            "cloud_delta_decode_h2d_mean": _mean(
                rows, "cloud_delta_decode_h2d_ms"
            ),
            "edge_decode_h2d_mean": _edge_mean(rows, "edge_decode_h2d_ms"),
            "edge_gemm_mean": edge_gemm_ms,
            "edge_encode_d2h_mean": _edge_mean(rows, "edge_encode_d2h_ms"),
            "edge_service_mean": edge_service_ms,
            "non_edge_service_overhead_mean": statistics.fmean(
                transport_protocol_samples
            ),
            "non_edge_service_overhead_p95": percentile(
                transport_protocol_samples, 95
            ),
            "non_edge_service_overhead_definition": (
                "full RPC minus Edge decode/GEMM/encode service; includes "
                "Cloud codec, SSH payload transfer, framing, response wait, "
                "and synchronization"
            ),
        },
        "communication_sensitivity_ms": {
            "provenance": "[Estimated]",
            "definition": "edge_gemm_mean + one assumed complete RPC latency",
            "at_0_200_ms_per_rpc": edge_gemm_ms + 0.2,
            "at_2_000_ms_per_rpc": edge_gemm_ms + 2.0,
        },
        "limitations": [
            "Measured tunnel timing includes SSH transport and Python framing.",
            "It cannot be substituted for a bare TCP latency measurement.",
            "Only one remote module is validated; the complete request RPC count "
            "and full 238-module offload remain NOT MEASURED.",
            "The profile RPC uses FP16 while the bounded runtime smoke captured "
            "a BF16 activation with the same 4096x3840 shape.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
