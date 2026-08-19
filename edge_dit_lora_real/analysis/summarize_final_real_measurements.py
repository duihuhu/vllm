#!/usr/bin/env python3
"""Turn the real final LoRA measurements into six directly traceable answers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiment_common import (
    PROCESSED_ROOT,
    TABLES_ROOT,
    ensure_layout,
    read_json,
    write_json,
)


def main() -> None:
    ensure_layout()
    source = PROCESSED_ROOT / "final_real_measurements.json"
    payload = read_json(source)
    single = payload["single_real_rpc"]
    edge = single["edge_profile"]
    resource = payload["cloud_lora_resource"]
    concurrency = payload["concurrency"]
    capacity = payload["capacity"]
    cost = payload["ten_request_cost"]
    answer = {
        "source": str(source),
        "measurement_kind": payload["measurement_kind"],
        "request_definition": payload["request_definition"],
        "data_1_concurrent_lora_access": {
            "peak_client_inflight_requests": concurrency[
                "peak_client_inflight_requests"
            ],
            "distinct_adapter_ids": concurrency["distinct_adapter_ids"],
            "successful_requests": concurrency["successful_requests"],
            "latency_ms": concurrency["latency_ms"],
        },
        "data_2_cloud_gpu_resource": {
            "adapter_payload_tensor_bytes": resource["payload_tensor_bytes"],
            "cloud_hbm_allocated_delta_bytes": resource[
                "cloud_hbm_allocated_delta_bytes"
            ],
            "cloud_hbm_reserved_delta_bytes": resource[
                "cloud_hbm_reserved_delta_bytes"
            ],
            "cloud_free_memory_delta_bytes": resource[
                "cloud_free_memory_delta_bytes"
            ],
            "cpu_rss_delta_bytes": resource["cpu_rss_delta_bytes"],
            "file_to_cpu_ms": resource["file_to_cpu_ms"],
            "cpu_to_gpu_ms": resource["cpu_to_gpu_ms"],
        },
        "data_3_one_request_breakdown_ms": {
            "cloud_activation_encode_ms": single["cloud_activation_encode_ms"],
            "cloud_header_send_ms": single["cloud_header_send_ms"],
            "cloud_activation_send_ms": single["cloud_activation_send_ms"],
            "cloud_profile_recv_ms": single["cloud_profile_recv_ms"],
            "cloud_delta_recv_ms": single["cloud_delta_recv_ms"],
            "cloud_delta_decode_h2d_ms": single["cloud_delta_decode_h2d_ms"],
            "edge_decode_h2d_ms": edge["edge_decode_h2d_ms"],
            "edge_gemm_ms": edge["edge_gemm_ms"],
            "edge_encode_d2h_ms": edge["edge_encode_d2h_ms"],
            "end_to_end_ms": single["total_elapsed_ms"],
        },
        "data_4_real_transport_bytes_per_request": {
            "tx_total_frame_bytes": single["tx_total_frame_bytes"],
            "rx_total_frame_bytes": single["rx_total_frame_bytes"],
            "total_frame_bytes": single["tx_total_frame_bytes"]
            + single["rx_total_frame_bytes"],
            "tx_header_frame_bytes": single["tx_header_frame_bytes"],
            "tx_activation_frame_bytes": single["tx_activation_frame_bytes"],
            "rx_profile_frame_bytes": single["rx_profile_frame_bytes"],
            "rx_delta_frame_bytes": single["rx_delta_frame_bytes"],
        },
        "data_5_offload_capacity": capacity,
        "data_6_ten_request_cost_and_cloud_gpu_hours": cost,
        "interpretation_guardrails": [
            "All transport values come from a real TCP exchange with the Jetson "
            "profile worker.",
            "Capacity and cost are scoped to the LoRA residual component; no "
            "synthetic full-image network total is reported.",
            "The dollar amount uses the recorded cloud-GPU hourly-price "
            "assumption.",
        ],
    }
    out = TABLES_ROOT / "six_required_data_summary.json"
    write_json(out, answer)
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
