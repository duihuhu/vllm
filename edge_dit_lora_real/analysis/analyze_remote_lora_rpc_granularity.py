#!/usr/bin/env python3
"""Analyze measured Z-Image LoRA runtime call granularity for Edge RPC plans."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FORWARD_TELEMETRY = (
    ROOT
    / "results/raw/batch_gate/bmax_mixed_n31_k5_b5_strict_20260813T061000Z/"
    "all_cloud/client_5_batch_5/telemetry/lora_events.jsonl"
)
DEFAULT_REMOTE_TELEMETRY = (
    ROOT
    / "results/raw/batch_gate/20260812T113313Z/offload_equivalent/"
    "client_1_batch_1/telemetry/lora_events.jsonl"
)
DEFAULT_TRANSPORT_SUMMARY = (
    ROOT / "results/summary/internal_ip_measured_latency_20260812.json"
)
DEFAULT_OUTPUT = ROOT / "results/summary/remote_lora_rpc_granularity_20260813.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _block_name(module_name: str) -> str:
    for marker in (".attention.", ".feed_forward."):
        if marker in module_name:
            return module_name.split(marker, 1)[0]
    return module_name.rsplit(".", 1)[0]


def _find_large_rpc_measurement(payload: dict[str, Any]) -> dict[str, Any]:
    value = payload.get("large_tensor_payload_aware_rpc")
    if not isinstance(value, dict):
        raise ValueError("missing large_tensor_payload_aware_rpc")
    return value


def build_report(
    forward_telemetry: Path,
    remote_telemetry: Path,
    transport_summary: Path,
    denoise_steps: int,
    active_adapter_groups: int,
) -> dict[str, Any]:
    forward_rows = _read_jsonl(forward_telemetry)
    applied = [
        row for row in forward_rows if row.get("event") == "lora_batch_slot_applied"
    ]
    if not applied:
        raise ValueError(f"no lora_batch_slot_applied events: {forward_telemetry}")
    modules = Counter(str(row["module_name"]) for row in applied)
    module_call_counts = sorted(modules.values())
    if len(set(module_call_counts)) != 1:
        raise ValueError("runtime LoRA module call counts are not uniform")
    calls_per_runtime_module = module_call_counts[0]
    blocks: dict[str, set[str]] = {}
    for module_name in modules:
        blocks.setdefault(_block_name(module_name), set()).add(module_name)
    modules_per_block = Counter(len(module_set) for module_set in blocks.values())
    if len(modules_per_block) != 1:
        raise ValueError("runtime transformer blocks expose a nonuniform LoRA count")
    runtime_modules_per_block = next(iter(modules_per_block))

    remote_rows = _read_jsonl(remote_telemetry)
    remote_calls = [
        row for row in remote_rows if row.get("event") == "edge_lora_residual"
    ]
    if len(remote_calls) != 1:
        raise ValueError(
            "expected exactly one historical bounded remote residual call, got "
            f"{len(remote_calls)}"
        )
    remote_call = remote_calls[0]
    provider_meta = remote_call.get("provider_meta")
    if not isinstance(provider_meta, dict):
        raise ValueError("historical remote residual call lacks provider metadata")

    transport = _find_large_rpc_measurement(
        json.loads(transport_summary.read_text(encoding="utf-8"))
    )
    full_rpc_mean_ms = float(transport["full_rpc_mean_ms"])
    framed_bytes = float(transport["mean_round_trip_frame_bytes"])
    rpc_per_denoise_wave = len(modules)
    rpc_per_batched_request_group = rpc_per_denoise_wave * denoise_steps
    mixed_rpc_per_denoise_wave = rpc_per_denoise_wave * active_adapter_groups
    mixed_rpc_per_batched_request_group = (
        rpc_per_batched_request_group * active_adapter_groups
    )

    def transport_scale(rpc_count: int) -> dict[str, float]:
        latency_ms = rpc_count * full_rpc_mean_ms
        return {
            "rpc_count": rpc_count,
            "sequential_sum_ms": latency_ms,
            "sequential_sum_seconds": latency_ms / 1000.0,
            "sequential_sum_minutes": latency_ms / 60_000.0,
            "representative_framed_bytes": rpc_count * framed_bytes,
        }

    return {
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_location": "cloud_host_file_analysis",
        "status": "NOT MEASURED_FULL_E2E",
        "measured_runtime_forward_evidence": {
            "provenance": "[Measured]",
            "source": str(forward_telemetry.relative_to(ROOT)),
            "lora_batch_slot_applied_event_count": len(applied),
            "distinct_runtime_lora_modules_per_denoise_wave": len(modules),
            "runtime_transformer_block_count": len(blocks),
            "runtime_lora_modules_per_block": runtime_modules_per_block,
            "runtime_modules_per_block_distribution": dict(modules_per_block),
            "per_runtime_module_observed_call_count": calls_per_runtime_module,
            "observed_denoise_waves": calls_per_runtime_module,
            "runtime_module_examples": sorted(modules)[:8],
            "interpretation": (
                "Z-Image runs fused runtime modules: to_qkv, to_out.0, w13, "
                "and w2. A block therefore performs four LoRA residual calls "
                "per denoise wave when all LoRA modules are remotely placed."
            ),
        },
        "measured_bounded_remote_smoke": {
            "provenance": "[Measured]",
            "source": str(remote_telemetry.relative_to(ROOT)),
            "num_inference_steps": 1,
            "target_runtime_modules": 1,
            "remote_rpc_event_count": len(remote_calls),
            "module_name": remote_call["module_name"],
            "invocation_elapsed_ms": remote_call["invocation_elapsed_ms"],
            "provider_roundtrip_ms": provider_meta["provider_roundtrip_ms"],
            "activation_payload_bytes": provider_meta["activation_payload_bytes"],
            "response_payload_bytes": provider_meta["response_payload_bytes"],
            "limitation": (
                "This validates only one module in one denoise step. It does not "
                "measure a complete request or a complete transformer block."
            ),
        },
        "derived_full_placement_call_plan": {
            "provenance": "[Derived from Measured runtime-forward evidence]",
            "denoise_steps": denoise_steps,
            "active_adapter_groups": active_adapter_groups,
            "remote_rpcs_per_transformer_block_per_denoise_wave": (
                runtime_modules_per_block
            ),
            "remote_rpcs_per_denoise_wave_per_adapter_group": (
                rpc_per_denoise_wave
            ),
            "remote_rpcs_per_batched_request_group_per_adapter_group": (
                rpc_per_batched_request_group
            ),
            "remote_rpcs_per_denoise_wave_for_active_adapter_groups": (
                mixed_rpc_per_denoise_wave
            ),
            "remote_rpcs_per_batched_request_group_for_active_adapter_groups": (
                mixed_rpc_per_batched_request_group
            ),
            "remote_rpcs_per_request_when_batch_size_one": (
                rpc_per_batched_request_group
            ),
            "batching_note": (
                "The v1 wire header identifies one adapter. A fully batched wave "
                "therefore uses one RPC per runtime module for every distinct Edge "
                "adapter group; payload rows scale with requests in that group."
            ),
            "unbatched_upper_bound_for_five_requests": (
                rpc_per_batched_request_group * 5
            ),
        },
        "derived_representative_transport_scale": {
            "provenance": "[Derived from one Measured 4096x3840 representative RPC]",
            "source": str(transport_summary.relative_to(ROOT)),
            "representative_full_rpc_mean_ms": full_rpc_mean_ms,
            "representative_mean_round_trip_frame_bytes": framed_bytes,
            "single_adapter_group": transport_scale(
                rpc_per_batched_request_group
            ),
            "configured_active_adapter_groups": transport_scale(
                mixed_rpc_per_batched_request_group
            ),
            "limitation": (
                "This is not a measured full-request latency. Other runtime modules "
                "have different activation shapes and output widths; actual batching, "
                "connection reuse, coalescing, and Edge concurrency may change it."
            ),
        },
        "implementation_status": {
            "runtime_step_attribution": "implemented; RPC events now record denoise_step_index",
            "runtime_fused_module_mapping": "implemented; q/k/v -> to_qkv and w1/w3 -> w13",
            "edge_fused_residual_support": "implemented and locally self-checked",
            "mixed_batch_row_routing": "implemented; one RPC group per distinct Edge adapter ID and module",
            "full_remote_execution": "NOT MEASURED; blocked by Docker permission and intentionally fail-closed by RPC plan limit",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-telemetry", type=Path, default=DEFAULT_FORWARD_TELEMETRY)
    parser.add_argument("--remote-telemetry", type=Path, default=DEFAULT_REMOTE_TELEMETRY)
    parser.add_argument("--transport-summary", type=Path, default=DEFAULT_TRANSPORT_SUMMARY)
    parser.add_argument("--denoise-steps", type=int, default=8)
    parser.add_argument(
        "--active-adapter-groups",
        type=int,
        default=5,
        help="Distinct Edge adapter IDs in a fully batched wave.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.denoise_steps < 1:
        raise ValueError("denoise steps must be positive")
    if args.active_adapter_groups < 1:
        raise ValueError("active adapter groups must be positive")
    report = build_report(
        args.forward_telemetry,
        args.remote_telemetry,
        args.transport_summary,
        args.denoise_steps,
        args.active_adapter_groups,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
