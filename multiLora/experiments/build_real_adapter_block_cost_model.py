#!/usr/bin/env python3
"""Build block-level cost projections from real adapter module replay data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def scale_bytes(row: dict[str, Any], dtype: str) -> dict[str, int]:
    act_int8 = int(round(float(row["int8_activation_bytes"])))
    delta_int8 = int(round(float(row["int8_delta_bytes"])))
    if dtype == "int8":
        return {"activation_bytes": act_int8, "delta_bytes": delta_int8}
    if dtype == "fp16":
        # INT8 payload is elems + one fp32 scale. FP16 is 2 bytes per elem.
        act_elems = max(0, act_int8 - 4)
        delta_elems = max(0, delta_int8 - 4)
        return {
            "activation_bytes": act_elems * 2,
            "delta_bytes": delta_elems * 2,
        }
    if dtype == "int4":
        act_elems = max(0, act_int8 - 4)
        delta_elems = max(0, delta_int8 - 4)
        return {
            "activation_bytes": math.ceil(act_elems / 2) + 4,
            "delta_bytes": math.ceil(delta_elems / 2) + 4,
        }
    raise ValueError(f"unsupported dtype: {dtype}")


def network_profile(cost_model: dict[str, Any], name: str) -> dict[str, float | str]:
    profiles = cost_model["model"]["network_profiles"]
    for profile in profiles:
        if str(profile["name"]) == name:
            return profile
    raise ValueError(f"missing network profile {name}")


def projected_remote_ms(
    *,
    base_rtt_ms: float,
    transfer_slope_ms_per_byte: float,
    activation_bytes: float,
    delta_bytes: float,
    compute_ms: float,
    rpc_count: int,
) -> float:
    return (
        rpc_count * base_rtt_ms
        + transfer_slope_ms_per_byte * (activation_bytes + delta_bytes)
        + compute_ms
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module-suite", required=True, type=Path)
    parser.add_argument("--cost-model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--network-profile", default="overlay_fit_57ms")
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--block-layers", type=int, nargs="+",
                        default=[1, 2, 4, 8, 12, 18, 36])
    parser.add_argument("--dtypes", nargs="+",
                        default=["fp16", "int8", "int4"])
    args = parser.parse_args()

    suite = load_json(args.module_suite)
    cost = load_json(args.cost_model)
    profile = network_profile(cost, args.network_profile)
    base_rtt_ms = float(profile["base_rtt_ms"])
    slope = float(profile["transfer_slope_ms_per_byte"])

    modules = []
    for row in suite["rows"]:
        module = {
            "module": str(row["module"]),
            "shape": str(row["shape"]),
            "mean_compute_ms": float(row["mean_compute_ms"]),
            "mean_roundtrip_ms": float(row["mean_roundtrip_ms"]),
            "p50_roundtrip_ms": float(row["p50_roundtrip_ms"]),
            "p95_roundtrip_ms": float(row["p95_roundtrip_ms"]),
            "int8_activation_bytes": int(round(float(row["mean_activation_bytes"]))),
            "int8_delta_bytes": int(round(float(row["mean_delta_bytes"]))),
            "int8_wire_bytes": int(round(float(row["mean_wire_bytes"]))),
        }
        modules.append(module)
    modules.sort(key=lambda item: item["module"])

    dtype_layer_costs: dict[str, dict[str, Any]] = {}
    for dtype in args.dtypes:
        module_rows = []
        for row in modules:
            bytes_for_dtype = scale_bytes(row, dtype)
            activation_bytes = bytes_for_dtype["activation_bytes"]
            delta_bytes = bytes_for_dtype["delta_bytes"]
            compute_ms = float(row["mean_compute_ms"])
            module_rows.append({
                "module": row["module"],
                "shape": row["shape"],
                "activation_bytes": activation_bytes,
                "delta_bytes": delta_bytes,
                "wire_bytes": activation_bytes + delta_bytes,
                "compute_ms": compute_ms,
                "separate_rpc_remote_ms": projected_remote_ms(
                    base_rtt_ms=base_rtt_ms,
                    transfer_slope_ms_per_byte=slope,
                    activation_bytes=activation_bytes,
                    delta_bytes=delta_bytes,
                    compute_ms=compute_ms,
                    rpc_count=1,
                ),
            })
        activation = sum(item["activation_bytes"] for item in module_rows)
        delta = sum(item["delta_bytes"] for item in module_rows)
        compute = sum(item["compute_ms"] for item in module_rows)
        separate_rpc_remote_ms = sum(
            item["separate_rpc_remote_ms"] for item in module_rows)
        aggregated_remote_ms = projected_remote_ms(
            base_rtt_ms=base_rtt_ms,
            transfer_slope_ms_per_byte=slope,
            activation_bytes=activation,
            delta_bytes=delta,
            compute_ms=compute,
            rpc_count=1,
        )
        dtype_layer_costs[dtype] = {
            "module_costs": module_rows,
            "layer_activation_bytes": activation,
            "layer_delta_bytes": delta,
            "layer_wire_bytes": activation + delta,
            "layer_compute_ms": compute,
            "layer_separate_rpc_remote_ms": separate_rpc_remote_ms,
            "layer_aggregated_rpc_remote_ms": aggregated_remote_ms,
            "aggregation_saves_ms": separate_rpc_remote_ms
            - aggregated_remote_ms,
            "aggregation_saves_factor": (
                separate_rpc_remote_ms / aggregated_remote_ms
                if aggregated_remote_ms else 0.0
            ),
        }

    block_projection = []
    for dtype, layer_cost in dtype_layer_costs.items():
        for block_layers in args.block_layers:
            blocks = math.ceil(args.layers / block_layers)
            last_layers = args.layers - block_layers * (blocks - 1)
            block_activation = layer_cost["layer_activation_bytes"] * block_layers
            block_delta = layer_cost["layer_delta_bytes"] * block_layers
            block_compute = layer_cost["layer_compute_ms"] * block_layers
            block_remote = projected_remote_ms(
                base_rtt_ms=base_rtt_ms,
                transfer_slope_ms_per_byte=slope,
                activation_bytes=block_activation,
                delta_bytes=block_delta,
                compute_ms=block_compute,
                rpc_count=1,
            )
            token_remote = 0.0
            for block_idx in range(blocks):
                layers_in_block = (
                    last_layers if block_idx == blocks - 1 else block_layers
                )
                activation = layer_cost["layer_activation_bytes"] * layers_in_block
                delta = layer_cost["layer_delta_bytes"] * layers_in_block
                compute = layer_cost["layer_compute_ms"] * layers_in_block
                token_remote += projected_remote_ms(
                    base_rtt_ms=base_rtt_ms,
                    transfer_slope_ms_per_byte=slope,
                    activation_bytes=activation,
                    delta_bytes=delta,
                    compute_ms=compute,
                    rpc_count=1,
                )
            block_projection.append({
                "dtype": dtype,
                "layers": args.layers,
                "block_layers": block_layers,
                "blocks_per_token": blocks,
                "last_block_layers": last_layers,
                "mean_full_block_remote_ms": block_remote,
                "projected_token_remote_ms": token_remote,
                "mean_full_block_wire_bytes": block_activation + block_delta,
                "projected_token_wire_bytes": (
                    layer_cost["layer_wire_bytes"] * args.layers
                ),
                "projected_token_compute_ms": (
                    layer_cost["layer_compute_ms"] * args.layers
                ),
            })

    output = {
        "benchmark": "real_adapter_block_cost_model",
        "date": "2026-06-28",
        "sources": {
            "module_suite": str(args.module_suite),
            "cost_model": str(args.cost_model),
        },
        "network_profile": {
            "name": str(profile["name"]),
            "base_rtt_ms": base_rtt_ms,
            "transfer_slope_ms_per_byte": slope,
            "transfer_slope_ms_per_kb": slope * 1024.0,
        },
        "assumptions": {
            "layers": args.layers,
            "batch": suite["batch"],
            "rank": 64,
            "notes": [
                "Uses layer0 module shapes/costs as a proxy for every layer.",
                "Aggregated RPC projection assumes module/layer payloads can be packed into one remote block and pays one RTT per block.",
                "Separate-RPC projection is a negative baseline; it pays one RTT per module.",
                "INT4/FP16 bytes are estimated from INT8 element counts; compute_ms is held constant until measured low-bit module suites exist.",
            ],
        },
        "module_costs_int8": modules,
        "layer_costs": dtype_layer_costs,
        "block_projection": block_projection,
    }
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "network_profile": output["network_profile"],
        "layer_int8_aggregated_remote_ms": (
            dtype_layer_costs["int8"]["layer_aggregated_rpc_remote_ms"]
        ),
        "layer_int8_separate_rpc_remote_ms": (
            dtype_layer_costs["int8"]["layer_separate_rpc_remote_ms"]
        ),
        "block_projection_rows": len(block_projection),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
