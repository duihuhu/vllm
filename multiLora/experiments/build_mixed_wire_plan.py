#!/usr/bin/env python3
"""Build per-layer/per-block mixed-wire precision plans from compression data."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def choose_dtype(int8_error: float, int4_error: float, policy: str) -> str:
    if policy == "sensitivity_balanced":
        if int4_error <= 0.10:
            return "int4"
        if int8_error <= 0.05:
            return "int8"
        return "fp16"
    if policy == "sensitivity_strict":
        return "int8" if int8_error <= 0.03 else "fp16"
    if policy == "sensitivity_aggressive":
        if int4_error <= 0.25:
            return "int4"
        if int8_error <= 0.08:
            return "int8"
        return "fp16"
    raise ValueError(f"unsupported policy: {policy}")


def aggregate(values: list[float], mode: str) -> float:
    if mode == "max":
        return max(values)
    if mode == "mean":
        return statistics.mean(values)
    if mode == "p95":
        ordered = sorted(values)
        idx = round((len(ordered) - 1) * 0.95)
        return ordered[idx]
    raise ValueError(f"unsupported aggregate: {mode}")


def bytes_for(dtype: str, rows: int, hidden: int) -> int:
    elems = rows * hidden
    if dtype == "fp16":
        return elems * 2
    if dtype == "int8":
        return elems + 4
    if dtype == "int4":
        return (elems + 1) // 2 + 4
    raise ValueError(f"unsupported dtype: {dtype}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compression", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", default="sensitivity_balanced",
                        choices=["sensitivity_balanced",
                                 "sensitivity_strict",
                                 "sensitivity_aggressive"])
    parser.add_argument("--granularity", default="block",
                        choices=["layer", "block"])
    parser.add_argument("--block-layers", type=int, default=4)
    parser.add_argument("--aggregate", default="max",
                        choices=["max", "mean", "p95"])
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    rows = json.loads(Path(args.compression).read_text(encoding="utf-8"))
    errors: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        errors[(int(row["layer"]), str(row["module"]))][str(row["method"])] = (
            float(row["relative_delta_error"]))

    layers = sorted({layer for layer, _module in errors})
    if args.granularity == "layer":
        groups = [(layer, [layer]) for layer in layers]
    else:
        groups = []
        for start in range(0, len(layers), args.block_layers):
            group_layers = layers[start:start + args.block_layers]
            groups.append((group_layers[0], group_layers))

    plan: list[dict[str, Any]] = []
    for group_id, group_layers in groups:
        unit_rows = [
            values for (layer, _module), values in errors.items()
            if layer in group_layers
        ]
        int8_error = aggregate([unit["int8"] for unit in unit_rows],
                               args.aggregate)
        int4_error = aggregate([unit["int4"] for unit in unit_rows],
                               args.aggregate)
        dtype = choose_dtype(int8_error, int4_error, args.policy)
        rows_in_segment = args.batch * len(group_layers)
        plan.append({
            "dtype": dtype,
            "end_layer": group_layers[-1],
            "group_id": group_id,
            "int4_error": int4_error,
            "int8_error": int8_error,
            "layers": group_layers,
            "modules": len(unit_rows),
            "rows": rows_in_segment,
            "wire_bytes": bytes_for(dtype, rows_in_segment, args.hidden_size),
        })

    fp16_bytes = args.batch * len(layers) * args.hidden_size * 2
    output = {
        "aggregate": args.aggregate,
        "batch": args.batch,
        "block_layers": args.block_layers,
        "compression": args.compression,
        "granularity": args.granularity,
        "hidden_size": args.hidden_size,
        "layers": len(layers),
        "plan": plan,
        "policy": args.policy,
        "summary": {
            "dtype_counts": dict(Counter(item["dtype"] for item in plan)),
            "fp16_bytes": fp16_bytes,
            "segments": len(plan),
            "wire_bytes": sum(int(item["wire_bytes"]) for item in plan),
        },
    }
    output["summary"]["bytes_factor_vs_fp16"] = (
        output["summary"]["wire_bytes"] / fp16_bytes)
    Path(args.output).write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")
    print(json.dumps(output["summary"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
