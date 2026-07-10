#!/usr/bin/env python3
"""Project trace replay latency if the worker used the CUDA LoRA backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


POLICY_TO_DTYPE = {
    "fixed_int8": "int8",
    "fixed_int4": "int4",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("{")
    ]


def cuda_backend_times(rows: list[dict[str, Any]]) -> dict[tuple[int, str], float]:
    out = {}
    for row in rows:
        if row["op"] == "fused_xa_plus_cublas_b":
            out[(int(row["batch"]), str(row["dtype"]))] = float(row["mean_ms"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay-vs-localhost", required=True, type=Path)
    parser.add_argument("--cuda-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    overlay = load_json(args.overlay_vs_localhost)
    cuda_times = cuda_backend_times(load_jsonl(args.cuda_jsonl))
    projections = []

    for comp in overlay["comparisons"]:
        policy = str(comp["policy"])
        if policy not in POLICY_TO_DTYPE:
            continue
        batch = int(comp["batch"])
        dtype = POLICY_TO_DTYPE[policy]
        cuda_ms = cuda_times[(batch, dtype)]
        projected = float(comp["network_plus_remote_overhead_ms"]) + cuda_ms
        projections.append({
            "batch": batch,
            "policy": policy,
            "dtype": dtype,
            "observed_overlay_mean_rtt_ms": float(comp["overlay_mean_rtt_ms"]),
            "observed_localhost_mean_rtt_ms": float(
                comp["localhost_mean_rtt_ms"]),
            "network_plus_transfer_ms": float(
                comp["network_plus_remote_overhead_ms"]),
            "cuda_backend_worker_ms": cuda_ms,
            "projected_overlay_mean_rtt_ms": projected,
            "projected_reduction_ms": (
                float(comp["overlay_mean_rtt_ms"]) - projected
            ),
            "projected_reduction_ratio": (
                1.0 - projected / float(comp["overlay_mean_rtt_ms"])
            ),
        })

    result = {
        "benchmark": "project_cuda_backend_trace_replay",
        "date": "2026-06-26",
        "sources": {
            "overlay_vs_localhost": str(args.overlay_vs_localhost),
            "cuda_jsonl": str(args.cuda_jsonl),
        },
        "note": (
            "Projection uses measured overlay-localhost gap as network+transfer "
            "cost and replaces localhost NumPy worker time with measured "
            "fused_xA+cuBLAS_B CUDA backend time. It is a target estimate for "
            "the next persistent CUDA worker, not an end-to-end measurement."
        ),
        "rows": projections,
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output)}, sort_keys=True))
    for row in projections:
        print(json.dumps({
            "batch": row["batch"],
            "policy": row["policy"],
            "observed_ms": row["observed_overlay_mean_rtt_ms"],
            "projected_ms": row["projected_overlay_mean_rtt_ms"],
            "reduction_ms": row["projected_reduction_ms"],
            "reduction_ratio": row["projected_reduction_ratio"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()
