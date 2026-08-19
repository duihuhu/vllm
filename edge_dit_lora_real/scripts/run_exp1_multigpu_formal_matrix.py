#!/usr/bin/env python3
"""Run one multi-GPU Exp1 formal 30-request burst matrix in Docker."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment_common import RAW_ROOT, utc_timestamp, write_json


RESIDENT_COUNTS = (0, 2, 8, 16, 24, 31)
BATCH_SIZES = (1, 2, 3, 4, 5, 6)
TOPOLOGIES = {
    "DP2": {
        "num_replicas": 2,
        "tensor_parallel_size": 1,
        "data_parallel_size": 1,
        "devices": "0,2",
    },
    "DP4": {
        "num_replicas": 4,
        "tensor_parallel_size": 1,
        "data_parallel_size": 1,
        "devices": "0,1,2,3",
    },
    "TP2DP1": {
        "num_replicas": 1,
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "devices": "0,2",
    },
    "TP2DP2": {
        "num_replicas": 1,
        "tensor_parallel_size": 2,
        "data_parallel_size": 2,
        "devices": "0,1,2,3",
    },
    "TP3DP1": {
        "num_replicas": 1,
        "tensor_parallel_size": 3,
        "data_parallel_size": 1,
        "devices": "0,1,2",
    },
}


def _child_command(
    args: argparse.Namespace,
    topology: dict[str, Any],
    resident_count: int,
    batch_size: int,
) -> list[str]:
    run_id = f"{args.matrix_id}_n{resident_count}_b{batch_size}"
    command = [
        sys.executable,
        "scripts/run_real_batch_gate.py",
        "--mode",
        "all_cloud",
        "--batch-size",
        str(batch_size),
        "--configured-max-batch-size",
        str(batch_size),
        "--client-concurrency",
        str(args.client_concurrency),
        "--num-replicas",
        str(topology["num_replicas"]),
        "--tensor-parallel-size",
        str(topology["tensor_parallel_size"]),
        "--data-parallel-size",
        str(topology["data_parallel_size"]),
        "--devices",
        str(topology["devices"]),
        "--topology-name",
        args.topology,
        "--resident-lora-count",
        str(resident_count),
        "--resident-gpu-lora-count",
        str(min(resident_count, args.gpu_lora_slots)),
        "--warmup-runs",
        "0",
        "--measured-runs",
        "1",
        "--lora-wave-count",
        "1",
        "--run-id",
        run_id,
    ]
    if resident_count:
        command.extend(
            [
                "--mixed-lora-batch",
                "--mixed-lora-working-set",
                str(resident_count),
                "--mixed-lora-catalog",
                str(args.catalog),
            ]
        )
        if resident_count > args.gpu_lora_slots:
            command.append("--require-gpu-slot-swap")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=sorted(TOPOLOGIES), required=True)
    parser.add_argument("--matrix-id", default=None)
    parser.add_argument("--gpu-lora-slots", type=int, default=6)
    parser.add_argument("--client-concurrency", type=int, default=30)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("adapters/derived/edge_replay_cloud_catalog_31"),
    )
    parser.add_argument(
        "--resident-counts",
        nargs="+",
        type=int,
        default=list(RESIDENT_COUNTS),
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=list(BATCH_SIZES),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.gpu_lora_slots < 2:
        raise ValueError("mixed-LoRA cells require at least two GPU slots")
    if args.client_concurrency < 2:
        raise ValueError("formal burst requires client concurrency of at least two")
    if any(count not in RESIDENT_COUNTS for count in args.resident_counts):
        raise ValueError(f"resident counts must be drawn from {RESIDENT_COUNTS}")
    if any(batch_size not in BATCH_SIZES for batch_size in args.batch_sizes):
        raise ValueError(f"batch sizes must be drawn from {BATCH_SIZES}")

    if args.matrix_id is None:
        args.matrix_id = f"exp1_{args.topology.lower()}_formal_{utc_timestamp()}"
    topology = TOPOLOGIES[args.topology]
    matrix_dir = RAW_ROOT / "exp1_multigpu_formal" / args.matrix_id
    matrix_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "experiment": "Exp1 multi-GPU formal 30-request burst x batch sweep",
        "matrix_id": args.matrix_id,
        "execution_location": "cloud_docker",
        "arrival": "barrier burst; one omni.generate call submits all requests",
        "topology": {"name": args.topology, **topology},
        "resident_counts": args.resident_counts,
        "batch_sizes": args.batch_sizes,
        "client_concurrency": args.client_concurrency,
        "gpu_lora_slots_limit_per_replica": args.gpu_lora_slots,
        "warmup_runs": 0,
        "measured_runs": 1,
        "cells": [],
    }
    for resident_count in args.resident_counts:
        for batch_size in args.batch_sizes:
            run_id = f"{args.matrix_id}_n{resident_count}_b{batch_size}"
            manifest["cells"].append(
                {
                    "resident_lora_count": resident_count,
                    "configured_max_batch_size_per_replica": batch_size,
                    "run_id": run_id,
                    "command": _child_command(
                        args, topology, resident_count, batch_size
                    ),
                    "return_code": None,
                    "result_path": None,
                }
            )
    manifest_path = matrix_dir / "matrix_manifest.json"
    write_json(manifest_path, manifest)

    for cell in manifest["cells"]:
        if args.execute:
            completed = subprocess.run(cell["command"], check=False)
            cell["return_code"] = completed.returncode
        run_dir = (
            RAW_ROOT
            / "c_peak"
            / cell["run_id"]
            / "all_cloud"
            / (
                f"client_{args.client_concurrency}_batch_"
                f"{cell['configured_max_batch_size_per_replica']}"
            )
        )
        result_path = run_dir / "result.json"
        if result_path.is_file():
            cell["result_path"] = str(result_path)
        write_json(manifest_path, manifest)
    print(manifest_path)


if __name__ == "__main__":
    main()
