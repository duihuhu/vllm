#!/usr/bin/env python3
"""Run Exp5 multi-GPU No-LoRA, warm, cold, and offload-equivalent trials.

Each replicate starts a fresh engine process. This preserves the requested
initial GPU-slot state and prevents a preceding cold run from warming a later
measurement.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment_common import RAW_ROOT, utc_timestamp, write_json
from run_exp4_multigpu_placement_matrix import TOPOLOGIES


STATES = ("no_lora", "warm_lora", "cold_lora", "offload_equivalent")


def _result_path(run_id: str, mode: str, concurrency: int, batch: int) -> Path:
    return (
        RAW_ROOT
        / "c_peak"
        / run_id
        / mode
        / f"client_{concurrency}_batch_{batch}"
        / "result.json"
    )


def _load_result(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _command(
    args: argparse.Namespace,
    topology_name: str,
    state: str,
    repeat_index: int,
) -> tuple[str, str, list[str]]:
    topology = TOPOLOGIES[topology_name]
    measured = repeat_index >= args.warmup_replicates
    run_id = (
        f"{args.matrix_id}_{topology_name.lower()}_{state}_"
        f"{'measured' if measured else 'warmup'}_{repeat_index:02d}"
    )
    mode = "offload_equivalent" if state == "offload_equivalent" else "all_cloud"
    command = [
        sys.executable,
        "scripts/run_real_batch_gate.py",
        "--mode",
        mode,
        "--offload-execution-mode",
        "memory_only",
        "--batch-size",
        str(args.batch_size),
        "--configured-max-batch-size",
        str(args.batch_size),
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
        topology_name,
        "--warmup-runs",
        "0",
        "--measured-runs",
        "1",
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--run-id",
        run_id,
    ]
    if state in {"warm_lora", "cold_lora"}:
        adapter_offset = 0 if state == "warm_lora" else args.resident_gpu_lora_count
        command.extend(
            [
                "--resident-lora-count",
                str(args.resident_lora_count),
                "--resident-gpu-lora-count",
                str(args.resident_gpu_lora_count),
                "--mixed-lora-batch",
                "--mixed-lora-working-set",
                str(args.active_lora_working_set),
                "--mixed-lora-catalog",
                str(args.catalog),
                "--lora-adapter-offset",
                str(adapter_offset),
            ]
        )
        if state == "cold_lora":
            command.append("--require-gpu-slot-swap")
    return run_id, mode, command


def _find_cell(manifest: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    for cell in manifest["cells"]:
        if cell.get("run_id") == run_id:
            return cell
    return None


def _load_or_create_manifest(
    args: argparse.Namespace, output_dir: Path, manifest_path: Path
) -> dict[str, Any]:
    if output_dir.exists():
        if not args.resume:
            raise FileExistsError(
                f"{output_dir} already exists; use --resume to continue it"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("matrix_id") != args.matrix_id:
            raise ValueError("resume manifest matrix_id does not match --matrix-id")
        return manifest

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "experiment": "Exp5 multi-GPU controlled LoRA loading-state latency matrix",
        "matrix_id": args.matrix_id,
        "execution_location": "cloud_docker",
        "workload": {
            "resolution": [args.width, args.height],
            "num_inference_steps": args.num_inference_steps,
            "batch_size": args.batch_size,
            "client_concurrency": args.client_concurrency,
            "resident_lora_count": args.resident_lora_count,
            "resident_gpu_lora_count": args.resident_gpu_lora_count,
            "active_lora_working_set": args.active_lora_working_set,
            "warm_definition": (
                "adapter IDs 1..K are preloaded in GPU slots before the request"
            ),
            "cold_definition": (
                "adapter IDs GPU-slots+1..GPU-slots+K start outside GPU slots "
                "and require swap-in"
            ),
            "offload_note": (
                "memory_only capacity-isolation baseline; no remote LoRA compute "
                "is claimed"
            ),
        },
        "topologies": {name: TOPOLOGIES[name] for name in args.topologies},
        "states": args.states,
        "warmup_replicates": args.warmup_replicates,
        "measured_replicates": args.measured_replicates,
        "cells": [],
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-id", default=None)
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=sorted(TOPOLOGIES),
        default=list(TOPOLOGIES),
    )
    parser.add_argument(
        "--states", nargs="+", choices=STATES, default=list(STATES)
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--client-concurrency", type=int, default=32)
    parser.add_argument("--resident-lora-count", type=int, default=10)
    parser.add_argument("--resident-gpu-lora-count", type=int, default=6)
    parser.add_argument("--active-lora-working-set", type=int, default=2)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("adapters/derived/edge_replay_cloud_catalog_31"),
    )
    parser.add_argument("--warmup-replicates", type=int, default=2)
    parser.add_argument("--measured-replicates", type=int, default=5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resident_gpu_lora_count >= args.resident_lora_count:
        raise ValueError("Exp5 requires GPU slots below resident LoRA count")
    if args.active_lora_working_set < 2:
        raise ValueError("Exp5 warm/cold states require at least two LoRAs")
    if (
        args.resident_gpu_lora_count + args.active_lora_working_set
        > args.resident_lora_count
    ):
        raise ValueError("cold adapters must be outside initially preloaded slots")
    if args.client_concurrency < args.active_lora_working_set:
        raise ValueError("client concurrency must cover the active LoRA set")
    if args.warmup_replicates < 0 or args.measured_replicates < 1:
        raise ValueError("Exp5 requires nonnegative warmups and measurements")
    if args.matrix_id is None:
        args.matrix_id = f"exp5_multigpu_warm_cold_{utc_timestamp()}"

    output_dir = RAW_ROOT / "exp5_multigpu_warm_cold" / args.matrix_id
    manifest_path = output_dir / "matrix_manifest.json"
    manifest = _load_or_create_manifest(args, output_dir, manifest_path)
    total_repeats = args.warmup_replicates + args.measured_replicates

    for topology_name in args.topologies:
        for state in args.states:
            for repeat_index in range(total_repeats):
                run_id, mode, command = _command(
                    args, topology_name, state, repeat_index
                )
                result_path = _result_path(
                    run_id, mode, args.client_concurrency, args.batch_size
                )
                cell = _find_cell(manifest, run_id)
                if cell is None:
                    cell = {
                        "topology": topology_name,
                        "state": state,
                        "repeat_index": repeat_index,
                        "is_warmup": repeat_index < args.warmup_replicates,
                        "run_id": run_id,
                        "mode": mode,
                        "command": command,
                        "return_code": None,
                        "result_path": None,
                        "all_measured_success": None,
                    }
                    manifest["cells"].append(cell)
                    write_json(manifest_path, manifest)
                elif cell.get("command") != command:
                    raise ValueError(f"existing cell command mismatch for {run_id}")

                result = _load_result(result_path)
                if result is not None:
                    cell["result_path"] = str(result_path)
                    cell["all_measured_success"] = (
                        result.get("all_measured_success") is True
                    )
                elif args.execute:
                    cell["return_code"] = subprocess.run(
                        command, check=False
                    ).returncode
                    result = _load_result(result_path)
                    if result is not None:
                        cell["result_path"] = str(result_path)
                        cell["all_measured_success"] = (
                            result.get("all_measured_success") is True
                        )
                write_json(manifest_path, manifest)
    print(manifest_path)


if __name__ == "__main__":
    main()
