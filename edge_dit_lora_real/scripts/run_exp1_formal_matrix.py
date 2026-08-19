#!/usr/bin/env python3
"""Run the measured Exp1 30-request burst and batch-size matrix in Docker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment_common import RAW_ROOT, utc_timestamp, write_json


RESIDENT_COUNTS = (0, 2, 8, 16, 24, 31)
BATCH_SIZES = (1, 2, 3, 4, 5, 6)


def _child_command(
    args: argparse.Namespace,
    resident_count: int,
    batch_size: int,
    device: str | None,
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
        "30",
        "--resident-lora-count",
        str(resident_count),
        "--resident-gpu-lora-count",
        str(args.gpu_lora_slots if resident_count else 0),
        "--warmup-runs",
        "0",
        "--measured-runs",
        "1",
        "--lora-wave-count",
        "1",
        "--run-id",
        run_id,
    ]
    if device is not None:
        command.extend(["--devices", device])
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
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-id", default=f"exp1_formal_{utc_timestamp()}")
    parser.add_argument("--gpu-lora-slots", type=int, default=6)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("adapters/derived/edge_replay_cloud_catalog"),
    )
    parser.add_argument(
        "--resident-counts",
        nargs="+",
        type=int,
        default=list(RESIDENT_COUNTS),
        help="Subset of formal N values for a failed-cell repair run.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=list(BATCH_SIZES),
        help="Subset of formal batch values for a failed-cell repair run.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument(
        "--parallel-cells",
        type=int,
        default=1,
        help="Must remain one: concurrent standalone Omni engines are unsupported.",
    )
    parser.add_argument(
        "--devices",
        nargs="*",
        help="One CUDA device per parallel cell, e.g. --devices 0 1 2 3.",
    )
    args = parser.parse_args()
    if args.gpu_lora_slots < 2:
        raise ValueError("Exp1 mixed-LoRA cells require at least two GPU slots")
    if args.parallel_cells != 1:
        raise ValueError(
            "formal Exp1 requires --parallel-cells 1: concurrent standalone "
            "Omni engines fail worker initialization in this runtime"
        )
    if args.devices is not None and len(args.devices) != 1:
        raise ValueError("sequential formal Exp1 accepts exactly one CUDA device")
    if any(count not in RESIDENT_COUNTS for count in args.resident_counts):
        raise ValueError(f"resident counts must be drawn from {RESIDENT_COUNTS}")
    if any(batch_size not in BATCH_SIZES for batch_size in args.batch_sizes):
        raise ValueError(f"batch sizes must be drawn from {BATCH_SIZES}")

    matrix_dir = RAW_ROOT / "exp1_formal" / args.matrix_id
    matrix_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "experiment": "Exp1 formal 30-request burst x batch sweep",
        "matrix_id": args.matrix_id,
        "execution_location": "cloud_docker",
        "arrival": "barrier burst; one omni.generate call submits 30 requests",
        "resident_counts": args.resident_counts,
        "batch_sizes": args.batch_sizes,
        "client_concurrency": 30,
        "gpu_lora_slots_limit": args.gpu_lora_slots,
        "warmup_runs": 0,
        "measured_runs": 1,
        "cells": [],
    }
    for resident_count in args.resident_counts:
        for batch_size in args.batch_sizes:
            device = (
                args.devices[len(manifest["cells"]) % len(args.devices)]
                if args.devices
                else None
            )
            gpu_lora_slots = min(resident_count, args.gpu_lora_slots)
            command = _child_command(args, resident_count, batch_size, device)
            slot_argument_index = command.index("--resident-gpu-lora-count") + 1
            command[slot_argument_index] = str(gpu_lora_slots)
            cell: dict[str, Any] = {
                "resident_lora_count": resident_count,
                "configured_max_batch_size": batch_size,
                "run_id": f"{args.matrix_id}_n{resident_count}_b{batch_size}",
                "command": command,
                "device": device,
                "resident_gpu_lora_count": gpu_lora_slots,
                "return_code": None,
                "result_path": None,
            }
            manifest["cells"].append(cell)
    write_json(matrix_dir / "matrix_manifest.json", manifest)

    log_dir = matrix_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    def run_cell(cell: dict[str, Any]) -> tuple[dict[str, Any], int]:
        log_path = log_dir / f"{cell['run_id']}.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(
                cell["command"],
                check=False,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        cell["log_path"] = str(log_path)
        return cell, completed.returncode

    if args.execute:
        with ThreadPoolExecutor(max_workers=args.parallel_cells) as executor:
            futures = [executor.submit(run_cell, cell) for cell in manifest["cells"]]
            for future in as_completed(futures):
                cell, return_code = future.result()
                cell["return_code"] = return_code
                run_dir = (
                    RAW_ROOT
                    / "c_peak"
                    / cell["run_id"]
                    / "all_cloud"
                    / f"client_30_batch_{cell['configured_max_batch_size']}"
                )
                result_path = run_dir / "result.json"
                if result_path.is_file():
                    cell["result_path"] = str(result_path)
                write_json(matrix_dir / "matrix_manifest.json", manifest)
                if return_code and not args.continue_on_error:
                    raise SystemExit(return_code)
    else:
        for cell in manifest["cells"]:
            run_dir = (
                RAW_ROOT
                / "c_peak"
                / cell["run_id"]
                / "all_cloud"
                / f"client_30_batch_{cell['configured_max_batch_size']}"
            )
            result_path = run_dir / "result.json"
            if result_path.is_file():
                cell["result_path"] = str(result_path)
    write_json(matrix_dir / "matrix_manifest.json", manifest)
    print(matrix_dir / "matrix_manifest.json")


if __name__ == "__main__":
    main()
