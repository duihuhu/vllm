#!/usr/bin/env python3
"""Run Exp4 multi-GPU All-Cloud versus Offload-Equivalent capacity sweeps.

The Offload-Equivalent arm is explicitly a Cloud-HBM capacity-isolation
baseline. It removes Cloud LoRA residency but does not claim remote LoRA
compute or Cloud-Edge end-to-end latency.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment_common import RAW_ROOT, utc_timestamp, write_json


TOPOLOGIES: dict[str, dict[str, Any]] = {
    "DP4": {
        "num_replicas": 4,
        "tensor_parallel_size": 1,
        "data_parallel_size": 1,
        "devices": "0,1,2,3",
    },
    "TP2DP2": {
        "num_replicas": 1,
        "tensor_parallel_size": 2,
        "data_parallel_size": 2,
        "devices": "0,1,2,3",
    },
}
PLACEMENTS = ("all_cloud", "offload_equivalent")


def _result_path(run_id: str, placement: str, concurrency: int, batch: int) -> Path:
    return (
        RAW_ROOT
        / "c_peak"
        / run_id
        / placement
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


def _base_only_count(args: argparse.Namespace, concurrency: int) -> int:
    """Keep the default 8:24 workload mix proportional for C_peak points."""
    return round(
        args.base_only_request_count
        * concurrency
        / args.batch_search_concurrency
    )


def _minimum_distinct_loras(
    args: argparse.Namespace, concurrency: int, base_only_count: int
) -> int:
    """Require all feasible working-set IDs, including the C=1 baseline."""
    return min(args.mixed_lora_working_set, concurrency - base_only_count)


def _command(
    args: argparse.Namespace,
    topology_name: str,
    placement: str,
    phase: str,
    batch: int,
    concurrency: int,
    warmup_runs: int,
    measured_runs: int,
) -> tuple[str, list[str], int]:
    topology = TOPOLOGIES[topology_name]
    run_id = (
        f"{args.matrix_id}_{topology_name.lower()}_{placement}_{phase}"
        f"_b{batch}_c{concurrency}"
    )
    base_only_count = _base_only_count(args, concurrency)
    minimum_distinct_loras = _minimum_distinct_loras(
        args, concurrency, base_only_count
    )
    command = [
        sys.executable,
        "scripts/run_real_batch_gate.py",
        "--mode",
        placement,
        "--offload-execution-mode",
        "memory_only",
        "--batch-size",
        str(batch),
        "--configured-max-batch-size",
        str(batch),
        "--client-concurrency",
        str(concurrency),
        "--base-only-request-count",
        str(base_only_count),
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
        str(warmup_runs),
        "--measured-runs",
        str(measured_runs),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--run-id",
        run_id,
    ]
    if placement == "all_cloud":
        command.extend(
            [
                "--resident-lora-count",
                str(args.resident_lora_count),
                "--resident-gpu-lora-count",
                str(args.resident_gpu_lora_count),
                "--mixed-lora-batch",
                "--mixed-lora-working-set",
                str(args.mixed_lora_working_set),
                "--minimum-distinct-lora-requests",
                str(minimum_distinct_loras),
                "--mixed-lora-catalog",
                str(args.catalog),
            ]
        )
    return run_id, command, base_only_count


def _find_cell(manifest: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    for cell in manifest["cells"]:
        if cell.get("run_id") == run_id:
            return cell
    return None


def _run_cell(
    manifest: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
    topology_name: str,
    placement: str,
    phase: str,
    batch: int,
    concurrency: int,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    run_id, command, base_only_count = _command(
        args,
        topology_name,
        placement,
        phase,
        batch,
        concurrency,
        warmup_runs,
        measured_runs,
    )
    minimum_distinct_loras = _minimum_distinct_loras(
        args, concurrency, base_only_count
    )
    result_path = _result_path(run_id, placement, concurrency, batch)
    cell = _find_cell(manifest, run_id)
    if cell is None:
        cell = {
            "topology": topology_name,
            "placement": placement,
            "phase": phase,
            "configured_max_batch_size": batch,
            "client_concurrency": concurrency,
            "base_only_request_count": base_only_count,
            "logical_lora_request_count": concurrency - base_only_count,
            "minimum_distinct_lora_requests": minimum_distinct_loras,
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
            "run_id": run_id,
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
        cell["all_measured_success"] = result.get("all_measured_success") is True
    elif args.execute:
        cell["return_code"] = subprocess.run(command, check=False).returncode
        result = _load_result(result_path)
        if result is not None:
            cell["result_path"] = str(result_path)
            cell["all_measured_success"] = result.get("all_measured_success") is True
    write_json(manifest_path, manifest)
    return cell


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
        "experiment": "Exp4 multi-GPU placement capacity and concurrency matrix",
        "matrix_id": args.matrix_id,
        "execution_location": "cloud_docker",
        "workload": {
            "arrival": "barrier burst",
            "resolution": [args.width, args.height],
            "num_inference_steps": args.num_inference_steps,
            "batch_search_concurrency": args.batch_search_concurrency,
            "base_only_request_count_at_batch_search_concurrency": (
                args.base_only_request_count
            ),
            "logical_lora_request_count_at_batch_search_concurrency": (
                args.batch_search_concurrency - args.base_only_request_count
            ),
            "concurrency_mix_rule": "base-only count is proportionally rounded",
            "resident_lora_count": args.resident_lora_count,
            "resident_gpu_lora_count": args.resident_gpu_lora_count,
            "active_lora_working_set": args.mixed_lora_working_set,
            "capacity_isolation_note": (
                "Offload-Equivalent is memory_only and does not execute remote "
                "LoRA compute."
            ),
        },
        "topologies": {name: TOPOLOGIES[name] for name in args.topologies},
        "placements": args.placements,
        "batch_candidates": args.batch_candidates,
        "concurrency_candidates": args.concurrency_candidates,
        "search_warmup_runs": args.search_warmup_runs,
        "search_measured_runs": args.search_measured_runs,
        "selected_warmup_runs": args.selected_warmup_runs,
        "selected_measured_runs": args.selected_measured_runs,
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
        "--placements",
        nargs="+",
        choices=PLACEMENTS,
        default=list(PLACEMENTS),
    )
    parser.add_argument(
        "--batch-candidates",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6, 8],
    )
    parser.add_argument(
        "--concurrency-candidates",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 12, 16, 24, 32],
    )
    parser.add_argument("--batch-search-concurrency", type=int, default=32)
    parser.add_argument("--base-only-request-count", type=int, default=8)
    parser.add_argument("--resident-lora-count", type=int, default=10)
    parser.add_argument("--resident-gpu-lora-count", type=int, default=6)
    parser.add_argument("--mixed-lora-working-set", type=int, default=10)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("adapters/derived/edge_replay_cloud_catalog_31"),
    )
    parser.add_argument(
        "--search-warmup-runs",
        type=int,
        default=2,
        help="Warmup trials for each B/C screening point.",
    )
    parser.add_argument(
        "--search-measured-runs",
        type=int,
        default=1,
        help="Real measured trials for each B/C screening point.",
    )
    parser.add_argument(
        "--selected-warmup-runs",
        type=int,
        default=2,
        help="Warmup trials for the selected Bmax/Cpeak point.",
    )
    parser.add_argument(
        "--selected-measured-runs",
        type=int,
        default=5,
        help="Formal measured trials for the selected Bmax/Cpeak point.",
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resident_gpu_lora_count >= args.resident_lora_count:
        raise ValueError("Exp4 requires resident GPU slots below the LoRA catalog")
    if args.mixed_lora_working_set < 2:
        raise ValueError("Exp4 requires at least two active LoRAs")
    if args.mixed_lora_working_set > args.resident_lora_count:
        raise ValueError("active LoRA working set exceeds resident catalog")
    if args.batch_search_concurrency < args.mixed_lora_working_set:
        raise ValueError("batch-search concurrency must cover the active LoRA set")
    if not 0 <= args.base_only_request_count <= args.batch_search_concurrency:
        raise ValueError("base-only count must fit within batch-search concurrency")
    if args.search_warmup_runs < 0 or args.selected_warmup_runs < 0:
        raise ValueError("warmup run counts cannot be negative")
    if args.search_measured_runs < 1 or args.selected_measured_runs < 1:
        raise ValueError("measured run counts must be positive")
    if args.matrix_id is None:
        args.matrix_id = f"exp4_multigpu_placement_{utc_timestamp()}"

    output_dir = RAW_ROOT / "exp4_multigpu_placement" / args.matrix_id
    manifest_path = output_dir / "matrix_manifest.json"
    manifest = _load_or_create_manifest(args, output_dir, manifest_path)

    for topology_name in args.topologies:
        for placement in args.placements:
            batch_cells = [
                _run_cell(
                    manifest,
                    manifest_path,
                    args,
                    topology_name,
                    placement,
                    "batch_search",
                    batch,
                    args.batch_search_concurrency,
                    args.search_warmup_runs,
                    args.search_measured_runs,
                )
                for batch in args.batch_candidates
            ]
            valid_batches = [
                cell["configured_max_batch_size"]
                for cell in batch_cells
                if cell["all_measured_success"] is True
            ]
            if not args.execute and not valid_batches:
                continue
            selected_batch = max(valid_batches) if valid_batches else None
            concurrency_cells: list[dict[str, Any]] = []
            for concurrency in args.concurrency_candidates:
                if selected_batch is None:
                    cell_key = (
                        f"{args.matrix_id}_{topology_name.lower()}_{placement}_"
                        f"concurrency_search_unavailable_c{concurrency}"
                    )
                    if _find_cell(manifest, cell_key) is None:
                        manifest["cells"].append(
                            {
                                "run_id": cell_key,
                                "topology": topology_name,
                                "placement": placement,
                                "phase": "concurrency_search",
                                "configured_max_batch_size": None,
                                "client_concurrency": concurrency,
                                "skipped_reason": "no stable batch-search cell",
                            }
                        )
                        write_json(manifest_path, manifest)
                    continue
                concurrency_cells.append(
                    _run_cell(
                        manifest,
                        manifest_path,
                        args,
                        topology_name,
                        placement,
                        "concurrency_search",
                        selected_batch,
                        concurrency,
                        args.search_warmup_runs,
                        args.search_measured_runs,
                    )
                )
            valid_concurrency = [
                cell["client_concurrency"]
                for cell in concurrency_cells
                if cell["all_measured_success"] is True
            ]
            if selected_batch is not None and valid_concurrency:
                _run_cell(
                    manifest,
                    manifest_path,
                    args,
                    topology_name,
                    placement,
                    "final_selected",
                    selected_batch,
                    max(valid_concurrency),
                    args.selected_warmup_runs,
                    args.selected_measured_runs,
                )
    print(manifest_path)


if __name__ == "__main__":
    main()
