#!/usr/bin/env python3
"""Merge validated Exp1 formal-burst cells from multiple source manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment_common import write_json


EXPECTED_RESIDENT_COUNTS = (0, 2, 8, 16, 24, 31)
EXPECTED_BATCH_SIZES = (1, 2, 3, 4, 5, 6)


def _load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_cells(
    manifest: dict[str, Any],
    source_path: Path,
    resident_counts: set[int],
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for original_cell in manifest["cells"]:
        resident_count = int(original_cell["resident_lora_count"])
        if resident_count not in resident_counts:
            continue
        cell = dict(original_cell)
        cell["source_manifest"] = str(source_path)
        cell["source_matrix_id"] = manifest["matrix_id"]
        cells.append(cell)
    return cells


def _validate_cells(cells: list[dict[str, Any]]) -> None:
    observed = {
        (int(cell["resident_lora_count"]), int(cell["configured_max_batch_size"]))
        for cell in cells
    }
    expected = {
        (resident_count, batch_size)
        for resident_count in EXPECTED_RESIDENT_COUNTS
        for batch_size in EXPECTED_BATCH_SIZES
    }
    if observed != expected or len(cells) != len(expected):
        missing = sorted(expected - observed)
        duplicates = len(cells) - len(observed)
        raise ValueError(
            "combined matrix must contain each formal cell exactly once; "
            f"missing={missing}, duplicate_count={duplicates}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_manifest", type=Path)
    parser.add_argument("repair_manifest", type=Path)
    parser.add_argument("output_manifest", type=Path)
    args = parser.parse_args()

    first_manifest = _load_manifest(args.first_manifest)
    repair_manifest = _load_manifest(args.repair_manifest)
    for field in ("arrival", "client_concurrency", "measured_runs", "warmup_runs"):
        if first_manifest.get(field) != repair_manifest.get(field):
            raise ValueError(f"source manifests disagree on {field}")

    cells = _selected_cells(first_manifest, args.first_manifest, {0, 2, 8})
    cells.extend(_selected_cells(repair_manifest, args.repair_manifest, {16, 24, 31}))
    cells.sort(
        key=lambda cell: (
            int(cell["resident_lora_count"]),
            int(cell["configured_max_batch_size"]),
        )
    )
    _validate_cells(cells)

    write_json(
        args.output_manifest,
        {
            "experiment": "exp1_formal_burst_combined",
            "matrix_id": args.output_manifest.parent.name,
            "execution_location": "cloud_docker_vllm_env",
            "arrival": first_manifest["arrival"],
            "client_concurrency": first_manifest["client_concurrency"],
            "measured_runs": first_manifest["measured_runs"],
            "warmup_runs": first_manifest["warmup_runs"],
            "resident_counts": list(EXPECTED_RESIDENT_COUNTS),
            "batch_sizes": list(EXPECTED_BATCH_SIZES),
            "gpu_lora_slots_limit": 6,
            "source_manifests": [
                {
                    "path": str(args.first_manifest),
                    "matrix_id": first_manifest["matrix_id"],
                    "included_resident_counts": [0, 2, 8],
                },
                {
                    "path": str(args.repair_manifest),
                    "matrix_id": repair_manifest["matrix_id"],
                    "included_resident_counts": [16, 24, 31],
                },
            ],
            "cells": cells,
        },
    )
    print(args.output_manifest)


if __name__ == "__main__":
    main()
