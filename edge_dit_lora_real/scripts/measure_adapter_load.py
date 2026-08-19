#!/usr/bin/env python3
"""Measure adapter load and H2D activation overhead for Exp1 calibration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from safetensors.torch import load_file

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, read_json, utc_timestamp, write_json


def _measure_once(payload_path: Path, device: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    weights = load_file(str(payload_path))
    load_ms = (time.perf_counter() - t0) * 1000.0
    hbm_bytes = 0
    h2d_ms = None
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        dev_weights = {}
        for key, tensor in weights.items():
            dev_weights[key] = tensor.to(device=device, non_blocking=False)
            hbm_bytes += dev_weights[key].numel() * dev_weights[key].element_size()
        torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t1) * 1000.0
        del dev_weights
        torch.cuda.empty_cache()
    else:
        for tensor in weights.values():
            hbm_bytes += tensor.numel() * tensor.element_size()
    del weights
    return {
        "load_ms": load_ms,
        "cpu_to_gpu_ms": h2d_ms,
        "hbm_bytes": hbm_bytes,
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=PROCESSED_ROOT / "lora_manifest.json",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    ensure_layout()
    manifest = read_json(args.manifest)
    families: dict[str, dict[str, Any]] = {}
    for entry in manifest["entries"]:
        src = entry["source_adapter"]
        families.setdefault(src, entry)
    run_id = utc_timestamp()
    rows = []
    for source_adapter, entry in sorted(families.items()):
        payload_path = Path(entry["payload_path"])
        load_values: list[float] = []
        h2d_values: list[float] = []
        hbm_bytes = None
        for _ in range(args.repeats):
            sample = _measure_once(payload_path, args.device)
            load_values.append(float(sample["load_ms"]))
            if sample["cpu_to_gpu_ms"] is not None:
                h2d_values.append(float(sample["cpu_to_gpu_ms"]))
            hbm_bytes = int(sample["hbm_bytes"])
        rows.append(
            {
                "source_adapter": source_adapter,
                "structure_family": entry["structure_family"],
                "format_family": entry["format_family"],
                "payload_path": str(payload_path),
                "file_size_bytes": int(entry["file_size_bytes"]),
                "parameter_count": int(entry["parameter_count"]),
                "repeats": int(args.repeats),
                "load_ms": summarize(load_values),
                "cpu_to_gpu_ms": summarize(h2d_values) if h2d_values else None,
                "hbm_bytes": hbm_bytes,
            }
        )
    payload = {"run_id": run_id, "device": args.device, "rows": rows}
    raw_path = RAW_ROOT / "exp1" / run_id / "adapter_load_measurements.json"
    processed_path = PROCESSED_ROOT / "adapter_load_measurements.json"
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    print(processed_path)


if __name__ == "__main__":
    main()
