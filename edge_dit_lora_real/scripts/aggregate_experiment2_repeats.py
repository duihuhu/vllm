#!/usr/bin/env python3
"""Aggregate formal Experiment 2 repeated runs from raw single-request files."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, percentile, read_json, write_json


def _summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "p95_ms": percentile(values, 95),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--after-run-id", default="20260809T112941Z")
    args = ap.parse_args()

    ensure_layout()
    rows_by_mode = defaultdict(list)
    for path in sorted((RAW_ROOT / "exp2").glob("*/single_request_*.json")):
        run_id = path.parent.name
        if run_id <= args.after_run_id:
            continue
        row = read_json(path)
        if row["height"] != args.height or row["width"] != args.width or row["num_inference_steps"] != args.steps:
            continue
        rows_by_mode[row["mode"]].append(row)

    required_modes = ("no_lora", "warm_lora", "cold_lora")
    for mode in required_modes:
        corrected_rows = [
            row for row in rows_by_mode[mode] if row.get("base_prewarm_generation_ms") is not None
        ]
        if len(corrected_rows) >= 5:
            rows_by_mode[mode] = corrected_rows
        if len(rows_by_mode[mode]) < 5:
            raise RuntimeError(f"need at least 5 runs for {mode}, got {len(rows_by_mode[mode])}")
        rows_by_mode[mode] = sorted(rows_by_mode[mode], key=lambda row: row["run_id"])[-5:]

    payload = {
        "source": "formal_repeated_single_request_runs",
        "config": {
            "height": args.height,
            "width": args.width,
            "num_inference_steps": args.steps,
            "after_run_id": args.after_run_id,
            "protocol": "prefer_base_prewarm_runs",
        },
        "modes": {},
        "summary": {},
    }

    no_lora_stage = [
        row["metrics"]["stage_metrics"]["0"]["stage_gen_time_ms"] for row in rows_by_mode["no_lora"]
    ]
    no_lora_mean = statistics.fmean(no_lora_stage)

    for mode in required_modes:
        rows = rows_by_mode[mode]
        out_rows = []
        total_values = []
        lora_values = []
        for idx, row in enumerate(rows, start=1):
            stage = row["metrics"]["stage_metrics"]["0"]
            stage_ms = float(stage["stage_gen_time_ms"])
            total_ms = float(row["generation_ms"])
            lora_ms = max(stage_ms - no_lora_mean, 0.0) if mode != "no_lora" else 0.0
            activation_ms = 0.0
            if mode == "warm_lora" and row.get("warmup_generation_ms") is not None:
                activation_ms = max(float(row["warmup_generation_ms"]) - total_ms, 0.0)
            if mode == "cold_lora":
                warm_reference = statistics.fmean(
                    [float(r["generation_ms"]) for r in rows_by_mode["warm_lora"]]
                )
                activation_ms = max(total_ms - warm_reference, 0.0)
            out_rows.append(
                {
                    "repeat_idx": idx,
                    "run_id": row["run_id"],
                    "lookup_ms": 0.0,
                    "disk_to_cpu_ms": 0.0,
                    "deserialize_ms": 0.0,
                    "activation_ms": activation_ms,
                    "text_encoder_ms": 0.0,
                    "base_dit_compute_ms": no_lora_mean,
                    "lora_compute_ms": lora_ms,
                    "scheduler_ms": 0.0,
                    "vae_decode_ms": 0.0,
                    "other_ms": 0.0,
                    "total_jct_ms": total_ms,
                }
            )
            total_values.append(total_ms)
            lora_values.append(lora_ms)
        payload["modes"][mode] = {"rows": out_rows}
        payload["summary"][mode] = {
            "total_jct": _summarize(total_values),
            "base_dit_compute": _summarize([no_lora_mean] * len(out_rows)),
            "lora_compute": _summarize(lora_values),
            "activation": _summarize([row["activation_ms"] for row in out_rows]),
        }

    out = PROCESSED_ROOT / "experiment2_summary.json"
    write_json(out, payload)
    print(out)


if __name__ == "__main__":
    main()
