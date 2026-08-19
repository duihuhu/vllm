#!/usr/bin/env python3
"""Build a self-consistent Experiment 2 breakdown from measured artifacts."""

from __future__ import annotations

import statistics
from pathlib import Path

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, read_json, write_json


def _latest_rows(mode: str, count: int = 5) -> list[dict]:
    rows = []
    pattern = f"single_request_{mode}.json"
    for path in sorted((RAW_ROOT / "exp2").glob(f"*/{pattern}")):
        rows.append(read_json(path))
    corrected_rows = [row for row in rows if row.get("base_prewarm_generation_ms") is not None]
    if len(corrected_rows) >= count:
        rows = corrected_rows
    if len(rows) < count:
        raise RuntimeError(f"need at least {count} rows for mode={mode}, got {len(rows)}")
    rows.sort(key=lambda row: row["run_id"])
    return rows[-count:]


def _mean(values: list[float]) -> float:
    return statistics.fmean(values)


def _stage_gen_ms(row: dict) -> float:
    return float(row["metrics"]["stage_metrics"]["0"]["stage_gen_time_ms"])


def main() -> None:
    ensure_layout()
    summary = read_json(PROCESSED_ROOT / "experiment2_summary.json")
    adapter_loads = read_json(PROCESSED_ROOT / "adapter_load_measurements.json")
    adapter_row = next(
        row for row in adapter_loads["rows"] if row["source_adapter"] == "zimage_distill_patch"
    )

    no_rows = _latest_rows("no_lora")
    warm_rows = _latest_rows("warm_lora")
    cold_rows = _latest_rows("cold_lora")

    no_total = _mean([float(row["generation_ms"]) for row in no_rows])
    warm_total = _mean([float(row["generation_ms"]) for row in warm_rows])
    cold_total = _mean([float(row["generation_ms"]) for row in cold_rows])

    no_stage = _mean([_stage_gen_ms(row) for row in no_rows])
    warm_stage = _mean([_stage_gen_ms(row) for row in warm_rows])
    cold_stage = _mean([_stage_gen_ms(row) for row in cold_rows])

    warm_activation_total = _mean(
        [
            max(float(row["warmup_generation_ms"]) - float(row["generation_ms"]), 0.0)
            for row in warm_rows
        ]
    )
    cold_minus_warm = max(cold_total - warm_total, 0.0)
    stage_cold_minus_warm = max(cold_stage - warm_stage, 0.0)
    adapter_load_ms = float(adapter_row["load_ms"]["mean"])
    cpu_to_gpu_ms = float(adapter_row["cpu_to_gpu_ms"]["mean"])

    payload = {
        "source": "measured_artifact_fusion",
        "note": (
            "This breakdown uses only measured artifacts. Fields that were not directly "
            "observable in the official Cloud runtime are left out rather than imputed."
        ),
        "config": summary.get(
            "config",
            {
                "model": summary.get("model"),
                "lora_dir": summary.get("lora_dir"),
                "device": summary.get("device"),
                "prompt": summary.get("prompt"),
                "height": summary.get("height"),
                "width": summary.get("width"),
                "num_inference_steps": summary.get("num_inference_steps"),
                "guidance_scale": summary.get("guidance_scale"),
                "seed": summary.get("seed"),
                "repeats": summary.get("repeats"),
            },
        ),
        "adapter": {
            "source_adapter": adapter_row["source_adapter"],
            "payload_path": adapter_row["payload_path"],
            "file_size_bytes": int(adapter_row["file_size_bytes"]),
            "hbm_bytes": int(adapter_row["hbm_bytes"]),
            "load_ms_mean": adapter_load_ms,
            "cpu_to_gpu_ms_mean": cpu_to_gpu_ms,
            "repeats": int(adapter_row["repeats"]),
        },
        "measured_breakdown": {
            "no_lora": {
                "request_total_jct_ms_mean": no_total,
                "stage_gen_time_ms_mean": no_stage,
                "non_stage_overhead_ms_mean": max(no_total - no_stage, 0.0),
            },
            "warm_lora": {
                "request_total_jct_ms_mean": warm_total,
                "stage_gen_time_ms_mean": warm_stage,
                "non_stage_overhead_ms_mean": max(warm_total - warm_stage, 0.0),
                "first_activation_extra_ms_mean": warm_activation_total,
            },
            "cold_lora": {
                "request_total_jct_ms_mean": cold_total,
                "stage_gen_time_ms_mean": cold_stage,
                "non_stage_overhead_ms_mean": max(cold_total - cold_stage, 0.0),
                "cold_over_warm_total_delta_ms_mean": cold_minus_warm,
                "cold_over_warm_stage_delta_ms_mean": stage_cold_minus_warm,
                "measured_file_to_cpu_load_ms_mean": adapter_load_ms,
                "measured_cpu_to_gpu_ms_mean": cpu_to_gpu_ms,
                "residual_unexplained_cold_penalty_ms_mean": max(
                    cold_minus_warm - adapter_load_ms - cpu_to_gpu_ms,
                    0.0,
                ),
            },
        },
        "diagnosis": {
            "warm_faster_than_no_lora": warm_total < no_total,
            "interpretation": (
                "The breakdown prefers corrected base-prewarm runs when available. If warm_lora still "
                "measures faster than no_lora, treat that as a residual measurement anomaly rather than "
                "evidence that steady-state LoRA compute is free or negative-cost."
            ),
        },
    }

    out = PROCESSED_ROOT / "experiment2_measured_breakdown.json"
    write_json(out, payload)
    print(out)


if __name__ == "__main__":
    main()
