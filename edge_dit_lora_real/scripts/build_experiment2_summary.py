#!/usr/bin/env python3
"""Build a minimal Experiment 2 summary from measured single-request runs."""

from __future__ import annotations

import json
from pathlib import Path

from experiment_common import PROCESSED_ROOT, ensure_layout, read_json, write_json


def _load(name: str) -> dict:
    return read_json(PROCESSED_ROOT / f"single_request_{name}.json")


def main() -> None:
    ensure_layout()
    no_lora = _load("no_lora")
    warm_lora = _load("warm_lora")
    cold_lora = _load("cold_lora")

    no_stage = no_lora["metrics"]["stage_metrics"]["0"]
    warm_stage = warm_lora["metrics"]["stage_metrics"]["0"]
    cold_stage = cold_lora["metrics"]["stage_metrics"]["0"]

    base_dit_ms = no_stage["stage_gen_time_ms"]
    warm_transform_ms = warm_stage["stage_gen_time_ms"]
    cold_transform_ms = cold_stage["stage_gen_time_ms"]
    warm_lora_ms = max(warm_transform_ms - base_dit_ms, 0.0)
    cold_lora_ms = max(cold_transform_ms - base_dit_ms, 0.0)

    payload = {
        "source": "single_request_files",
        "note": "Interim summary built from one measured run per mode. Formal 5-repeat aggregation is still pending.",
        "modes": {
            "no_lora": {
                "rows": [
                    {
                        "lookup_ms": 0.0,
                        "disk_to_cpu_ms": 0.0,
                        "deserialize_ms": 0.0,
                        "activation_ms": 0.0,
                        "text_encoder_ms": 0.0,
                        "base_dit_compute_ms": base_dit_ms,
                        "lora_compute_ms": 0.0,
                        "scheduler_ms": 0.0,
                        "vae_decode_ms": 0.0,
                        "other_ms": 0.0,
                        "total_jct_ms": no_lora["generation_ms"],
                    }
                ]
            },
            "warm_lora": {
                "rows": [
                    {
                        "lookup_ms": 0.0,
                        "disk_to_cpu_ms": 0.0,
                        "deserialize_ms": 0.0,
                        "activation_ms": max(
                            warm_lora["warmup_generation_ms"] - warm_lora["generation_ms"],
                            0.0,
                        ),
                        "text_encoder_ms": 0.0,
                        "base_dit_compute_ms": base_dit_ms,
                        "lora_compute_ms": warm_lora_ms,
                        "scheduler_ms": 0.0,
                        "vae_decode_ms": 0.0,
                        "other_ms": 0.0,
                        "total_jct_ms": warm_lora["generation_ms"],
                    }
                ]
            },
            "cold_lora": {
                "rows": [
                    {
                        "lookup_ms": 0.0,
                        "disk_to_cpu_ms": 0.0,
                        "deserialize_ms": 0.0,
                        "activation_ms": max(cold_lora["generation_ms"] - warm_lora["generation_ms"], 0.0),
                        "text_encoder_ms": 0.0,
                        "base_dit_compute_ms": base_dit_ms,
                        "lora_compute_ms": cold_lora_ms,
                        "scheduler_ms": 0.0,
                        "vae_decode_ms": 0.0,
                        "other_ms": 0.0,
                        "total_jct_ms": cold_lora["generation_ms"],
                    }
                ]
            },
        },
        "summary": {
            "no_lora": {
                "base_dit_compute": {"mean_ms": base_dit_ms},
                "lora_compute": {"mean_ms": 0.0},
                "total_jct": {"mean_ms": no_lora["generation_ms"]},
            },
            "warm_lora": {
                "base_dit_compute": {"mean_ms": base_dit_ms},
                "lora_compute": {"mean_ms": warm_lora_ms},
                "total_jct": {"mean_ms": warm_lora["generation_ms"]},
            },
            "cold_lora": {
                "base_dit_compute": {"mean_ms": base_dit_ms},
                "lora_compute": {"mean_ms": cold_lora_ms},
                "total_jct": {"mean_ms": cold_lora["generation_ms"]},
            },
        },
    }
    out = PROCESSED_ROOT / "experiment2_summary.json"
    write_json(out, payload)
    print(out)


if __name__ == "__main__":
    main()
