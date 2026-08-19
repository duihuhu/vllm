#!/usr/bin/env python3
"""Write clean cloud deploy configs for Edge DiT LoRA experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from experiment_common import CONFIGS_ROOT, ensure_layout


def build_base_config(devices: str, inventory_path: str, trace_path: str) -> dict:
    return {
        "pipeline": "z_image",
        "async_chunk": False,
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.9,
                "enforce_eager": True,
                "devices": devices,
                "cache_backend": None,
                "cache_config": None,
                "enable_cache_dit_summary": False,
                "step_execution": True,
                "diffusion_compile_granularity": "regional",
                "diffusion_compile_dynamic": False,
                "dit_lora_overlap_granularity": 3,
                "dit_lora_enable_profiling": True,
                "dit_lora_inventory_path": inventory_path,
                "dit_lora_task_trace_path": trace_path,
                "dit_lora_runtime_debug": False,
                "edge_dit_lora_host": "127.0.0.1",
                "edge_dit_lora_port": 9260,
                "edge_dit_lora_wire_precision": "fp16",
                "edge_dit_lora_fail_closed": True,
                "edge_dit_lora_prefetch_depth": 1,
                "edge_dit_lora_async_timeout_s": 30.0,
                "lora_path": None,
                "max_cpu_loras": 4,
                "default_sampling_params": {"seed": 42},
            }
        ],
        "platforms": {
            "cuda": {
                "stages": [
                    {
                        "stage_id": 0,
                        "devices": devices,
                        "gpu_memory_utilization": 0.9,
                        "enforce_eager": True,
                        "step_execution": True,
                        "dit_lora_overlap_granularity": 3,
                        "dit_lora_enable_profiling": True,
                        "edge_dit_lora_host": "127.0.0.1",
                        "edge_dit_lora_port": 9260,
                    }
                ]
            }
        },
    }


def write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--devices", default="0")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=CONFIGS_ROOT / "cloud",
    )
    args = ap.parse_args()

    ensure_layout()
    out_dir = args.out_dir
    base = build_base_config(
        devices=args.devices,
        inventory_path="/tmp/dit_lora_module_inventory.json",
        trace_path="/tmp/dit_lora_task_trace.json",
    )
    write_yaml(out_dir / "z_image_cloud_clean.yaml", base)


if __name__ == "__main__":
    main()
