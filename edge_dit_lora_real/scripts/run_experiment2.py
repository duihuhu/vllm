#!/usr/bin/env python3
"""Run Experiment 2 via the validated Omni single-request measurement path."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiment_common import PROCESSED_ROOT, RAW_ROOT, ensure_layout, read_json, utc_timestamp, write_json


def _script_path(name: str) -> Path:
    return Path(__file__).resolve().parent / name


def _run_measurement(args: argparse.Namespace, mode: str) -> list[dict]:
    rows = []
    for repeat_idx in range(1, args.repeats + 1):
        cmd = [
            sys.executable,
            str(_script_path('measure_single_request_baseline.py')),
            '--model',
            args.model,
            '--prompt',
            args.prompt,
            '--height',
            str(args.height),
            '--width',
            str(args.width),
            '--num-inference-steps',
            str(args.num_inference_steps),
            '--guidance-scale',
            str(args.guidance_scale),
            '--seed',
            str(args.seed + repeat_idx - 1),
            '--deploy-config',
            str(args.deploy_config),
            '--mode',
            mode,
            '--lora-path',
            str(args.lora_path),
            '--lora-name',
            args.lora_name,
            '--lora-int-id',
            str(args.lora_int_id),
            '--lora-scale',
            str(args.lora_scale),
            '--base-prewarm',
        ]
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
        out_path = Path(completed.stdout.strip().splitlines()[-1])
        row = read_json(out_path)
        row['repeat_idx'] = repeat_idx
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--deploy-config', type=Path, required=True)
    ap.add_argument('--lora-path', type=Path, required=True)
    ap.add_argument('--lora-name', default='zimage_distill_patch')
    ap.add_argument('--lora-int-id', type=int, default=1)
    ap.add_argument('--lora-scale', type=float, default=1.0)
    ap.add_argument('--prompt', default='a detailed studio portrait')
    ap.add_argument('--height', type=int, default=1024)
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--num-inference-steps', type=int, default=9)
    ap.add_argument('--guidance-scale', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--repeats', type=int, default=5)
    args = ap.parse_args()

    ensure_layout()
    run_id = utc_timestamp()
    payload = {
        'run_id': run_id,
        'source': 'measure_single_request_baseline.py',
        'config': {
            'model': args.model,
            'deploy_config': str(args.deploy_config),
            'lora_path': str(args.lora_path),
            'lora_name': args.lora_name,
            'lora_int_id': args.lora_int_id,
            'lora_scale': args.lora_scale,
            'prompt': args.prompt,
            'height': args.height,
            'width': args.width,
            'num_inference_steps': args.num_inference_steps,
            'guidance_scale': args.guidance_scale,
            'seed': args.seed,
            'repeats': args.repeats,
            'base_prewarm': True,
        },
        'modes': {},
    }

    for mode in ('no_lora', 'warm_lora', 'cold_lora'):
        payload['modes'][mode] = {
            'rows': _run_measurement(args, mode),
        }

    raw_path = RAW_ROOT / 'exp2' / run_id / 'experiment2_raw.json'
    processed_path = PROCESSED_ROOT / 'experiment2_summary.json'
    write_json(raw_path, payload)

    subprocess.run([sys.executable, str(_script_path('aggregate_experiment2_repeats.py'))], check=True)
    subprocess.run([sys.executable, str(_script_path('build_experiment2_measured_breakdown.py'))], check=True)

    if PROCESSED_ROOT.joinpath('experiment2_summary.json').exists():
        payload['processed_summary_path'] = str(PROCESSED_ROOT / 'experiment2_summary.json')
    if PROCESSED_ROOT.joinpath('experiment2_measured_breakdown.json').exists():
        payload['processed_breakdown_path'] = str(PROCESSED_ROOT / 'experiment2_measured_breakdown.json')
        write_json(raw_path, payload)

    print(json.dumps({'raw_path': str(raw_path), 'processed_path': str(processed_path)}, indent=2))


if __name__ == '__main__':
    main()
