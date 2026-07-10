#!/usr/bin/env python3
"""Run real LoRA quality ablations from a manifest.

The manifest lets us queue medium/large LoRA experiments once the base model
and PEFT adapter snapshots are available locally.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def load_manifest(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        experiments = data.get("experiments")
    else:
        experiments = data
    if not isinstance(experiments, list):
        raise ValueError("manifest must be a list or contain an experiments list")
    return experiments


def require_path(value: object, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    return path


def validate_experiment(exp: dict[str, object]) -> None:
    require_path(exp.get("model"), "model")
    adapter = require_path(exp.get("adapter"), "adapter")
    require_path(exp.get("prompts"), "prompts")
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"adapter_config.json missing in {adapter}")
    if not isinstance(exp.get("name"), str) or not exp["name"]:
        raise ValueError("name must be a non-empty string")
    if not isinstance(exp.get("target"), str) or not exp["target"]:
        raise ValueError("target must be a non-empty string")


def run_one(args: argparse.Namespace, exp: dict[str, object]) -> dict[str, object]:
    validate_experiment(exp)
    name = str(exp["name"])
    output_dir = Path(args.output_root) / name
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = exp.get("strategies", args.strategies)
    if not isinstance(strategies, list) or not strategies:
        raise ValueError(f"{name}: strategies must be a non-empty list")

    cmd = [
        args.python,
        "multiLora/experiments/run_real_lora_ablation_suite.py",
        "--model",
        str(exp["model"]),
        "--adapter",
        str(exp["adapter"]),
        "--prompts",
        str(exp["prompts"]),
        "--strategies",
        *[str(x) for x in strategies],
        "--layers",
        str(exp.get("layers", args.layers)),
        "--keep",
        str(exp.get("keep", args.keep)),
        "--max-new-tokens",
        str(exp.get("max_new_tokens", args.max_new_tokens)),
        "--dtype",
        str(exp.get("dtype", args.dtype)),
        "--device-map",
        str(exp.get("device_map", args.device_map)),
        "--seed",
        str(exp.get("seed", args.seed)),
        "--output-dir",
        str(output_dir),
    ]
    env = os.environ.copy()
    cuda_visible_devices = exp.get("cuda_visible_devices")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    completed = subprocess.run(
        cmd,
        cwd=args.repo,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return {
        "name": name,
        "returncode": completed.returncode,
        "output_dir": str(output_dir),
        "log": completed.stdout,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--python", default=".venv/bin/python")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--strategies", nargs="+",
                        default=["none", "full", "early", "middle", "late",
                                 "random"])
    parser.add_argument("--summary-output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = load_manifest(Path(args.manifest))
    results = []
    for exp in experiments:
        result = run_one(args, exp)
        results.append(result)
        print(json.dumps({
            "name": result["name"],
            "returncode": result["returncode"],
            "output_dir": result["output_dir"],
        }, sort_keys=True), flush=True)
        if result["returncode"] != 0:
            print(result["log"], flush=True)
            break
    if args.summary_output:
        Path(args.summary_output).write_text(
            json.dumps(results, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    if any(r["returncode"] != 0 for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
