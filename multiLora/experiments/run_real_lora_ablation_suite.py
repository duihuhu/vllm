#!/usr/bin/env python3
"""Run a suite of real LoRA quality ablations for one adapter."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)


def adapter_base(adapter: Path) -> str | None:
    config = adapter / "adapter_config.json"
    if not config.exists():
        return None
    return load_json(config).get("base_model_name_or_path")


def run_strategy(args: argparse.Namespace, strategy: str,
                 output_path: Path) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("real_lora_quality_ablation.py")),
        "--model",
        args.model,
        "--strategy",
        strategy,
        "--layers",
        str(args.layers),
        "--keep",
        str(args.keep),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--dtype",
        args.dtype,
        "--device-map",
        args.device_map,
        "--output",
        str(output_path),
    ]
    if args.prompts:
        cmd.extend(["--prompts", args.prompts])
    if strategy != "none":
        cmd.extend(["--adapter", args.adapter])
    if strategy == "random":
        cmd.extend(["--seed", str(args.seed)])

    proc = subprocess.run(
        cmd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return {
        "strategy": strategy,
        "returncode": proc.returncode,
        "output_file": str(output_path),
        "log": proc.stdout[-4000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prompts")
    parser.add_argument("--strategies", nargs="+", default=[
        "none", "full", "early", "middle", "late", "random"
    ])
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    adapter = Path(args.adapter)
    base = adapter_base(adapter)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    runs = []
    summaries = []
    for strategy in args.strategies:
        output_path = Path(args.output_dir) / f"real_lora_{strategy}_k{args.keep}.json"
        run = run_strategy(args, strategy, output_path)
        runs.append(run)
        if run["returncode"] == 0 and output_path.exists():
            rows = load_json(output_path)
            if rows and isinstance(rows[0], dict) and "summary" in rows[0]:
                summaries.append({
                    "strategy": strategy,
                    **rows[0]["summary"],
                })

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "adapter_base_model_name_or_path": base,
        "layers": args.layers,
        "keep": args.keep,
        "runs": runs,
        "summaries": summaries,
    }
    suite_path = Path(args.output_dir) / "real_lora_ablation_suite_summary.json"
    write_json(suite_path, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))

    failed = [run for run in runs if run["returncode"] != 0]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
