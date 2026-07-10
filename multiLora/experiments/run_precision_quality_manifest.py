#!/usr/bin/env python3
"""Run precision-policy quality experiments from a manifest."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--python", default=".venv/bin/python")
    parser.add_argument("--summary-output", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)
    output_root = Path(manifest["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    policies = [str(policy) for policy in manifest["policies"]]

    results = []
    for policy in policies:
        output = output_root / f"{policy}.json"
        cmd = [
            args.python,
            "multiLora/experiments/run_precision_policy_quality.py",
            "--model",
            str(manifest["model"]),
            "--adapter",
            str(manifest["adapter"]),
            "--prompts",
            str(manifest["prompts"]),
            "--policy",
            policy,
            "--max-new-tokens",
            str(manifest.get("max_new_tokens", 64)),
            "--dtype",
            str(manifest.get("dtype", "float16")),
            "--device-map",
            str(manifest.get("device_map", "cuda:0")),
            "--seed",
            str(manifest.get("seed", 1)),
            "--output",
            str(output),
        ]
        profile = manifest.get("profile")
        if profile:
            cmd.extend(["--profile", str(profile)])
        env = os.environ.copy()
        cuda_visible_devices = manifest.get("cuda_visible_devices")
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
        result: dict[str, Any] = {
            "output": str(output),
            "policy": policy,
            "returncode": completed.returncode,
        }
        if completed.returncode == 0:
            rows = json.loads(output.read_text(encoding="utf-8"))
            result["summary"] = rows[0]["summary"]
        else:
            result["log"] = completed.stdout
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        if completed.returncode != 0:
            break

    summary = {
        "manifest": str(manifest_path),
        "results": results,
    }
    Path(args.summary_output).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")
    if any(result["returncode"] != 0 for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
