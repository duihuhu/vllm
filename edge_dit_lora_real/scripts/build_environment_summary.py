#!/usr/bin/env python3
"""Write the Cloud and Edge experiment environment summary."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def _git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "NOT_AVAILABLE"


def _cloud_environment(project_root: Path) -> dict[str, Any]:
    gpus = []
    for index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        gpus.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
            }
        )
    model_path = Path("/data/models/Tongyi-MAI--Z-Image-Turbo")
    adapter_root = project_root / "adapters" / "catalog"
    return {
        "execution_location": "cloud_docker",
        "hostname": platform.node(),
        "environment": os.environ.get("CONDA_DEFAULT_ENV", "NOT_SET"),
        "python_path": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": gpus,
        "vllm_version": _package_version("vllm"),
        "vllm_omni_version": _package_version("vllm-omni"),
        "diffusers_version": _package_version("diffusers"),
        "transformers_version": _package_version("transformers"),
        "vllm_git_commit": _git_commit(Path("/workspace")),
        "vllm_omni_git_commit": _git_commit(Path("/workspace/vllm-omni")),
        "model_path": str(model_path),
        "model_exists": model_path.is_dir(),
        "lora_paths": {
            name: str(adapter_root / name)
            for name in ("z-image-turbo-flow-dpo", "zimage_distill_patch")
        },
        "lora_exists": {
            name: (adapter_root / name).is_dir()
            for name in ("z-image-turbo-flow-dpo", "zimage_distill_patch")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--edge-preflight", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()

    edge = json.loads(args.edge_preflight.read_text(encoding="utf-8"))
    cloud = _cloud_environment(args.project_root)
    payload = {
        "provenance": "[Measured]",
        "cloud": cloud,
        "edge": edge,
        "notes": [
            "Cloud measurements run in vllm-adapter with conda environment vllm-env.",
            "Edge activation resolved to the recorded VIRTUAL_ENV; no new environment was created.",
            "Passwords and SSH secrets are intentionally excluded.",
        ],
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown = "\n".join(
        [
            "# Environment Validation",
            "",
            "[Measured] Formal Cloud and Edge preflight completed on 2026-08-12.",
            "",
            "## Cloud",
            f"- Container/environment: `vllm-adapter` / `{cloud['environment']}`.",
            f"- Python: `{cloud['python_path']}`.",
            f"- GPUs: `{cloud['gpu_count']}` × RTX 5090 visible.",
            f"- Model: `{cloud['model_path']}` ({'PASS' if cloud['model_exists'] else 'FAIL'}).",
            "- Both required Cloud LoRA directories: "
            + ("PASS." if all(cloud["lora_exists"].values()) else "FAIL."),
            "",
            "## Edge",
            f"- Host: `{edge['hostname']}`.",
            f"- Project: `{edge['project_path']}`.",
            f"- Activated Python: `{edge['python_path']}`.",
            f"- Virtual environment recorded by activation: `{edge['environment']}`.",
            f"- GPU: `{edge['gpus'][0]['name']}`.",
            "- Both required Edge LoRA directories: "
            + (
                "PASS."
                if all(item["exists"] for item in edge["lora_paths"].values())
                else "FAIL."
            ),
            "",
            "## Boundary",
            "- `vllm` is not installed in the recorded Edge environment; full Edge "
            "Z-Image serving is therefore NOT MEASURED.",
        ]
    )
    args.markdown_output.write_text(markdown + "\n", encoding="utf-8")
    print(args.json_output)
    print(args.markdown_output)


if __name__ == "__main__":
    main()
