#!/usr/bin/env python3
"""Create a PEFT adapter copy with selected target modules removed."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--drop-target-modules", nargs="+", required=True)
    return parser.parse_args()


def should_drop_key(key: str, modules: set[str]) -> bool:
    parts = key.split(".")
    return any(module in parts for module in modules)


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter)
    output = Path(args.output)
    drop_modules = set(args.drop_target_modules)

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    for item in adapter.iterdir():
        if item.name == "adapter_model.safetensors":
            continue
        if item.is_file():
            shutil.copy2(item, output / item.name)

    config_path = output / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    target_modules = config.get("target_modules", [])
    if isinstance(target_modules, list):
        config["target_modules"] = [
            module for module in target_modules if module not in drop_modules
        ]
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    tensors = {}
    source_weights = adapter / "adapter_model.safetensors"
    with safe_open(source_weights, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if should_drop_key(key, drop_modules):
                continue
            tensor = handle.get_tensor(key)
            if tensor.numel() == 0:
                continue
            tensors[key] = tensor
    save_file(tensors, output / "adapter_model.safetensors")


if __name__ == "__main__":
    main()
