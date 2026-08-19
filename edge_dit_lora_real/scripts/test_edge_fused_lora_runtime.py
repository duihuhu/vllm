#!/usr/bin/env python3
"""Self-check fused Z-Image Edge LoRA runtime module construction."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from edge_runtime.dit_lora_common import (
    load_peft_ab_weights,
    local_lora_module_delta,
    lora_module_dimensions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path(
            "adapters/derived/edge_replay_cloud_catalog/zimage_distill_patch"
        ),
    )
    args = parser.parse_args()

    weights = load_peft_ab_weights(args.adapter_dir)
    runtime_modules = {
        name: module_weights
        for name, module_weights in weights.items()
        if name.startswith("transformer.")
        and name.endswith((".to_qkv", ".to_out.0", ".w13", ".w2"))
    }
    if len(runtime_modules) != 136:
        raise AssertionError(
            f"expected 136 fused runtime LoRA modules, got {len(runtime_modules)}"
        )

    suffix_counts = {
        suffix: sum(name.endswith(suffix) for name in runtime_modules)
        for suffix in (".to_qkv", ".to_out.0", ".w13", ".w2")
    }
    if set(suffix_counts.values()) != {34}:
        raise AssertionError(f"unexpected runtime module distribution: {suffix_counts}")

    for name, module_weights in runtime_modules.items():
        in_features, out_features = lora_module_dimensions(module_weights)
        x = torch.randn(2, in_features, dtype=torch.float32)
        branch_outputs = [
            (x @ a.float().t()) @ b.float().t() for a, b in module_weights
        ]
        expected = (
            branch_outputs[0]
            if len(branch_outputs) == 1
            else torch.cat(branch_outputs, dim=-1)
        )
        actual = local_lora_module_delta(x, module_weights)
        if actual.shape != (2, out_features):
            raise AssertionError(f"wrong output shape for {name}: {actual.shape}")
        if not torch.equal(actual, expected):
            raise AssertionError(f"fused residual mismatch for {name}")

    print(
        {
            "ok": True,
            "runtime_module_count": len(runtime_modules),
            "runtime_block_count": 34,
            "runtime_modules_per_block": 4,
            "suffix_counts": suffix_counts,
        }
    )


if __name__ == "__main__":
    main()
