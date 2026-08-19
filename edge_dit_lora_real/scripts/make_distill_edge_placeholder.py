#!/usr/bin/env python3
"""Create a tiny placeholder PEFT adapter for edge-routed distill LoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-adapter",
        type=Path,
        default=Path(
            "/home/hucc/cyn/vllm/edge_dit_lora_real/adapters/derived/zimage_distill_patch_vllm"
        ),
    )
    ap.add_argument(
        "--out-adapter",
        type=Path,
        default=Path(
            "/home/hucc/cyn/vllm/edge_dit_lora_real/adapters/derived/zimage_distill_patch_edge_placeholder"
        ),
    )
    args = ap.parse_args()

    src_state = load_file(str(args.src_adapter / "adapter_model.safetensors"))
    src_cfg = json.loads((args.src_adapter / "adapter_config.json").read_text())
    out_state = {}
    for key, tensor in src_state.items():
        if key.endswith(".lora_A.weight"):
            out_state[key] = torch.zeros((1, tensor.shape[1]), dtype=tensor.dtype)
        elif key.endswith(".lora_B.weight"):
            out_state[key] = torch.zeros((tensor.shape[0], 1), dtype=tensor.dtype)

    args.out_adapter.mkdir(parents=True, exist_ok=True)
    save_file(out_state, str(args.out_adapter / "adapter_model.safetensors"))
    out_cfg = dict(src_cfg)
    out_cfg["r"] = 1
    out_cfg["lora_alpha"] = 1
    (args.out_adapter / "adapter_config.json").write_text(
        json.dumps(out_cfg, indent=2), encoding="utf-8"
    )
    (args.out_adapter / "configuration.json").write_text(
        json.dumps(
            {
                "source_adapter": "zimage_distill_patch",
                "placeholder": True,
                "purpose": "edge_remote_runtime_module_stamping",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(args.out_adapter)


if __name__ == "__main__":
    main()
