# edge_dit_lora_real/scripts/dit_lora_common.py
"""Shared helpers for edge DiT LoRA experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LoRABranch = Tuple[torch.Tensor, torch.Tensor]
LoRAModuleWeights = Tuple[LoRABranch, ...]


def write_synthetic_peft_adapter(
    out_dir: Path,
    module_name: str,
    in_dim: int,
    out_dim: int,
    rank: int,
    *,
    seed: int = 0,
) -> str:
    """Write a PEFT-format synthetic LoRA adapter directory.

    Args:
        out_dir: Destination adapter directory.
        module_name: Target module path (e.g. ``transformer.layers.0...``).
        in_dim: Input features.
        out_dim: Output features.
        rank: LoRA rank.
        seed: RNG seed.

    Returns:
        Absolute path string of ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(int(seed))
    lora_a = torch.randn((rank, in_dim), generator=g, dtype=torch.float32)
    lora_b = torch.randn((out_dim, rank), generator=g, dtype=torch.float32)
    save_file(
        {
            f"base_model.model.{module_name}.lora_A.weight": lora_a,
            f"base_model.model.{module_name}.lora_B.weight": lora_b,
        },
        str(out_dir / "adapter_model.safetensors"),
    )
    (out_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": int(rank),
                "lora_alpha": int(rank),
                "target_modules": [module_name],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(out_dir.resolve())


def _find_safetensors_file(root: Path) -> Path:
    root = Path(root)
    candidates = []
    preferred = [
        root / "adapter_model.safetensors",
        root / "model.safetensors",
    ]
    for p in preferred:
        if p.is_file():
            return p
    for p in sorted(root.glob("*.safetensors")):
        if p.is_file():
            candidates.append(p)
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"no safetensors file found in {root}")


def list_safetensor_keys(path: Path) -> list[str]:
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return list(f.keys())


def list_model_module_names(model_dir: Path) -> list[str]:
    """Enumerate module-like prefixes from a base model directory.

    The helper scans all ``*.safetensors`` files under the directory and
    returns unique parameter-parent prefixes such as
    ``transformer.layers.0.attention.to_qkv``.
    """
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model dir not found: {model_dir}")
    safetensor_files = [p for p in sorted(model_dir.rglob("*.safetensors")) if p.is_file()]
    if not safetensor_files:
        raise FileNotFoundError(f"no safetensors files found under {model_dir}")
    modules: set[str] = set()
    for st_path in safetensor_files:
        try:
            keys = list_safetensor_keys(st_path)
        except Exception:
            continue
        for key in keys:
            if "." not in key:
                continue
            # Keep the owning module, not the final parameter name.
            module = key.rsplit(".", 1)[0]
            if module:
                modules.add(module)
    if not modules:
        raise RuntimeError(f"no module-like keys discovered under {model_dir}")
    return sorted(modules)


def load_peft_ab_weights(
    adapter_dir: Path,
) -> dict[str, LoRAModuleWeights]:
    """Load PEFT A/B tensors keyed by module name.

    Returns:
        Mapping ``module_name -> ((A[rank,in], B[out,rank]), ...)``. Fused
        runtime modules such as ``to_qkv`` and ``w13`` contain multiple
        branches whose residual outputs must be concatenated.
    """
    adapter_dir = Path(adapter_dir)
    weights_path = _find_safetensors_file(adapter_dir)
    weights = load_file(str(weights_path))
    by_module: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in weights.items():
        # base_model.model.<module>.lora_A.weight
        if key.endswith(".lora_A.default.weight") or key.endswith(".lora_A.weight"):
            suffix = (
                ".lora_A.default.weight"
                if key.endswith(".lora_A.default.weight")
                else ".lora_A.weight"
            )
            module = key[: -len(suffix)]
            if module.startswith("base_model.model."):
                module = module[len("base_model.model.") :]
            by_module.setdefault(module, {})["A"] = tensor
        elif key.endswith(".lora_B.default.weight") or key.endswith(".lora_B.weight"):
            suffix = (
                ".lora_B.default.weight"
                if key.endswith(".lora_B.default.weight")
                else ".lora_B.weight"
            )
            module = key[: -len(suffix)]
            if module.startswith("base_model.model."):
                module = module[len("base_model.model.") :]
            by_module.setdefault(module, {})["B"] = tensor
    branches: dict[str, LoRABranch] = {}
    for module, pair in by_module.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"incomplete A/B for module {module}")
        branches[module] = (pair["A"], pair["B"])

    out: dict[str, LoRAModuleWeights] = {
        module: (branch,) for module, branch in branches.items()
    }
    for module in sorted(branches):
        if module.endswith(".attention.to_q"):
            prefix = module[: -len("to_q")]
            names = [prefix + suffix for suffix in ("to_q", "to_k", "to_v")]
            if all(name in branches for name in names):
                out[prefix + "to_qkv"] = tuple(branches[name] for name in names)
        elif module.endswith(".feed_forward.w1"):
            prefix = module[: -len("w1")]
            names = [prefix + suffix for suffix in ("w1", "w3")]
            if all(name in branches for name in names):
                out[prefix + "w13"] = tuple(branches[name] for name in names)

    aliases = dict(out)
    for module, weights_for_module in aliases.items():
        out.setdefault(f"transformer.{module}", weights_for_module)
    return out


def lora_module_dimensions(weights: LoRAModuleWeights) -> tuple[int, int]:
    """Return input and concatenated output dimensions for one module."""
    if not weights:
        raise ValueError("LoRA module has no branches")
    input_dims = {int(a.shape[1]) for a, _ in weights}
    if len(input_dims) != 1:
        raise ValueError(f"LoRA branches disagree on input dimensions: {input_dims}")
    return next(iter(input_dims)), sum(int(b.shape[0]) for _, b in weights)


def local_lora_module_delta(
    x: torch.Tensor,
    weights: LoRAModuleWeights,
) -> torch.Tensor:
    """Compute one normal or fused runtime LoRA module residual."""
    x_flat = x.reshape(-1, x.shape[-1]).to(dtype=torch.float32)
    outputs = []
    for a, b in weights:
        outputs.append(
            (x_flat @ a.to(dtype=torch.float32).t())
            @ b.to(dtype=torch.float32).t()
        )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
