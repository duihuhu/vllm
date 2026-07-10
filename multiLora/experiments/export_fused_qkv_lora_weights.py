#!/usr/bin/env python3
"""Export a runtime-fused QKV LoRA adapter for the persistent CUDA worker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fused-module", default="qkv_proj")
    parser.add_argument("--modules", nargs="+",
                        default=["q_proj", "k_proj", "v_proj"])
    return parser.parse_args()


def load_state(adapter: Path) -> dict[str, torch.Tensor]:
    safetensors_path = adapter / "adapter_model.safetensors"
    bin_path = adapter / "adapter_model.bin"
    if safetensors_path.exists():
        from safetensors import safe_open

        state = {}
        with safe_open(safetensors_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                state[key] = handle.get_tensor(key)
        return state
    if bin_path.exists():
        loaded = torch.load(bin_path, map_location="cpu")
        if not isinstance(loaded, dict):
            raise ValueError(f"unsupported adapter_model.bin payload: {type(loaded)}")
        return {
            str(key): value
            for key, value in loaded.items()
            if isinstance(value, torch.Tensor)
        }
    raise FileNotFoundError(
        f"expected adapter_model.safetensors or adapter_model.bin under {adapter}")


def find_weight(
    state: dict[str, torch.Tensor],
    *,
    layer: int,
    module: str,
    side: str,
) -> tuple[str, torch.Tensor]:
    suffix = f".layers.{layer}."
    tail = f".{module}.lora_{side}.weight"
    matches = [
        (key, tensor) for key, tensor in state.items()
        if suffix in key and key.endswith(tail)
    ]
    if len(matches) != 1:
        keys = [key for key, _ in matches]
        raise ValueError(
            f"expected one {module} lora_{side} for layer {layer}, got {keys}")
    return matches[0]


def write_fp16(path: Path, tensor: torch.Tensor) -> dict[str, Any]:
    tensor = tensor.detach().cpu().contiguous().to(torch.float16)
    path.write_bytes(tensor.numpy().tobytes())
    return {
        "dtype": "float16",
        "file": path.name,
        "shape": list(tensor.shape),
    }


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((adapter / "adapter_config.json").read_text())
    lora_alpha = float(config.get("lora_alpha", 1.0))
    config_rank = int(config.get("r", 0))
    state = load_state(adapter)

    pieces = []
    in_features: int | None = None
    for module in args.modules:
        a_key, a = find_weight(
            state, layer=args.layer, module=module, side="A")
        b_key, b = find_weight(
            state, layer=args.layer, module=module, side="B")
        rank = int(a.shape[0])
        if config_rank and rank != config_rank:
            raise ValueError(
                f"rank mismatch for {module}: {rank} vs config r={config_rank}")
        if in_features is None:
            in_features = int(a.shape[1])
        elif int(a.shape[1]) != in_features:
            raise ValueError(
                f"in_features mismatch for {module}: {a.shape[1]} vs "
                f"{in_features}")
        if int(b.shape[1]) != rank:
            raise ValueError(
                f"B rank mismatch for {module}: B shape {tuple(b.shape)}, "
                f"rank {rank}")
        pieces.append({
            "a_key": a_key,
            "b_key": b_key,
            "module": module,
            "a": a,
            "b": b,
            "rank": rank,
            "out_features": int(b.shape[0]),
        })

    if in_features is None:
        raise ValueError("no modules exported")
    total_rank = sum(piece["rank"] for piece in pieces)
    total_out = sum(piece["out_features"] for piece in pieces)
    fused_a = torch.zeros(in_features, total_rank, dtype=torch.float16)
    fused_b = torch.zeros(total_out, total_rank, dtype=torch.float16)

    rank_offset = 0
    out_offset = 0
    manifest_pieces = []
    for piece in pieces:
        rank = int(piece["rank"])
        out_features = int(piece["out_features"])
        # PEFT stores A as [rank, in]. The CUDA worker expects [in, rank].
        fused_a[:, rank_offset:rank_offset + rank] = piece["a"].T.to(
            torch.float16)
        fused_b[
            out_offset:out_offset + out_features,
            rank_offset:rank_offset + rank,
        ] = piece["b"].to(torch.float16)
        manifest_pieces.append({
            "module": piece["module"],
            "rank": rank,
            "rank_range": [rank_offset, rank_offset + rank],
            "out_features": out_features,
            "out_range": [out_offset, out_offset + out_features],
            "a_key": piece["a_key"],
            "b_key": piece["b_key"],
        })
        rank_offset += rank
        out_offset += out_features

    a_meta = write_fp16(
        output_dir / f"layer{args.layer:02d}_{args.fused_module}_A.fp16",
        fused_a,
    )
    b_meta = write_fp16(
        output_dir / f"layer{args.layer:02d}_{args.fused_module}_B.fp16",
        fused_b,
    )
    base_rank = int(pieces[0]["rank"])
    manifest = {
        "adapter": str(adapter),
        "a": a_meta,
        "b": b_meta,
        "in_features": in_features,
        "layer": args.layer,
        "module": args.fused_module,
        "modules": args.modules,
        "out_features": total_out,
        "pieces": manifest_pieces,
        "rank": total_rank,
        "scaling": lora_alpha / base_rank,
    }
    (output_dir / f"fused_{args.fused_module}_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")
    print(json.dumps({
        "in_features": in_features,
        "out_features": total_out,
        "output_dir": str(output_dir),
        "rank": total_rank,
        "scaling": manifest["scaling"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
