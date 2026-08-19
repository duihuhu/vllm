#!/usr/bin/env python3
"""Inspect source adapters and write legacy catalog manifest metadata.

This tool intentionally does not materialize synthetic adapter clones by
default. Use generate_deterministic_lora_catalog.py for any runnable
multi-LoRA catalog.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from safetensors import safe_open

from experiment_common import ADAPTER_ROOT, PROCESSED_ROOT, RAW_ROOT, ensure_layout, utc_timestamp, write_json


def _adapter_payload_path(adapter_dir: Path) -> Path:
    for name in ("adapter_model.safetensors", "model.safetensors", "zit_fdpo_v1.safetensors"):
        path = adapter_dir / name
        if path.is_file():
            return path
    matches = sorted(p for p in adapter_dir.glob("*.safetensors") if p.is_file())
    if matches:
        return matches[0]
    raise FileNotFoundError(f"no safetensors payload found under {adapter_dir}")


def _dtype_bytes(dtype_name: str) -> int:
    mapping = {
        "F64": 8,
        "F32": 4,
        "F16": 2,
        "BF16": 2,
        "I64": 8,
        "I32": 4,
        "I16": 2,
        "I8": 1,
        "U8": 1,
    }
    return mapping.get(dtype_name.upper(), 4)


def inspect_adapter(adapter_dir: Path) -> dict[str, Any]:
    payload = _adapter_payload_path(adapter_dir)
    counter: Counter[str] = Counter()
    parameter_count = 0
    estimated_bytes = 0
    module_prefixes: set[str] = set()
    with safe_open(str(payload), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            parameter_count += tensor.numel()
            estimated_bytes += tensor.numel() * tensor.element_size()
            if ".lora_A." in key:
                counter["lora_A"] += 1
                module_prefixes.add(key.split(".lora_A.", 1)[0])
            elif ".lora_B." in key:
                counter["lora_B"] += 1
                module_prefixes.add(key.split(".lora_B.", 1)[0])
            elif ".lokr_w1" in key:
                counter["lokr_w1"] += 1
                module_prefixes.add(key.rsplit(".lokr_w1", 1)[0])
            elif ".lokr_w2" in key:
                counter["lokr_w2"] += 1
                module_prefixes.add(key.rsplit(".lokr_w2", 1)[0])
            elif key.endswith(".alpha"):
                counter["alpha"] += 1
                module_prefixes.add(key.rsplit(".alpha", 1)[0])
            else:
                counter["other"] += 1
                module_prefixes.add(key.rsplit(".", 1)[0])
    if counter["lora_A"] or counter["lora_B"]:
        format_family = "standard_lora_ab"
    elif counter["lokr_w1"] or counter["lokr_w2"]:
        format_family = "lokr"
    else:
        format_family = "unknown"
    return {
        "adapter_dir": str(adapter_dir.resolve()),
        "payload_path": str(payload.resolve()),
        "payload_file": payload.name,
        "file_size_bytes": payload.stat().st_size,
        "parameter_count": parameter_count,
        "estimated_tensor_bytes": estimated_bytes,
        "format_family": format_family,
        "key_summary": dict(counter),
        "module_count": len(module_prefixes),
        "sample_modules": sorted(module_prefixes)[:12],
    }


def ensure_synthetic_clone(
    *,
    source_dir: Path,
    target_dir: Path,
    payload_name: str,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "README.md",
        "adapter_config.json",
        "configuration.json",
        payload_name,
    ):
        src = source_dir / name
        if not src.exists():
            continue
        dst = target_dir / name
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(src.resolve(), dst)


def build_manifest(materialize_synthetic: bool) -> list[dict[str, Any]]:
    flow_dir = ADAPTER_ROOT / "z-image-turbo-flow-dpo"
    patch_dir = ADAPTER_ROOT / "zimage_distill_patch"
    flow_meta = inspect_adapter(flow_dir)
    patch_meta = inspect_adapter(patch_dir)
    manifest: list[dict[str, Any]] = [
        {
            "lora_id": 0,
            "name": "z-image-turbo-flow-dpo",
            "source_adapter": "z-image-turbo-flow-dpo",
            "real_or_synthetic": "real",
            "structure_family": "flow_dpo_family",
            **flow_meta,
        },
        {
            "lora_id": 1,
            "name": "zimage_distill_patch",
            "source_adapter": "zimage_distill_patch",
            "real_or_synthetic": "real",
            "structure_family": "distill_patch_family",
            **patch_meta,
        },
    ]
    flow_payload = Path(flow_meta["payload_path"]).name
    patch_payload = Path(patch_meta["payload_path"]).name
    for idx in range(15):
        lora_id = 2 + idx
        name = f"synth_flow_dpo_{idx:02d}"
        target_dir = ADAPTER_ROOT / name
        if materialize_synthetic:
            ensure_synthetic_clone(
                source_dir=flow_dir,
                target_dir=target_dir,
                payload_name=flow_payload,
            )
        manifest.append(
            {
                "lora_id": lora_id,
                "name": name,
                "source_adapter": "z-image-turbo-flow-dpo",
                "real_or_synthetic": "synthetic",
                "structure_family": "flow_dpo_family",
                "synthetic_strategy": "symlink_clone",
                **{**flow_meta, "adapter_dir": str(target_dir.resolve())},
            }
        )
    for idx in range(15):
        lora_id = 17 + idx
        name = f"synth_distill_patch_{idx:02d}"
        target_dir = ADAPTER_ROOT / name
        if materialize_synthetic:
            ensure_synthetic_clone(
                source_dir=patch_dir,
                target_dir=target_dir,
                payload_name=patch_payload,
            )
        manifest.append(
            {
                "lora_id": lora_id,
                "name": name,
                "source_adapter": "zimage_distill_patch",
                "real_or_synthetic": "synthetic",
                "structure_family": "distill_patch_family",
                "synthetic_strategy": "symlink_clone",
                **{**patch_meta, "adapter_dir": str(target_dir.resolve())},
            }
        )
    assert len(manifest) == 32, len(manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--legacy-materialize-symlink-clones",
        action="store_true",
        help=(
            "Deprecated: materialize symlink clones for historical inspection only. "
            "Those clones must not be used for mixed-LoRA experiments."
        ),
    )
    args = ap.parse_args()
    ensure_layout()
    manifest = build_manifest(args.legacy_materialize_symlink_clones)
    run_id = utc_timestamp()
    raw_path = RAW_ROOT / "exp1" / run_id / "lora_manifest.json"
    processed_path = PROCESSED_ROOT / "lora_manifest.json"
    payload = {
        "run_id": run_id,
        "adapter_root": str(ADAPTER_ROOT.resolve()),
        "entries": manifest,
    }
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    if args.legacy_materialize_symlink_clones:
        print(
            "WARNING: generated legacy symlink clones; use "
            "generate_deterministic_lora_catalog.py for runnable variants.",
            file=sys.stderr,
        )
    print(processed_path)


if __name__ == "__main__":
    main()
