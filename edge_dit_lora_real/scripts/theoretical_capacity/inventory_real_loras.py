#!/usr/bin/env python3
"""Inventory only local, real Z-Image LoRA artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import OUTPUT_ROOT, ensure_layout, mib, sha256, write_csv, write_json


def _inspect(adapter_dir: Path) -> dict:
    from safetensors import safe_open

    payload = adapter_dir / "adapter_model.safetensors"
    if not payload.is_file():
        candidates = list(adapter_dir.glob("*.safetensors"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"no unambiguous safetensors payload in {adapter_dir}")
        payload = candidates[0]
    tensor_count = 0
    parameter_count = 0
    dtypes = set()
    keys = []
    ranks = []
    targets = set()
    with safe_open(str(payload), framework="pt", device="cpu") as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            tensor_count += 1
            parameter_count += tensor.numel()
            dtypes.add(str(tensor.dtype))
            keys.append(key)
            if ".lora_A." in key:
                target = key.split(".lora_A.", 1)[0]
                targets.add(target)
                ranks.append(int(tensor.shape[0]))
            elif key.endswith(".lokr_w1"):
                targets.add(key[: -len(".lokr_w1")])
    format_family = "standard_lora_ab" if ranks else "lokr_or_other"
    return {
        "name": adapter_dir.name,
        "absolute_path": str(adapter_dir.resolve()),
        "payload_path": str(payload.resolve()),
        "sha256": sha256(payload),
        "disk_size_bytes": payload.stat().st_size,
        "tensor_count": tensor_count,
        "parameter_count": parameter_count,
        "dtype_values": sorted(dtypes),
        "format_family": format_family,
        "rank_values": sorted(set(ranks)),
        "target_module_count": len(targets),
        "target_modules_sample": sorted(targets)[:12],
        "tensor_bytes_bf16": parameter_count * 2,
        "source": "measured",
        "key_sample": keys[:12],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "adapters" / "catalog",
    )
    args = parser.parse_args()
    ensure_layout()
    entries = []
    seen_payloads = set()
    for adapter_dir in sorted(args.catalog.iterdir()):
        if not adapter_dir.is_dir() or adapter_dir.name.startswith("synth_"):
            continue
        try:
            entry = _inspect(adapter_dir)
            if entry["sha256"] in seen_payloads:
                continue
            seen_payloads.add(entry["sha256"])
            entries.append(entry)
        except FileNotFoundError:
            continue
    if len(entries) < 2:
        raise RuntimeError("fewer than two local real LoRA artifacts were found")
    write_json(OUTPUT_ROOT / "lora_inventory.json", {"lora_entries": entries})
    write_csv(
        OUTPUT_ROOT / "lora_inventory.csv",
        [
            {
                "name": entry["name"],
                "format_family": entry["format_family"],
                "disk_mib": round(mib(entry["disk_size_bytes"]), 3),
                "bf16_tensor_mib": round(mib(entry["tensor_bytes_bf16"]), 3),
                "tensor_count": entry["tensor_count"],
                "parameter_count": entry["parameter_count"],
                "rank_values": ";".join(map(str, entry["rank_values"])),
                "target_module_count": entry["target_module_count"],
                "payload_path": entry["payload_path"],
            }
            for entry in entries
        ],
    )


if __name__ == "__main__":
    main()
