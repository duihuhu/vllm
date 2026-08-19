#!/usr/bin/env python3
"""Generate a reproducible, locally materialized standard-LoRA catalog.

The generated adapters are synthetic derived variants of one compatible source
adapter. They are not independent trained checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GENERATOR_ID = "deterministic_standard_lora_signflip_v1"
DEFAULT_NAMES = [
    "zimage_distill_patch",
    *[f"synth_distill_patch_{index:02d}" for index in range(7)],
]
PAYLOAD_CANDIDATES = ("adapter_model.safetensors", "model.safetensors")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    return value.view(torch.uint8).numpy().tobytes()


def _canonical_tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        metadata = json.dumps(
            {
                "dtype": str(tensor.dtype),
                "key": key,
                "shape": list(tensor.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        payload = _tensor_bytes(tensor)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _find_payload(adapter_dir: Path) -> Path:
    for name in PAYLOAD_CANDIDATES:
        candidate = adapter_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No standard LoRA safetensors payload under {adapter_dir}; "
        f"looked for {', '.join(PAYLOAD_CANDIDATES)}"
    )


def _load_standard_lora(payload: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(payload), framework="pt", device="cpu") as handle:
        for source_key in handle.keys():
            target_key = source_key.replace(
                ".lora_A.default.weight", ".lora_A.weight"
            ).replace(".lora_B.default.weight", ".lora_B.weight")
            if target_key in state:
                raise ValueError(f"Key collision after canonicalization: {target_key}")
            state[target_key] = handle.get_tensor(source_key).contiguous()
    if not state or not any(".lora_A.weight" in key for key in state):
        raise ValueError(f"{payload} is not a standard LoRA A/B payload")
    if not any(".lora_B.weight" in key for key in state):
        raise ValueError(f"{payload} is missing LoRA B tensors")
    return state


def _infer_standard_lora_config(
    state: dict[str, torch.Tensor], base_model_id: str
) -> dict[str, Any]:
    target_modules: set[str] = set()
    ranks: set[int] = set()
    for key, tensor in state.items():
        if ".lora_A.weight" in key:
            target_modules.add(key.split(".lora_A.weight", 1)[0].split(".")[-1])
            ranks.add(int(tensor.shape[0]))
        elif ".lora_B.weight" in key:
            target_modules.add(key.split(".lora_B.weight", 1)[0].split(".")[-1])
            ranks.add(int(tensor.shape[1]))
    if not target_modules or len(ranks) != 1:
        raise ValueError("Could not infer one standard LoRA rank/configuration")
    rank = next(iter(ranks))
    return {
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": None,
        "target_modules": sorted(target_modules),
        "task_type": "FEATURE_EXTRACTION",
        "use_dora": False,
        "use_rslora": False,
    }


def _per_key_offset(root_seed: int, variant_index: int, key: str, period: int) -> int:
    material = f"{GENERATOR_ID}|{root_seed}|{variant_index}|{key}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % period


def _derive_state(
    base_state: dict[str, torch.Tensor],
    root_seed: int,
    variant_index: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if variant_index == 0:
        return dict(base_state), {
            "kind": "identity_source",
            "modified_tensor_count": 0,
            "modified_row_count": 0,
        }

    period = 7 + (variant_index % 5)
    output: dict[str, torch.Tensor] = {}
    modified_tensor_count = 0
    modified_row_count = 0
    for key, tensor in base_state.items():
        if not key.endswith(".lora_B.weight"):
            output[key] = tensor
            continue
        if tensor.ndim != 2 or tensor.shape[0] == 0:
            raise ValueError(f"Expected non-empty rank-2 LoRA B tensor: {key}")
        offset = _per_key_offset(root_seed, variant_index, key, period)
        rows = torch.arange(tensor.shape[0], dtype=torch.int64)
        selected_rows = rows[(rows + offset) % period == 0]
        if selected_rows.numel() == 0:
            selected_rows = rows[:1]
        derived = tensor.clone()
        derived[selected_rows] = -derived[selected_rows]
        output[key] = derived
        modified_tensor_count += 1
        modified_row_count += int(selected_rows.numel())
    return output, {
        "kind": "deterministic_lora_b_row_signflip",
        "period": period,
        "modified_tensor_count": modified_tensor_count,
        "modified_row_count": modified_row_count,
    }


def _tensor_signature(state: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    return [
        {
            "dtype": str(state[key].dtype),
            "key": key,
            "shape": list(state[key].shape),
        }
        for key in sorted(state)
    ]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _ensure_free_space(output_root: Path, required_bytes: int) -> None:
    probe = output_root if output_root.exists() else output_root.parent
    available = shutil.disk_usage(probe).free
    if available < required_bytes:
        raise RuntimeError(
            f"Insufficient free space under {probe}: need at least {required_bytes} "
            f"bytes, have {available} bytes"
        )


def _parse_names(raw_names: list[str] | None) -> list[str]:
    names = raw_names or DEFAULT_NAMES
    if not names:
        raise ValueError("At least one catalog entry is required")
    if len(set(names)) != len(names):
        raise ValueError("Catalog entry names must be unique")
    if any(not name or "/" in name or name in {".", ".."} for name in names):
        raise ValueError("Catalog entry names must be simple directory names")
    return names


def generate_catalog(
    source_dir: Path,
    output_root: Path,
    root_seed: int,
    names: list[str],
    base_model_id: str,
    overwrite: bool,
) -> Path:
    payload = _find_payload(source_dir)
    if output_root.exists() and not overwrite:
        raise FileExistsError(
            f"Output catalog already exists: {output_root}; pass --overwrite only "
            "after reviewing it"
        )
    if output_root.is_symlink():
        raise ValueError(f"Refusing to replace symlinked output root: {output_root}")

    base_state = _load_standard_lora(payload)
    source_tensor_sha256 = _canonical_tensor_digest(base_state)
    required_bytes = int(payload.stat().st_size * len(names) * 1.05)
    _ensure_free_space(output_root, required_bytes)

    config = _infer_standard_lora_config(base_state, base_model_id)
    config_bytes = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging_root.exists():
        raise FileExistsError(f"Staging path already exists: {staging_root}")
    staging_root.mkdir()

    entries: list[dict[str, Any]] = []
    try:
        for variant_index, name in enumerate(names):
            derived_state, variation = _derive_state(
                base_state, root_seed, variant_index
            )
            entry_dir = staging_root / name
            entry_dir.mkdir()
            payload_path = entry_dir / "adapter_model.safetensors"
            save_file(derived_state, str(payload_path), metadata={"format": "pt"})
            _write_json(entry_dir / "adapter_config.json", config)
            provenance = {
                "generator": GENERATOR_ID,
                "root_seed": root_seed,
                "source_tensor_sha256": source_tensor_sha256,
                "synthetic_derived": True,
                "variant_index": variant_index,
                "variation": variation,
            }
            _write_json(entry_dir / "configuration.json", provenance)
            entries.append(
                {
                    "adapter_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                    "adapter_name": name,
                    "payload_file_sha256": _sha256_file(payload_path),
                    "tensor_content_sha256": _canonical_tensor_digest(derived_state),
                    "tensor_count": len(derived_state),
                    "variant_index": variant_index,
                    "variation": variation,
                }
            )

        tensor_hashes = [entry["tensor_content_sha256"] for entry in entries]
        if len(tensor_hashes) != len(set(tensor_hashes)):
            raise RuntimeError("Generated catalog contains duplicate tensor content")
        manifest = {
            "base_model_id": base_model_id,
            "entry_count": len(entries),
            "entries": entries,
            "generator": GENERATOR_ID,
            "root_seed": root_seed,
            "source_payload_file": payload.name,
            "source_payload_file_sha256": _sha256_file(payload),
            "source_tensor_sha256": source_tensor_sha256,
            "synthetic_derived": True,
            "tensor_signature": _tensor_signature(base_state),
            "warning": (
                "These are deterministic synthetic derived LoRAs, not "
                "independent trained checkpoints."
            ),
        }
        _write_json(staging_root / "catalog_manifest.json", manifest)
        if output_root.exists():
            shutil.rmtree(output_root)
        staging_root.replace(output_root)
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("adapters/catalog/zimage_distill_patch"),
        help="Local source standard-LoRA directory; no network transfer occurs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("adapters/derived/edge_replay_cloud_catalog"),
    )
    parser.add_argument("--root-seed", type=int, default=20260813)
    parser.add_argument("--names", nargs="+")
    parser.add_argument(
        "--base-model-id", default="Tongyi-MAI/Z-Image-Turbo",
        help="Stable identifier written into each generated PEFT config.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        output = generate_catalog(
            source_dir=args.source_dir,
            output_root=args.output_root,
            root_seed=args.root_seed,
            names=_parse_names(args.names),
            base_model_id=args.base_model_id,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(output)


if __name__ == "__main__":
    main()
