#!/usr/bin/env python3
"""Verify a locally generated deterministic standard-LoRA catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from generate_deterministic_lora_catalog import (
    GENERATOR_ID,
    _canonical_tensor_digest,
    _load_standard_lora,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "entry_count": manifest.get("entry_count"),
        "generator": manifest.get("generator"),
        "root_seed": manifest.get("root_seed"),
        "source_tensor_sha256": manifest.get("source_tensor_sha256"),
        "entries": [
            {
                "adapter_name": entry["adapter_name"],
                "tensor_content_sha256": entry["tensor_content_sha256"],
            }
            for entry in manifest.get("entries", [])
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_catalog(catalog_root: Path) -> dict[str, Any]:
    manifest_path = catalog_root / "catalog_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Catalog manifest is missing: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("generator") != GENERATOR_ID:
        raise ValueError(f"Unexpected generator: {manifest.get('generator')}")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != manifest.get("entry_count"):
        raise ValueError("Manifest entry_count does not match entries")
    expected_signature = manifest.get("tensor_signature")
    observed_hashes: list[str] = []
    for entry in entries:
        name = entry.get("adapter_name")
        if not isinstance(name, str):
            raise ValueError("Manifest has an invalid adapter_name")
        entry_dir = catalog_root / name
        for filename in ("adapter_model.safetensors", "adapter_config.json", "configuration.json"):
            path = entry_dir / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular generated file: {path}")
        state = _load_standard_lora(entry_dir / "adapter_model.safetensors")
        signature = [
            {
                "dtype": str(state[key].dtype),
                "key": key,
                "shape": list(state[key].shape),
            }
            for key in sorted(state)
        ]
        if signature != expected_signature:
            raise ValueError(f"Tensor signature mismatch: {entry_dir}")
        tensor_hash = _canonical_tensor_digest(state)
        if tensor_hash != entry.get("tensor_content_sha256"):
            raise ValueError(f"Tensor content hash mismatch: {entry_dir}")
        file_hash = _sha256_file(entry_dir / "adapter_model.safetensors")
        if file_hash != entry.get("payload_file_sha256"):
            raise ValueError(f"Payload file hash mismatch: {entry_dir}")
        config_hash = _sha256_file(entry_dir / "adapter_config.json")
        if config_hash != entry.get("adapter_config_sha256"):
            raise ValueError(f"Adapter config hash mismatch: {entry_dir}")
        provenance = _read_json(entry_dir / "configuration.json")
        if provenance.get("synthetic_derived") is not True:
            raise ValueError(f"Missing synthetic provenance marker: {entry_dir}")
        observed_hashes.append(tensor_hash)
    if len(observed_hashes) != len(set(observed_hashes)):
        raise ValueError("Catalog payloads are not tensor-content-distinct")
    return _summary(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog_root", type=Path)
    parser.add_argument(
        "--compare-manifest",
        type=Path,
        help="Optional small manifest from the other machine; weights are never copied.",
    )
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()
    try:
        local = verify_catalog(args.catalog_root)
        report: dict[str, Any] = {"ok": True, "local": local}
        if args.compare_manifest is not None:
            remote = _summary(_read_json(args.compare_manifest))
            report["comparison"] = {
                "matches": local == remote,
                "remote": remote,
            }
            if local != remote:
                raise ValueError("Remote manifest summary does not match local catalog")
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
