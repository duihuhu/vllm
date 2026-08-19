#!/usr/bin/env python3
"""Serve profiled and vLLM-Omni-compatible standard-LoRA residuals on Edge."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from edge_runtime.dit_lora_common import (
    load_peft_ab_weights,
    local_lora_module_delta,
    lora_module_dimensions,
)


FRAME_HEADER = struct.Struct("!I")
Catalog = Dict[str, Dict[str, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed while receiving frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(connection: socket.socket) -> bytes:
    (size,) = FRAME_HEADER.unpack(_recv_exact(connection, FRAME_HEADER.size))
    return _recv_exact(connection, size)


def send_frame(connection: socket.socket, payload: bytes) -> int:
    frame = FRAME_HEADER.pack(len(payload)) + payload
    connection.sendall(frame)
    return len(frame)


def load_catalog(root: Path, device: str) -> Catalog:
    """Load standard-LoRA catalogs and runtime-name aliases onto the Edge GPU."""
    catalog: Catalog = {}
    for adapter_dir in sorted(root.iterdir()):
        if not adapter_dir.is_dir():
            continue
        try:
            raw = load_peft_ab_weights(adapter_dir)
            catalog[adapter_dir.name] = {
                name: tuple(
                    (a.to(device=device), b.to(device=device))
                    for a, b in module_weights
                )
                for name, module_weights in raw.items()
            }
        except Exception as error:
            print(
                json.dumps(
                    {
                        "event": "catalog_entry_skipped",
                        "adapter_id": adapter_dir.name,
                        "error": str(error),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    if not catalog:
        raise RuntimeError("no standard LoRA adapters under {0}".format(root))
    return catalog


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _resolve_adapter(catalog: Catalog, requested: str) -> str:
    if requested in catalog:
        return requested
    compatibility = {
        "synth_distill_patch_00": "zimage_distill_patch_copy_0",
        "zimage_distill_patch": "zimage_distill_patch_copy_0",
        "zimage_distill_patch_copy_0": "synth_distill_patch_00",
    }
    candidate = compatibility.get(requested)
    if candidate in catalog:
        return candidate
    raise KeyError(
        "unknown adapter_id {0}; known={1}".format(
            requested, sorted(catalog)[:12]
        )
    )


def _handle(connection: socket.socket, catalog: Catalog, device: str) -> None:
    header = json.loads(recv_frame(connection).decode("utf-8"))
    payload = recv_frame(connection)
    operation = str(header.get("op") or "lora_residual")
    if operation not in ("profile_lora_residual", "lora_residual"):
        raise ValueError("unsupported op: {0}".format(header.get("op")))
    if header.get("precision") not in ("fp16", "float16"):
        raise ValueError("only fp16 wire precision is supported")

    requested_adapter_id = str(header["adapter_id"])
    adapter_id = _resolve_adapter(catalog, requested_adapter_id)
    module_name = str(header["module_name"])
    modules = catalog[adapter_id]
    if module_name not in modules:
        raise KeyError(
            "unknown module {0}; adapter={1}; module_count={2}; sample={3}".format(
                module_name, adapter_id, len(modules), sorted(modules)[:12]
            )
        )
    rows = int(header["rows"])
    in_features = int(header["in_features"])
    out_features = int(header["out_features"])
    module_weights = modules[module_name]
    module_in_features, module_out_features = lora_module_dimensions(module_weights)
    if module_in_features != in_features or module_out_features != out_features:
        raise ValueError(
            "activation dimensions mismatch: module={0}, expected={1}x{2}, got={3}x{4}".format(
                module_name,
                module_in_features,
                module_out_features,
                in_features,
                out_features,
            )
        )

    decode_t0 = time.perf_counter()
    cpu_input = torch.frombuffer(memoryview(payload), dtype=torch.float16).clone()
    x = cpu_input.reshape(rows, in_features).to(device)
    _sync(device)
    edge_decode_h2d_ms = (time.perf_counter() - decode_t0) * 1000.0

    gemm_t0 = time.perf_counter()
    gemm_start = gemm_end = None
    if device.startswith("cuda"):
        gemm_start = torch.cuda.Event(enable_timing=True)
        gemm_end = torch.cuda.Event(enable_timing=True)
        gemm_start.record()
    delta = local_lora_module_delta(x, module_weights)
    edge_gemm_cuda_event_ms = None
    if gemm_start is not None and gemm_end is not None:
        gemm_end.record()
        gemm_end.synchronize()
        edge_gemm_cuda_event_ms = float(gemm_start.elapsed_time(gemm_end))
    _sync(device)
    edge_gemm_ms = (time.perf_counter() - gemm_t0) * 1000.0

    encode_t0 = time.perf_counter()
    delta_payload = delta.to(dtype=torch.float16).cpu().contiguous().numpy().tobytes()
    edge_encode_d2h_ms = (time.perf_counter() - encode_t0) * 1000.0
    profile: dict[str, Any] = {
        "ok": True,
        "requested_adapter_id": requested_adapter_id,
        "adapter_id": adapter_id,
        "module_name": module_name,
        "edge_decode_h2d_ms": edge_decode_h2d_ms,
        "edge_gemm_ms": edge_gemm_ms,
        "edge_gemm_cuda_event_ms": edge_gemm_cuda_event_ms,
        "edge_encode_d2h_ms": edge_encode_d2h_ms,
        "activation_payload_bytes": len(payload),
        "delta_payload_bytes": len(delta_payload),
    }
    if operation == "profile_lora_residual":
        profile_frame_bytes = send_frame(
            connection, json.dumps(profile, sort_keys=True).encode("utf-8")
        )
        delta_frame_bytes = send_frame(connection, delta_payload)
    else:
        profile_frame_bytes = 0
        delta_frame_bytes = send_frame(connection, delta_payload)
    print(
        json.dumps(
            {
                "event": operation,
                "profile_frame_bytes": profile_frame_bytes,
                "delta_frame_bytes": delta_frame_bytes,
                **profile,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9263)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    catalog = load_catalog(args.adapters_root, device)
    module_sample = sorted(next(iter(catalog.values())).keys())[:12]
    print(
        json.dumps(
            {
                "event": "boot",
                "adapter_ids": sorted(catalog),
                "module_sample": module_sample,
                "protocols": ["profile_lora_residual", "lora_residual"],
                "device": device,
                "port": args.port,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(64)
        while True:
            connection, _ = server.accept()
            with connection:
                try:
                    _handle(connection, catalog, device)
                except Exception as error:
                    try:
                        send_frame(
                            connection,
                            json.dumps({"ok": False, "error": str(error)}).encode(
                                "utf-8"
                            ),
                        )
                    except OSError:
                        pass
                    print(
                        json.dumps({"event": "error", "error": str(error)}),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
