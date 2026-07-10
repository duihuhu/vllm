#!/usr/bin/env python3
"""Loopback smoke for opt-in torch_cuda edge-LoRA provider codec."""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HEADER = struct.Struct("!QQ")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def delta_payload(rows: int, out_features: int, dtype_id: int,
                  residual_value: float) -> bytes:
    if dtype_id == 0:
        return torch.full(
            (rows, out_features), residual_value, dtype=torch.float16
        ).numpy().tobytes()
    if dtype_id == 1:
        elems = rows * out_features
        scale = 1.0
        return bytes([int(residual_value)] * elems) + struct.pack("<f", scale)
    if dtype_id == 2:
        elems = rows * out_features
        packed_size = (elems + 1) // 2
        value = int(residual_value) & 0x0F
        return bytes([value | (value << 4)] * packed_size) + struct.pack(
            "<f", 1.0)
    raise AssertionError(f"unexpected dtype_id {dtype_id}")


def expected_activation_bytes(rows: int, in_features: int,
                              dtype_id: int) -> int:
    elems = rows * in_features
    if dtype_id == 0:
        return elems * 2
    if dtype_id == 1:
        return elems + 4
    if dtype_id == 2:
        return (elems + 1) // 2 + 4
    raise AssertionError(f"unexpected dtype_id {dtype_id}")


def handle_requests(
    server: socket.socket,
    residual_value: float,
    expected_dtype_ids: list[int],
    records: list[dict[str, Any]],
) -> None:
    conn, _ = server.accept()
    with conn:
        for expected_dtype_id in expected_dtype_ids:
            frame_header = recv_exact(conn, HEADER.size)
            request_id, payload_size = HEADER.unpack(frame_header)
            payload = recv_exact(conn, payload_size)
            in_features, rank, batch, block_size, dtype_id, out_features = (
                struct.unpack("!QQQQQQ", payload[:48]))
            assert rank == 2
            assert block_size == 2
            assert dtype_id == expected_dtype_id
            assert in_features == 3
            rows = batch * block_size
            assert rows == 2
            assert out_features == 4
            activation_bytes = len(payload) - 48
            assert activation_bytes == expected_activation_bytes(
                rows, in_features, dtype_id)

            delta = delta_payload(rows, out_features, dtype_id, residual_value)
            meta = json.dumps({
                "backend": "loopback_fake",
                "compute_ms": 0.0,
                "delta_bytes": len(delta),
                "observed_dtype_id": dtype_id,
                "observed_activation_bytes": activation_bytes,
            }).encode()
            body = HEADER.pack(len(meta), len(delta)) + meta + delta
            conn.sendall(HEADER.pack(request_id, len(body)) + body)
            records.append({
                "request_id": request_id,
                "dtype_id": dtype_id,
                "activation_bytes": activation_bytes,
                "delta_bytes": len(delta),
            })

        shutdown_header = recv_exact(conn, HEADER.size)
        shutdown_id, shutdown_size = HEADER.unpack(shutdown_header)
        assert shutdown_id == 0
        assert shutdown_size == 0


class DummyBaseLayer:
    prefix = "model.layers.0.self_attn.q_proj"


class DummyLayer:
    base_layer = DummyBaseLayer()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this smoke")

    import importlib.util

    module_path = ROOT / "vllm/lora/edge_lora_provider.py"
    spec = importlib.util.spec_from_file_location("edge_lora_provider", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    records: list[dict[str, Any]] = []
    thread = threading.Thread(
        target=handle_requests,
        args=(server, 2.0, [0, 1, 2], records),
    )
    thread.start()

    provider = module.EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=port,
        rank=2,
        block_size=2,
        codec_backend="torch_cuda",
    )
    x = torch.ones(2, 3, device="cuda", dtype=torch.float16)
    output = torch.ones(2, 4, device="cuda", dtype=torch.float16)
    provider_meta = []
    output_sums = []
    output_devices = []
    for dtype in ("fp16", "int8", "int4"):
        residual = provider(
            layer=DummyLayer(),
            x=x,
            output=output,
            metadata={
                "req": {
                    "chosen_precision": dtype,
                    "layer_names": ["model.layers.0.self_attn.q_proj"],
                }
            },
        )
        hooked = output + residual
        output_sums.append(float(hooked.sum().item()))
        output_devices.append(str(hooked.device))
        provider_meta.append(dict(provider.last_meta or {}))
    provider.close()
    thread.join(timeout=5)
    server.close()

    expected_sum = float(torch.full_like(output, 3.0).sum().item())
    result = {
        "benchmark": "edge_lora_provider_torch_cuda_codec_loopback_verify",
        "status": "pass"
        if (
            [record["dtype_id"] for record in records] == [0, 1, 2]
            and all(abs(value - expected_sum) < 1e-3 for value in output_sums)
            and all(meta.get("provider_codec_backend") == "torch_cuda"
                    for meta in provider_meta)
            and all(meta.get("activation_codec_backend") == "torch_cuda"
                    for meta in provider_meta)
            and all(meta.get("delta_codec_backend") == "torch_cuda"
                    for meta in provider_meta)
        ) else "fail",
        "records": records,
        "provider_meta": provider_meta,
        "output_sums": output_sums,
        "output_devices": output_devices,
    }
    output_path = (
        ROOT / "multiLora/experiments/"
        "edge_lora_provider_torch_cuda_codec_loopback_verify_20260628.json"
    )
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
