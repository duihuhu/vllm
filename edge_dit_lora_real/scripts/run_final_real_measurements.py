#!/usr/bin/env python3
"""Collect real cloud-GPU and cloud-to-edge LoRA measurement data."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import socket
import statistics
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from experiment_common import (
    PROCESSED_ROOT,
    RAW_ROOT,
    ensure_layout,
    percentile,
    utc_timestamp,
    write_json,
)


FRAME_HEADER = struct.Struct("!I")


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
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


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _time_call(device: str, function, *args, **kwargs) -> tuple[Any, float]:
    _sync(device)
    started = time.perf_counter()
    value = function(*args, **kwargs)
    _sync(device)
    return value, (time.perf_counter() - started) * 1000.0


def _cuda_event_time_call(device: str, function, *args, **kwargs) -> tuple[Any, float]:
    if not device.startswith("cuda"):
        raise ValueError("CUDA Event timing requires a CUDA device")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    value = function(*args, **kwargs)
    end.record()
    end.synchronize()
    return value, float(start.elapsed_time(end))


def _rss_bytes() -> int:
    fields = Path("/proc/self/statm").read_text(encoding="utf-8").split()
    return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")


def _gpu_snapshot(device: str) -> dict[str, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def _nvidia_smi() -> str | None:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,power.draw,"
                "utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _module_aliases(name: str) -> list[str]:
    aliases = [name]
    for prefix in ("transformer.", "diffusion_model.", "model."):
        if name.startswith(prefix):
            aliases.append(name[len(prefix) :])
    return aliases


def _select_module(
    state: dict[str, torch.Tensor],
    requested_module_name: str | None = None,
) -> tuple[str, torch.Tensor, torch.Tensor]:
    for key, a in state.items():
        marker = ".lora_A."
        if marker not in key:
            continue
        prefix, suffix = key.split(marker, 1)
        b = state.get(f"{prefix}.lora_B.{suffix}")
        aliases = _module_aliases(prefix)
        if b is not None and (
            requested_module_name is None or requested_module_name in aliases
        ):
            return requested_module_name or aliases[-1], a, b
    if requested_module_name is not None:
        raise RuntimeError(f"adapter has no LoRA pair for {requested_module_name}")
    raise RuntimeError("adapter has no standard LoRA A/B pair")


def _tensor_bytes(tensors: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def measure_cloud_resource(
    adapter_path: Path,
    device: str,
    requested_module_name: str | None = None,
) -> tuple[dict[str, Any], str, torch.Tensor, torch.Tensor]:
    """Measure one real adapter's host and cloud-GPU residency costs."""
    torch.cuda.empty_cache()
    before_gpu = _gpu_snapshot(device)
    before_rss = _rss_bytes()
    state, file_to_cpu_ms = _time_call(
        device, lambda: load_file(str(adapter_path), device="cpu")
    )
    after_cpu_rss = _rss_bytes()
    payload_bytes = _tensor_bytes(state)
    module_name, module_a, module_b = _select_module(
        state, requested_module_name
    )
    gpu_state, cpu_to_gpu_ms = _time_call(
        device, lambda: {name: value.to(device) for name, value in state.items()}
    )
    after_gpu = _gpu_snapshot(device)
    a_key = next(key for key, value in state.items() if value is module_a)
    b_key = next(key for key, value in state.items() if value is module_b)
    gpu_a = gpu_state[a_key]
    gpu_b = gpu_state[b_key]
    del gpu_state
    del state
    torch.cuda.empty_cache()
    return (
        {
            "adapter_path": str(adapter_path),
            "payload_tensor_bytes": payload_bytes,
            "file_to_cpu_ms": file_to_cpu_ms,
            "cpu_rss_delta_bytes": after_cpu_rss - before_rss,
            "cpu_to_gpu_ms": cpu_to_gpu_ms,
            "cloud_gpu_before": before_gpu,
            "cloud_gpu_after": after_gpu,
            "cloud_hbm_allocated_delta_bytes": after_gpu["allocated_bytes"]
            - before_gpu["allocated_bytes"],
            "cloud_hbm_reserved_delta_bytes": after_gpu["reserved_bytes"]
            - before_gpu["reserved_bytes"],
            "cloud_free_memory_delta_bytes": before_gpu["free_bytes"]
            - after_gpu["free_bytes"],
        },
        module_name,
        gpu_a,
        gpu_b,
    )


def _encode_fp16(x: torch.Tensor) -> bytes:
    return x.detach().to(dtype=torch.float16).cpu().contiguous().numpy().tobytes()


def profile_rpc(
    *,
    host: str,
    port: int,
    adapter_id: str,
    module_name: str,
    x: torch.Tensor,
    out_features: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Execute one actual TCP request against the profiled edge worker."""
    rows, in_features = x.reshape(-1, x.shape[-1]).shape
    x = x.reshape(rows, in_features)
    request_started = time.perf_counter()
    encode_started = time.perf_counter()
    activation_payload = _encode_fp16(x)
    cloud_activation_encode_ms = (time.perf_counter() - encode_started) * 1000.0
    header_payload = json.dumps(
        {
            "op": "profile_lora_residual",
            "adapter_id": adapter_id,
            "module_name": module_name,
            "rows": rows,
            "in_features": in_features,
            "out_features": out_features,
            "precision": "fp16",
        },
        sort_keys=True,
    ).encode("utf-8")
    connect_started = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout_s) as connection:
        connection.settimeout(timeout_s)
        cloud_connect_ms = (time.perf_counter() - connect_started) * 1000.0
        header_started = time.perf_counter()
        header_frame_bytes = send_frame(connection, header_payload)
        cloud_header_send_ms = (time.perf_counter() - header_started) * 1000.0
        send_started = time.perf_counter()
        activation_frame_bytes = send_frame(connection, activation_payload)
        cloud_activation_send_ms = (time.perf_counter() - send_started) * 1000.0
        profile_started = time.perf_counter()
        profile_payload = recv_frame(connection)
        cloud_profile_recv_ms = (time.perf_counter() - profile_started) * 1000.0
        profile = json.loads(profile_payload.decode("utf-8"))
        if not profile.get("ok"):
            raise RuntimeError(profile.get("error", profile))
        delta_started = time.perf_counter()
        delta_payload = recv_frame(connection)
        cloud_delta_recv_ms = (time.perf_counter() - delta_started) * 1000.0
    decode_started = time.perf_counter()
    delta = torch.frombuffer(bytearray(delta_payload), dtype=torch.float16)
    delta = delta.reshape(rows, out_features).to(x.device)
    _sync(str(x.device))
    cloud_delta_decode_h2d_ms = (time.perf_counter() - decode_started) * 1000.0
    elapsed_ms = (time.perf_counter() - request_started) * 1000.0
    if delta.shape != (rows, out_features):
        raise RuntimeError(f"unexpected edge delta shape: {tuple(delta.shape)}")
    return {
        "adapter_id": adapter_id,
        "module_name": module_name,
        "rows": rows,
        "in_features": in_features,
        "out_features": out_features,
        "cloud_activation_encode_ms": cloud_activation_encode_ms,
        "cloud_connect_ms": cloud_connect_ms,
        "cloud_header_send_ms": cloud_header_send_ms,
        "cloud_activation_send_ms": cloud_activation_send_ms,
        "cloud_profile_recv_ms": cloud_profile_recv_ms,
        "cloud_delta_recv_ms": cloud_delta_recv_ms,
        "cloud_delta_decode_h2d_ms": cloud_delta_decode_h2d_ms,
        "total_elapsed_ms": elapsed_ms,
        "tx_header_frame_bytes": header_frame_bytes,
        "tx_activation_frame_bytes": activation_frame_bytes,
        "rx_profile_frame_bytes": len(profile_payload) + FRAME_HEADER.size,
        "rx_delta_frame_bytes": len(delta_payload) + FRAME_HEADER.size,
        "tx_total_frame_bytes": header_frame_bytes + activation_frame_bytes,
        "rx_total_frame_bytes": len(profile_payload)
        + FRAME_HEADER.size
        + len(delta_payload)
        + FRAME_HEADER.size,
        "edge_profile": profile,
    }


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty measurement set")
    return {
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "p95": percentile(values, 95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=Path(
            "/workspace/edge_dit_lora_real/adapters/catalog/"
            "zimage_distill_patch/adapter_model.safetensors"
        ),
    )
    parser.add_argument("--edge-host", default="100.119.106.3")
    parser.add_argument("--edge-port", type=int, default=9263)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--request-count", type=int, default=10)
    parser.add_argument("--client-concurrency", type=int)
    parser.add_argument("--module-name")
    parser.add_argument("--local-repeat", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--cloud-gpu-price-per-hour", type=float, default=2.5)
    args = parser.parse_args()
    if args.request_count < 1:
        raise ValueError("request-count must be positive")
    client_concurrency = args.client_concurrency or args.request_count
    if client_concurrency < 1:
        raise ValueError("client-concurrency must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("this formal cloud measurement requires CUDA")

    ensure_layout()
    resource, module_name, a, b = measure_cloud_resource(
        args.adapter_path, args.device, args.module_name
    )
    in_features = int(a.shape[1])
    out_features = int(b.shape[0])
    x = torch.randn(args.rows, in_features, dtype=torch.float16, device=args.device)
    local_delta, local_warmup_ms = _time_call(
        args.device, lambda: (x.float() @ a.float().t()) @ b.float().t()
    )
    _, local_cuda_event_warmup_ms = _cuda_event_time_call(
        args.device, lambda: (x.float() @ a.float().t()) @ b.float().t()
    )
    local_compute_samples_ms = [
        _time_call(
            args.device, lambda: (x.float() @ a.float().t()) @ b.float().t()
        )[1]
        for _ in range(args.local_repeat)
    ]
    local_compute_ms = statistics.fmean(local_compute_samples_ms)
    local_cuda_event_samples_ms = [
        _cuda_event_time_call(
            args.device, lambda: (x.float() @ a.float().t()) @ b.float().t()
        )[1]
        for _ in range(args.local_repeat)
    ]
    local_cuda_event_ms = statistics.fmean(local_cuda_event_samples_ms)
    rpc_tensor_bytes = (
        x.numel() * x.element_size()
        + local_delta.numel() * local_delta.element_size()
    )

    edge_warmup = profile_rpc(
        host=args.edge_host,
        port=args.edge_port,
        adapter_id="zimage_distill_patch_copy_0",
        module_name=module_name,
        x=x,
        out_features=out_features,
        timeout_s=args.timeout_s,
    )
    single = profile_rpc(
        host=args.edge_host,
        port=args.edge_port,
        adapter_id="zimage_distill_patch_copy_0",
        module_name=module_name,
        x=x,
        out_features=out_features,
        timeout_s=args.timeout_s,
    )

    def run_one(index: int) -> dict[str, Any]:
        started = time.perf_counter()
        row = profile_rpc(
            host=args.edge_host,
            port=args.edge_port,
            adapter_id=f"zimage_distill_patch_copy_{index}",
            module_name=module_name,
            x=x,
            out_features=out_features,
            timeout_s=args.timeout_s,
        )
        row["request_index"] = index
        row["client_start_s"] = started
        row["client_end_s"] = time.perf_counter()
        return row

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=client_concurrency
    ) as executor:
        concurrency_rows = list(executor.map(run_one, range(args.request_count)))
    events = []
    for row in concurrency_rows:
        events.extend(
            [(row["client_start_s"], 1), (row["client_end_s"], -1)])
    active = 0
    peak_inflight = 0
    for _, delta in sorted(events, key=lambda event: (event[0], -event[1])):
        active += delta
        peak_inflight = max(peak_inflight, active)

    cloud_hbm_delta = max(0, int(resource["cloud_hbm_allocated_delta_bytes"]))
    memory_only_extra_rpc_capacity = cloud_hbm_delta // max(1, rpc_tensor_bytes)
    cloud_gpu_hours_local_lora = (
        local_compute_ms * args.request_count / 3_600_000.0
    )
    cloud_gpu_hours_edge_lora = 0.0
    cost_saved_usd = (
        cloud_gpu_hours_local_lora - cloud_gpu_hours_edge_lora
    ) * args.cloud_gpu_price_per_hour
    payload = {
        "run_id": utc_timestamp(),
        "measurement_kind": "real_cloud_gpu_and_real_tcp_edge_rpc",
        "environment": {
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(args.device),
            "edge_host": args.edge_host,
            "edge_port": args.edge_port,
            "nvidia_smi_before_or_after": _nvidia_smi(),
        },
        "request_definition": {
            "kind": "one standard-LoRA residual RPC",
            "adapter": "zimage_distill_patch",
            "module_name": module_name,
            "rows": args.rows,
            "in_features": in_features,
            "out_features": out_features,
            "wire_precision": "fp16",
            "note": "This is an actual provider/worker-compatible LoRA "
            "residual request, not a simulated network transfer.",
        },
        "cloud_lora_resource": resource,
        "local_cloud_lora_reference": {
            "gpu_compute_ms": local_compute_ms,
            "warmup_gpu_compute_ms": local_warmup_ms,
            "gpu_compute_samples_ms": local_compute_samples_ms,
            "cuda_event_compute_ms": local_cuda_event_ms,
            "warmup_cuda_event_compute_ms": local_cuda_event_warmup_ms,
            "cuda_event_compute_samples_ms": local_cuda_event_samples_ms,
            "delta_bytes": local_delta.numel() * local_delta.element_size(),
        },
        "edge_warmup": edge_warmup,
        "single_real_rpc": single,
        "concurrency": {
            "requested_concurrent_requests": args.request_count,
            "configured_client_concurrency": client_concurrency,
            "distinct_adapter_ids": args.request_count,
            "peak_client_inflight_requests": peak_inflight,
            "rows": concurrency_rows,
            "latency_ms": _summarize(
                [row["total_elapsed_ms"] for row in concurrency_rows]
            ),
            "successful_requests": len(concurrency_rows),
        },
        "capacity": {
            "offloaded_cloud_hbm_bytes": cloud_hbm_delta,
            "observed_single_rpc_cloud_tensor_bytes": rpc_tensor_bytes,
            "memory_only_extra_concurrent_rpc_upper_bound": (
                memory_only_extra_rpc_capacity
            ),
            "validated_concurrent_rpc_count": args.request_count,
            "scope": "LoRA-residual RPC component only; this is not a claim "
            "about full Z-Image end-to-end admission.",
        },
        "ten_request_cost": {
            "request_count": args.request_count,
            "cloud_gpu_price_per_hour_assumption": args.cloud_gpu_price_per_hour,
            "pure_cloud_lora_gpu_hours": cloud_gpu_hours_local_lora,
            "edge_offloaded_lora_cloud_gpu_hours": cloud_gpu_hours_edge_lora,
            "cloud_gpu_hours_saved": (
                cloud_gpu_hours_local_lora - cloud_gpu_hours_edge_lora
            ),
            "cloud_gpu_cost_saved_usd": cost_saved_usd,
            "synchronous_edge_wall_time_ms": sum(
                row["total_elapsed_ms"] for row in concurrency_rows
            ),
            "note": "GPU-hour savings measure only cloud LoRA GEMM avoided. "
            "Network waiting and base-model compute are reported separately "
            "and are not represented as savings.",
        },
    }
    raw_path = RAW_ROOT / "final_real" / payload["run_id"] / "measurements.json"
    processed_path = PROCESSED_ROOT / "final_real_measurements.json"
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    print(
        json.dumps(
            {"raw_path": str(raw_path), "processed_path": str(processed_path)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
