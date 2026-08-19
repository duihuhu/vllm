#!/usr/bin/env python3
"""Measure real LoRA residency and one-module residual GEMM on Jetson."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from common import OUTPUT_ROOT, write_json


REMOTE_CODE = r'''import json
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

path = Path(sys.argv[1])
device = "cuda:0"
torch.cuda.empty_cache()
torch.cuda.synchronize(device)
free_before, total = torch.cuda.mem_get_info(device)
allocated_before = torch.cuda.memory_allocated(device)
reserved_before = torch.cuda.memory_reserved(device)
started = time.perf_counter()
state = load_file(str(path), device="cpu")
file_to_cpu_ms = (time.perf_counter() - started) * 1000.0
started = time.perf_counter()
resident = {name: tensor.to(device) for name, tensor in state.items()}
torch.cuda.synchronize(device)
cpu_to_gpu_ms = (time.perf_counter() - started) * 1000.0
free_after, _ = torch.cuda.mem_get_info(device)
allocated_after = torch.cuda.memory_allocated(device)
reserved_after = torch.cuda.memory_reserved(device)
payload = {
    "adapter_name": path.parent.name,
    "adapter_path": str(path),
    "adapter_file_bytes": path.stat().st_size,
    "adapter_tensor_count": len(state),
    "adapter_tensor_bytes_actual_dtype": sum(
        tensor.numel() * tensor.element_size() for tensor in state.values()
    ),
    "device_total_bytes": total,
    "free_before_bytes": free_before,
    "free_after_bytes": free_after,
    "allocated_delta_bytes": allocated_after - allocated_before,
    "reserved_delta_bytes": reserved_after - reserved_before,
    "free_delta_bytes": free_before - free_after,
    "file_to_cpu_ms": file_to_cpu_ms,
    "cpu_to_gpu_ms": cpu_to_gpu_ms,
    "python": sys.executable,
    "torch": torch.__version__,
    "cuda_device": torch.cuda.get_device_name(0),
}
key_a = "context_refiner.0.attention.to_k.lora_A.default.weight"
key_b = "context_refiner.0.attention.to_k.lora_B.default.weight"
if key_a in resident and key_b in resident:
    matrix_a = resident[key_a]
    matrix_b = resident[key_b]
    activation = torch.randn(
        (16, matrix_a.shape[1]), dtype=matrix_a.dtype, device=device
    )
    for _ in range(8):
        residual = (activation @ matrix_a.transpose(0, 1)) @ matrix_b.transpose(0, 1)
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(20):
        started = time.perf_counter()
        residual = (activation @ matrix_a.transpose(0, 1)) @ matrix_b.transpose(0, 1)
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - started) * 1000.0)
    payload.update({
        "module_name": "context_refiner.0.attention.to_k",
        "a_shape": list(matrix_a.shape),
        "b_shape": list(matrix_b.shape),
        "activation_shape": list(activation.shape),
        "activation_dtype": str(activation.dtype),
        "residual_shape": list(residual.shape),
        "residual_bytes": residual.numel() * residual.element_size(),
        "gemm_samples_ms": samples,
        "gemm_median_ms": statistics.median(samples),
        "gemm_p95_ms": sorted(samples)[int(round((len(samples) - 1) * 0.95))],
    })
print(json.dumps(payload))
'''


def _run_one(args: argparse.Namespace, adapter_path: str) -> dict:
    password = os.environ.get(args.password_env)
    askpass = Path("/tmp/theoretical_capacity_askpass.sh")
    env = os.environ.copy()
    env["DISPLAY"] = ":99"
    env["SSH_ASKPASS_REQUIRE"] = "force"
    if password:
        askpass.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$EDGE_SSH_PASSWORD\"\n",
            encoding="utf-8",
        )
        askpass.chmod(0o700)
        env["SSH_ASKPASS"] = str(askpass)
    command = (
        "cd /mnt/ssd/cyn/vllm && source .venv-vllm-jetson/bin/activate "
        f"&& python - {adapter_path}"
    )
    try:
        result = subprocess.run(
            [
                "setsid",
                "-w",
                "ssh",
                "-o",
                "PreferredAuthentications=password",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=10",
                f"{args.user}@{args.host}",
                command,
            ],
            input=REMOTE_CODE + "\n",
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    finally:
        askpass.unlink(missing_ok=True)
    if result.returncode != 0:
        return {
            "adapter_path": adapter_path,
            "source": "blocked",
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    payload["source"] = "measured"
    payload["host"] = args.host
    payload["user"] = args.user
    payload["actual_python_accepted"] = True
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--user", default="test")
    parser.add_argument("--password-env", default="EDGE_SSH_PASSWORD")
    parser.add_argument(
        "--adapter-root",
        default="/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog",
    )
    args = parser.parse_args()
    paths = [
        f"{args.adapter_root}/z-image-turbo-flow-dpo/zit_fdpo_v1.safetensors",
        f"{args.adapter_root}/zimage_distill_patch/model.safetensors",
    ]
    results = [_run_one(args, path) for path in paths]
    payload = {
        "measurement_kind": "real_jetson_lora_residency_and_ab_gemm",
        "host": args.host,
        "user": args.user,
        "actual_python_is_accepted": True,
        "results": results,
        "source": "measured" if all(row["source"] == "measured" for row in results) else "mixed",
        "note": "The activated environment resolves to its actual usable Python path; this is accepted by experiment scope.",
    }
    write_json(OUTPUT_ROOT / "edge_lora_measurements.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
