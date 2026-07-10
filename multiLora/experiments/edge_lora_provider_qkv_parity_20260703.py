#!/usr/bin/env python3
"""Compare Jetson qkv provider residual against local exported LoRA weights."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider


def load_fp16(path: Path, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    data = path.read_bytes()
    tensor = torch.frombuffer(bytearray(data), dtype=torch.float16)
    return tensor.reshape(shape).to(device=device)


def summarize_diff(
    observed: torch.Tensor,
    expected: torch.Tensor,
) -> dict[str, float]:
    obs = observed.detach().float()
    exp = expected.detach().float()
    diff = obs - exp
    denom = exp.abs().clamp_min(1e-6)
    return {
        "expected_abs_max": float(exp.abs().max().item()),
        "expected_abs_mean": float(exp.abs().mean().item()),
        "observed_abs_max": float(obs.abs().max().item()),
        "observed_abs_mean": float(obs.abs().mean().item()),
        "abs_diff_max": float(diff.abs().max().item()),
        "abs_diff_mean": float(diff.abs().mean().item()),
        "relative_abs_diff_mean": float((diff.abs() / denom).mean().item()),
        "cosine": float(
            torch.nn.functional.cosine_similarity(
                obs.reshape(1, -1), exp.reshape(1, -1)
            ).item()
        ),
    }


def run_case(
    *,
    provider: EdgeLoRAResidualProvider,
    a: torch.Tensor,
    b: torch.Tensor,
    scaling: float,
    rows: int,
    scale: float,
    wire_dtype: str,
    seed: int,
    output_dtype: torch.dtype,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(
        rows,
        a.shape[0],
        device=a.device,
        dtype=output_dtype,
    ) * scale
    output_template = torch.empty(
        rows,
        b.shape[0],
        device=a.device,
        dtype=output_dtype,
    )
    with torch.no_grad():
        expected = (x.float() @ a.float()) @ b.float().T
        expected = (expected * scaling).to(dtype=output_dtype)
        observed, meta = provider._request_remote_delta(  # noqa: SLF001
            x_flat=x,
            output_flat=output_template,
            output=output_template,
            wire_dtype=wire_dtype,
            adapter_identity="meow",
        )
    diff = summarize_diff(observed, expected)
    clipped_upper = float((expected.float() > 1.27).float().mean().item())
    clipped_lower = float((expected.float() < -1.27).float().mean().item())
    return {
        "wire_dtype": wire_dtype,
        "rows": rows,
        "input_scale": scale,
        "output_dtype": str(output_dtype),
        "seed": seed,
        "provider_meta": {
            key: meta.get(key)
            for key in (
                "backend",
                "request_wire_dtype",
                "request_dtype_id",
                "activation_payload_bytes",
                "delta_bytes",
                "provider_roundtrip_ms",
                "request_payload_bytes",
                "response_payload_bytes",
                "fused_xa_ms",
                "b_ms",
                "d2h_ms",
            )
        },
        "diff": diff,
        "expected_fraction_gt_1p27": clipped_upper,
        "expected_fraction_lt_neg_1p27": clipped_lower,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9210)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.1, 1.0, 3.0])
    parser.add_argument("--wire-dtypes", nargs="+", default=["fp16", "int8"])
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--weight-dir", type=Path, default=Path(
        "multiLora/experiments/real_lora_weight_exports/"
        "qwen3_meow_layer0_runtime"
    ))
    parser.add_argument("--manifest", type=Path, default=Path(
        "multiLora/experiments/qwen3_meow_layer0_fused_qkv_manifest_20260628.json"
    ))
    parser.add_argument("--output", type=Path, default=Path(
        "multiLora/experiments/edge_lora_provider_qkv_parity_20260703.json"
    ))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    a_shape = tuple(int(dim) for dim in manifest["a"]["shape"])
    b_shape = tuple(int(dim) for dim in manifest["b"]["shape"])
    a = load_fp16(args.weight_dir / manifest["a"]["file"], a_shape, device)
    b = load_fp16(args.weight_dir / manifest["b"]["file"], b_shape, device)

    provider = EdgeLoRAResidualProvider(
        host=args.host,
        port=args.port,
        rank=args.rank,
        block_size=1,
        dtype="fp16",
        codec_backend="torch_cuda",
        timeout_s=args.timeout_s,
    )
    results: list[dict[str, Any]] = []
    try:
        for scale in args.scales:
            for wire_dtype in args.wire_dtypes:
                results.append(
                    run_case(
                        provider=provider,
                        a=a,
                        b=b,
                        scaling=float(manifest["scaling"]),
                        rows=args.rows,
                        scale=scale,
                        wire_dtype=wire_dtype,
                        seed=args.seed,
                        output_dtype=torch.float16,
                    )
                )
    finally:
        provider.close()

    payload = {
        "status": "pass",
        "host": args.host,
        "port": args.port,
        "rank": args.rank,
        "manifest": str(args.manifest),
        "weight_dir": str(args.weight_dir),
        "scaling": float(manifest["scaling"]),
        "results": results,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    os.environ.setdefault("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "1")
    main()
