#!/usr/bin/env python3
"""Verify a vLLM-like edge LoRA runtime path against Jetson real q_proj."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vllm.lora.edge_lora_metadata import (
    materialize_edge_lora_runtime_metadata,
)
from vllm.lora.layers.base_linear import maybe_apply_edge_lora_remote_residual
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin

class ConcretePunicaWrapper(PunicaWrapperBase):
    def add_shrink(self, *args, **kwargs):
        raise NotImplementedError

    def add_expand(self, *args, **kwargs):
        raise NotImplementedError

    def add_lora_embedding(self, *args, **kwargs):
        raise NotImplementedError

    def add_lora_linear(self, *args, **kwargs):
        raise NotImplementedError

    def add_lora_logits(self, *args, **kwargs):
        raise NotImplementedError


class CapturingLoRAManager:
    def __init__(self):
        self.lora_requests = None
        self.mapping = None

    def set_active_adapters(self, lora_requests, mapping):
        self.lora_requests = lora_requests
        self.mapping = mapping


class RuntimePathRunner(LoRAModelRunnerMixin):
    def __init__(self):
        self.lora_manager = CapturingLoRAManager()


def build_input_batch(metadata, rank: int) -> InputBatch:
    input_batch = InputBatch(
        max_num_reqs=2,
        max_model_len=16,
        max_num_batched_tokens=16,
        device=torch.device("cpu"),
        pin_memory=False,
        vocab_size=32000,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    lora_request = LoRARequest(
        lora_name="qwen2p5_3b_gsm8k_layer0_qproj",
        lora_int_id=1,
        lora_path="/not/needed/for/runtime/path/smoke",
    )
    request = CachedRequestState(
        req_id="req_0",
        prompt_token_ids=[1],
        sampling_params=SamplingParams(),
        pooling_params=None,
        mm_features=[],
        block_ids=([0],),
        generator=None,
        num_computed_tokens=0,
        output_token_ids=[],
        lora_request=lora_request,
    )
    input_batch.add_request(request)
    input_batch.update_edge_lora_execution_metadata(metadata, {"req_0"})
    # Sanity check the adapter rank used by the remote worker is visible in
    # metadata, even though vLLM local LoRA mapping tracks adapter id rather
    # than rank.
    assert metadata["req_0"]["edge_lora_provider"]["rank"] == rank
    return input_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--port", type=int, default=9067)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "multiLora/experiments/"
        "edge_lora_runtime_path_jetson_verify_20260628.json",
    )
    args = parser.parse_args()

    decisions = {
        "req_0": {
            "adapter_id": 1,
            "chosen_policy": "partial_fp16_qproj_k1_b1",
            "chosen_precision": "fp16",
            "chosen_placement": "partial_k1",
            "active_layers": 1,
            "block_layers": 1,
            "module_names": ["q_proj"],
            "active_layer_ids": [0],
            "remote_ms": 0.0,
            "wire_bytes": args.rows * (args.in_features + args.out_features) * 2,
        }
    }
    metadata = materialize_edge_lora_runtime_metadata(
        decisions,
        total_layers=36,
        provider_config={
            "type": "jetson_cuda",
            "host": args.host,
            "port": args.port,
            "rank": args.rank,
            "block_size": args.rows,
            "dtype": "fp16",
        },
    )

    input_batch = build_input_batch(metadata, args.rank)
    runner = RuntimePathRunner()
    runner.set_active_loras(
        input_batch,
        np.array([args.rows], dtype=np.int32),
        np.array([1], dtype=np.int32),
    )
    mapping = runner.lora_manager.mapping
    assert mapping is not None

    wrapper = ConcretePunicaWrapper(
        max_num_batched_tokens=max(args.rows, 1),
        max_batches=1,
        device=torch.device("cpu"),
    )
    wrapper._update_base_metadata(
        mapping,
        lora_index_to_id=[None, 1],
        max_loras=1,
        vocab_size=32000,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.q_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = wrapper

    x = torch.ones(args.rows, args.in_features)
    output = torch.zeros(args.rows, args.out_features)
    start = time.perf_counter()
    hooked = maybe_apply_edge_lora_remote_residual(DummyLayer(), x, output)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    provider = wrapper.edge_lora_residual_provider
    provider_meta = getattr(provider, "last_meta", None)
    provider_key = list(getattr(provider, "config_key", ()))
    if provider is not None:
        provider.close()

    residual = hooked - output
    residual_sum = float(residual.sum().item())
    checks = {
        "input_batch_metadata_retained": (
            input_batch.edge_lora_execution_metadata == metadata
        ),
        "lora_mapping_metadata_forwarded": (
            mapping.edge_lora_execution_metadata == metadata
        ),
        "punica_metadata_retained": (
            wrapper.edge_lora_execution_metadata == metadata
        ),
        "punica_provider_resolved": provider is not None,
        "hooked_output_shape_matches": tuple(hooked.shape) == tuple(output.shape),
        "remote_residual_added": bool(torch.any(hooked != output).item()),
        "residual_is_finite": bool(torch.isfinite(residual).all().item()),
        "residual_sum_is_number": not math.isnan(residual_sum),
        "backend_is_real_weight_cuda": (
            provider_meta is not None
            and provider_meta.get("backend")
            == "cuda_real_weight_fused_xa_cublas_b"
        ),
    }
    result = {
        "benchmark": "edge_lora_runtime_path_jetson_verify",
        "date": "2026-06-28",
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "materialized_metadata": metadata,
        "prompt_lora_mapping": [int(item) for item in mapping.prompt_mapping],
        "token_lora_mapping": [int(item) for item in mapping.index_mapping],
        "lora_requests": [
            request.lora_name for request in runner.lora_manager.lora_requests
        ],
        "provider_key": provider_key,
        "provider_meta": provider_meta,
        "residual_shape": list(residual.shape),
        "residual_sum": residual_sum,
        "residual_abs_mean": float(residual.abs().mean().item()),
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "Runs a vLLM-like runtime path without full model forward.",
            "Covers InputBatch, set_active_loras, LoRAMapping, Punica base provider resolution, LoRA hook, and Jetson real q_proj residual.",
            "Does not require vllm._C because the 5090 environment lacks a full editable/precompiled vLLM install.",
        ],
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
