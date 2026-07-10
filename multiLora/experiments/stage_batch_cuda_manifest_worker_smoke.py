#!/usr/bin/env python3
"""Smoke-test real-weight manifest stage-batch CUDA worker metadata."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vllm.lora.edge_lora_provider import (  # noqa: E402
    EdgeLoRAReadyGroupAccumulator,
    EdgeLoRAResidualProvider,
    LayerRoutedEdgeLoRAResidualProvider,
)


def wait_for_port(host: str, port: int, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"worker did not listen on {host}:{port}")


def make_layer(prefix: str) -> Any:
    class DummyBaseLayer:
        pass

    class DummyLayer:
        base_layer = DummyBaseLayer()

    DummyLayer.base_layer.prefix = prefix
    return DummyLayer()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--wire-dtype", default="int8",
                        choices=["fp16", "int8", "int4"])
    args = parser.parse_args()

    wait_for_port(args.host, args.port, args.timeout_s)

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
            "wire_dtypes_by_layer": {
                qkv: args.wire_dtype,
                out: args.wire_dtype,
            },
        },
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: EdgeLoRAResidualProvider(args.host, 9001, rank=24, dtype="fp16"),
            out: EdgeLoRAResidualProvider(args.host, 9002, rank=8, dtype="fp16"),
        },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "stage_batch_host": args.host,
                "stage_batch_port": args.port,
                "stage_batch_timeout_s": args.timeout_s,
                "stage_batch_codec_backend": "torch_cuda",
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    try:
        accumulator = EdgeLoRAReadyGroupAccumulator(
            routed,
            batch_plan_provider=routed,
            max_group_size=8,
        )
        accumulator.enqueue(
            layer=make_layer(qkv),
            x=torch.ones(args.rows, 1024, dtype=torch.float16),
            output=torch.zeros(args.rows, 4096, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        accumulator.enqueue(
            layer=make_layer(out),
            x=torch.ones(args.rows, 2048, dtype=torch.float16),
            output=torch.zeros(args.rows, 1024, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        futures = accumulator.flush_submit_stage("attention_input")
        results = accumulator.finish(futures)
        meta = routed.last_meta or {}
        worker_meta = meta.get("stage_batch_response_worker_meta", {})
        result = {
            "ok": True,
            "execution": meta.get("request_scope_stage_batch_plan_execution"),
            "response_decoded": meta.get(
                "request_scope_stage_batch_response_decoded"),
            "provider_fallback": meta.get("provider_fallback", False),
            "segment_count": meta.get("stage_batch_worker_segment_count"),
            "worker_meta": worker_meta,
            "shapes": [
                list(residual.shape) if residual is not None else None
                for residual in results[0]
            ] if results else [],
        }
        quality_safe = (
            worker_meta.get("quality_safe") is True
            and worker_meta.get("real_weight_segments") == result["segment_count"]
            and worker_meta.get("synthetic_weight_segments") == 0
        )
        result["quality_safe_worker"] = quality_safe
        print(json.dumps(result, sort_keys=True))
        if not quality_safe:
            raise SystemExit(2)
    finally:
        routed.close()


if __name__ == "__main__":
    main()
