#!/usr/bin/env python3
"""Smoke-test the stage-batch worker protocol against the NumPy worker."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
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


def run_provider_round(
    routed: LayerRoutedEdgeLoRAResidualProvider,
    *,
    qkv: str,
    out: str,
) -> list[list[int]]:
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    accumulator.enqueue(
        layer=make_layer(qkv),
        x=torch.ones(1, 3, dtype=torch.float16),
        output=torch.zeros(1, 4, dtype=torch.float16),
        metadata=metadata,
        group_id="layer0_attn",
    )
    accumulator.enqueue(
        layer=make_layer(out),
        x=torch.ones(1, 4, dtype=torch.float16),
        output=torch.zeros(1, 5, dtype=torch.float16),
        metadata=metadata,
        group_id="layer0_attn",
    )
    futures = accumulator.flush_submit_stage("attention_input")
    results = accumulator.finish(futures)
    if len(results) != 1 or len(results[0]) != 2:
        raise AssertionError("stage-batch smoke expected one two-segment result")
    return [list(residual.shape) for residual in results[0]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9788)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--no-start-worker", action="store_true")
    args = parser.parse_args()

    worker_proc: subprocess.Popen[str] | None = None
    if not args.no_start_worker:
        worker_proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "multiLora" / "experiments"
                    / "remote_lora_block_persistent_numpy_server.py"),
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--seed",
                str(args.seed),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        first_line = worker_proc.stdout.readline().strip()
        event = json.loads(first_line)
        if event.get("event") != "listening":
            raise RuntimeError(f"unexpected worker startup event: {first_line}")
    else:
        wait_for_port(args.host, args.port, args.timeout_s)

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: EdgeLoRAResidualProvider(args.host, 9001, rank=2, dtype="fp16"),
            out: EdgeLoRAResidualProvider(args.host, 9002, rank=2, dtype="fp16"),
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
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    try:
        shapes = [
            run_provider_round(routed, qkv=qkv, out=out)
            for _ in range(args.rounds)
        ]
        meta = routed.last_meta or {}
        result = {
            "ok": True,
            "rounds": args.rounds,
            "shapes": shapes,
            "execution": meta.get("request_scope_stage_batch_plan_execution"),
            "response_decoded": meta.get(
                "request_scope_stage_batch_response_decoded"),
            "persistent_socket": meta.get("stage_batch_worker_persistent_socket"),
            "worker_backend": (
                meta.get("stage_batch_response_worker_meta", {})
                .get("backend")
            ),
            "segment_count": meta.get("stage_batch_worker_segment_count"),
            "provider_roundtrip_ms": meta.get("provider_roundtrip_ms"),
        }
        print(json.dumps(result, sort_keys=True))
    finally:
        routed.close()
        if worker_proc is not None:
            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                worker_proc.kill()


if __name__ == "__main__":
    main()
