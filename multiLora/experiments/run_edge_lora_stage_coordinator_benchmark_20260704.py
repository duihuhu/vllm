#!/usr/bin/env python3
"""Controlled benchmark for edge LoRA dependency-stage coordination."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vllm.lora.edge_lora_provider import (  # noqa: E402
    EdgeLoRAGroupedResidualFuture,
    EdgeLoRAReadyGroupAccumulator,
    EdgeLoRAReadyGroupKey,
    EdgeLoRAReadyGroupRuntime,
    EdgeLoRAReadyGroupScheduler,
    EdgeLoRARequestScopeCoordinator,
    EdgeLoRAResidualProvider,
)


QKV = "model.layers.0.self_attn.qkv_proj"
OUT = "model.layers.0.self_attn.o_proj"


def layer(prefix: str) -> Any:
    class DummyBaseLayer:
        pass

    class DummyLayer:
        base_layer = DummyBaseLayer()

    DummyLayer.base_layer.prefix = prefix
    return DummyLayer()


class FakeStageProvider(EdgeLoRAResidualProvider):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.remote_calls: list[dict[str, Any]] = []

    def ready_group_key(self, **kwargs: Any) -> EdgeLoRAReadyGroupKey:
        layer_name = kwargs["layer"].base_layer.prefix
        stage = "attention_output" if layer_name == OUT else "attention_input"
        request_id = next(iter(kwargs["metadata"]))
        return EdgeLoRAReadyGroupKey(
            group_id=kwargs["group_id"],
            layer_name=layer_name,
            request_ids=(request_id, ),
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=tuple(kwargs["output"].shape),
            dependency_stage=stage,
        )

    def _request_remote_delta(self, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        output_flat = kwargs["output_flat"]
        self.remote_calls.append({
            "rows": int(output_flat.shape[0]),
            "input_width": int(kwargs["x_flat"].shape[-1]),
            "output_width": int(output_flat.shape[-1]),
            "wire_dtype": kwargs["wire_dtype"],
            "adapter_identity": kwargs["adapter_identity"],
        })
        values = torch.arange(
            output_flat.numel(),
            dtype=output_flat.dtype,
            device=output_flat.device,
        ).reshape_as(output_flat)
        return values, {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": int(kwargs["x_flat"].numel()),
            "response_payload_bytes": int(output_flat.numel()),
        }


def metadata_for(request_id: str, layer_name: str) -> dict[str, dict[str, Any]]:
    return {
        request_id: {
            "layer_names": [layer_name],
            "edge_lora_adapter_identity": "adapter_a",
            "wire_dtypes_by_layer": {layer_name: "int8"},
        },
    }


def make_provider() -> FakeStageProvider:
    return FakeStageProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )


def run_layer_local_deferred() -> dict[str, Any]:
    provider = make_provider()
    scheduler = EdgeLoRAReadyGroupScheduler(
        provider,
        max_group_size=8,
        force_batch_plan=True,
    )
    runtime = EdgeLoRAReadyGroupRuntime(provider, batch_plan_provider=provider)
    started = time.perf_counter()
    residual_sums: list[float] = []
    for request_id, value in (("req_a", 1.0), ("req_b", 2.0)):
        pending = scheduler.enqueue_pending(
            layer=layer(QKV),
            x=torch.full((1, 3), value, dtype=torch.float16),
            output=torch.zeros(1, 4, dtype=torch.float16),
            metadata=metadata_for(request_id, QKV),
            group_id="layer0_attn",
        )
        result = runtime.finish_ready_outputs([pending])[0]
        residual_sums.append(float(result[0].sum().item()))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "mode": "layer_local_deferred",
        "remote_calls": len(provider.remote_calls),
        "remote_rows": [call["rows"] for call in provider.remote_calls],
        "last_batch_plan_item_count": provider.last_meta.get(
            "batch_plan_item_count") if provider.last_meta else None,
        "last_batch_plan_cross_request": provider.last_meta.get(
            "batch_plan_cross_request") if provider.last_meta else None,
        "elapsed_ms": elapsed_ms,
        "residual_sums": residual_sums,
        "pending_count": scheduler.pending_count(),
    }


def run_request_scope_coordinator() -> dict[str, Any]:
    provider = make_provider()
    coordinator = EdgeLoRARequestScopeCoordinator(
        EdgeLoRAReadyGroupAccumulator(
            provider,
            batch_plan_provider=provider,
            max_group_size=8,
        ))
    started = time.perf_counter()
    item_ids = []
    for request_id, value in (("req_a", 1.0), ("req_b", 2.0)):
        item_ids.append(coordinator.enqueue_ready(
            layer=layer(QKV),
            x=torch.full((1, 3), value, dtype=torch.float16),
            output=torch.zeros(1, 4, dtype=torch.float16),
            metadata=metadata_for(request_id, QKV),
            group_id="layer0_attn",
        ))
    completed = coordinator.flush_stage("attention_input")
    residual_sums = [
        float(coordinator.pop_result(item_id).sum().item())
        for item_id in item_ids
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "mode": "request_scope_coordinator",
        "remote_calls": len(provider.remote_calls),
        "remote_rows": [call["rows"] for call in provider.remote_calls],
        "completed_item_ids": completed,
        "last_batch_plan_item_count": provider.last_meta.get(
            "batch_plan_item_count") if provider.last_meta else None,
        "last_batch_plan_cross_request": provider.last_meta.get(
            "batch_plan_cross_request") if provider.last_meta else None,
        "elapsed_ms": elapsed_ms,
        "residual_sums": residual_sums,
        "pending_count": coordinator.pending_item_count(),
    }


def run_cross_stage_boundary() -> dict[str, Any]:
    provider = make_provider()
    coordinator = EdgeLoRARequestScopeCoordinator(
        EdgeLoRAReadyGroupAccumulator(
            provider,
            batch_plan_provider=provider,
            max_group_size=8,
        ))
    input_id = coordinator.enqueue_ready(
        layer=layer(QKV),
        x=torch.ones(1, 3, dtype=torch.float16),
        output=torch.zeros(1, 4, dtype=torch.float16),
        metadata=metadata_for("req_a", QKV),
        group_id="layer0_attn",
    )
    output_id = coordinator.enqueue_ready(
        layer=layer(OUT),
        x=torch.ones(1, 4, dtype=torch.float16),
        output=torch.zeros(1, 4, dtype=torch.float16),
        metadata=metadata_for("req_a", OUT),
        group_id="layer0_attn",
    )
    input_completed = coordinator.flush_stage("attention_input")
    input_result_present = coordinator.pop_result(input_id) is not None
    output_result_before_flush = coordinator.pop_result(output_id)
    output_completed = coordinator.flush_stage("attention_output")
    output_result_present = coordinator.pop_result(output_id) is not None
    return {
        "mode": "cross_stage_boundary",
        "input_completed": input_completed,
        "output_completed": output_completed,
        "input_result_present": input_result_present,
        "output_result_before_flush": output_result_before_flush is not None,
        "output_result_present": output_result_present,
        "remote_calls": len(provider.remote_calls),
        "pending_count": coordinator.pending_item_count(),
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    modes = result["modes"]
    lines = [
        "# Edge LoRA Stage Coordinator Controlled Benchmark",
        "",
        "| mode | remote calls | remote rows | batch item count | cross request | pending |",
        "|---|---:|---|---:|---|---:|",
    ]
    for mode in modes:
        lines.append(
            f"| {mode['mode']} | {mode.get('remote_calls')} | "
            f"{mode.get('remote_rows', [])} | "
            f"{mode.get('last_batch_plan_item_count', '')} | "
            f"{mode.get('last_batch_plan_cross_request', '')} | "
            f"{mode.get('pending_count')} |")
    boundary = result["cross_stage_boundary"]
    lines.extend([
        "",
        "Cross-stage boundary:",
        "",
        f"- input completed: {boundary['input_completed']}",
        f"- output completed after input flush: {boundary['output_result_before_flush']}",
        f"- output completed after output flush: {boundary['output_completed']}",
        f"- remote calls: {boundary['remote_calls']}",
        "",
        "Conclusion:",
        "",
        "- Layer-local deferred finish still submits each item separately.",
        "- Request-scope coordinator batches same-stage ready work into one "
        "batch-plan remote call.",
        "- Later dependency stages remain pending until their own stage flush.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    output_path = EXP / "edge_lora_stage_coordinator_benchmark_20260704.json"
    markdown_path = EXP / "edge_lora_stage_coordinator_benchmark_20260704.md"
    result = {
        "benchmark": "edge_lora_stage_coordinator_benchmark",
        "modes": [
            run_layer_local_deferred(),
            run_request_scope_coordinator(),
        ],
        "cross_stage_boundary": run_cross_stage_boundary(),
        "artifacts": {
            "json": str(output_path.relative_to(ROOT)),
            "markdown": str(markdown_path.relative_to(ROOT)),
        },
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_markdown(result, markdown_path)
    print(json.dumps({
        "output": str(output_path),
        "markdown": str(markdown_path),
    }))


if __name__ == "__main__":
    main()
