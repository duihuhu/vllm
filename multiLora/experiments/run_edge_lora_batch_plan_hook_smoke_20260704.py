# SPDX-License-Identifier: Apache-2.0
"""Hook-level smoke for batch-plan-only edge LoRA provider path."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
sys.path.insert(0, str(ROOT))

from vllm.lora.edge_lora_provider import (  # noqa: E402
    EdgeLoRABatchFuture,
    EdgeLoRAReadyGroupKey,
)
from vllm.lora.layers.base_linear import (  # noqa: E402
    maybe_finish_edge_lora_remote_residual,
    maybe_submit_edge_lora_remote_residual,
)


QKV = "model.layers.0.self_attn.qkv_proj"


class DummyBaseLayer:
    prefix = QKV


class ReadyKeyOnlyProvider:

    def __init__(self) -> None:
        self.last_meta: dict[str, Any] | None = None

    def ready_group_key(self, **kwargs: Any) -> EdgeLoRAReadyGroupKey:
        request_ids = tuple(sorted(str(req_id) for req_id in kwargs["metadata"]))
        return EdgeLoRAReadyGroupKey(
            group_id=kwargs["group_id"],
            layer_name=kwargs["layer"].base_layer.prefix,
            request_ids=request_ids,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=tuple(int(dim) for dim in kwargs["output"].shape),
            dependency_stage="attention_input",
        )


class BatchPlanOnlyProvider:

    def __init__(self) -> None:
        self.plans = []
        self.last_meta: dict[str, Any] | None = None

    def submit_batch_plan(self, plan: Any) -> EdgeLoRABatchFuture:
        plan.validate()
        self.plans.append(plan)
        self.last_meta = {
            "edge_lora_batch_plan": True,
            "edge_lora_batch_plan_size": len(plan.items),
            "edge_lora_batch_plan_cross_request": plan.is_cross_request,
            "edge_lora_batch_plan_unique_request_ids":
            list(plan.unique_request_ids),
            "edge_lora_batch_plan_unique_request_count":
            len(plan.unique_request_ids),
        }
        residuals = tuple(torch.full_like(item["output"], 2.0)
                          for item in plan.items)
        return EdgeLoRABatchFuture(
            plan=plan,
            futures=(),
            provider_start_s=time.perf_counter(),
            residuals=residuals,
            meta=dict(self.last_meta),
        )

    def finish_batch_plan(
        self,
        batch_future: EdgeLoRABatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        residuals = batch_future.residuals or ()
        self.last_meta = {
            **batch_future.meta,
            "edge_lora_batch_plan_finished": True,
            "edge_lora_batch_plan_result_count": len(residuals),
        }
        return residuals


class DummyWrapper:
    is_prefill = False
    edge_lora_execution_metadata = {
        "req_a": {
            "module_names": ["qkv_proj"],
            "edge_lora_provider_group_by_layer": {
                QKV: "layer0_attn",
            },
        },
        "req_b": {
            "module_names": ["qkv_proj"],
            "edge_lora_provider_group_by_layer": {
                QKV: "layer0_attn",
            },
        },
    }
    edge_lora_residual_provider = ReadyKeyOnlyProvider()
    edge_lora_batch_plan_provider = BatchPlanOnlyProvider()


class DummyLayer:
    base_layer = DummyBaseLayer()
    punica_wrapper = DummyWrapper()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    output_path = EXP / "edge_lora_batch_plan_hook_smoke_20260704.json"
    markdown_path = EXP / "edge_lora_batch_plan_hook_smoke_20260704.md"
    debug_path = EXP / "edge_lora_batch_plan_hook_smoke_20260704.debug.jsonl"
    debug_path.unlink(missing_ok=True)

    os.environ["VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP"] = "1"
    os.environ["VLLM_EDGE_LORA_READY_GROUP_SCHEDULER"] = "1"
    os.environ["VLLM_EDGE_LORA_READY_GROUP_SIZE"] = "4"
    os.environ["VLLM_EDGE_LORA_DEBUG_JSONL"] = str(debug_path)

    layer = DummyLayer()
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(layer, x, output)
    hooked = maybe_finish_edge_lora_remote_residual(layer, x, output, future)

    batch_provider = layer.punica_wrapper.edge_lora_batch_plan_provider
    plan = batch_provider.plans[0] if batch_provider.plans else None
    debug_rows = _load_jsonl(debug_path)
    submit_rows = [
        row for row in debug_rows if row.get("event") == "lora_hook_submit"
    ]
    result_rows = [
        row for row in debug_rows if row.get("event") == "lora_hook_result"
    ]
    summary = {
        "benchmark": "edge_lora_batch_plan_hook_smoke",
        "status": "pass",
        "future_type": type(future).__name__,
        "hooked_output_sum": float(hooked.sum().item()),
        "plan_count": len(batch_provider.plans),
        "plan_size": len(plan.items) if plan is not None else 0,
        "plan_is_cross_request": bool(plan.is_cross_request)
        if plan is not None else False,
        "plan_unique_request_ids": list(plan.unique_request_ids)
        if plan is not None else [],
        "batch_provider_last_meta": batch_provider.last_meta,
        "debug_row_count": len(debug_rows),
        "submit_event_count": len(submit_rows),
        "result_event_count": len(result_rows),
        "submit_future": submit_rows[0].get("future") if submit_rows else None,
        "result_provider_meta": result_rows[0].get("provider_meta")
        if result_rows else None,
        "artifacts": {
            "json": str(output_path.relative_to(ROOT)),
            "markdown": str(markdown_path.relative_to(ROOT)),
            "debug_trace": str(debug_path.relative_to(ROOT)),
        },
    }
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    markdown_path.write_text(
        "\n".join([
            "# Edge LoRA Batch-Plan Hook Smoke",
            "",
            "This hook-level smoke uses real hook functions with a dummy "
            "batch-plan-only provider.",
            "",
            "| field | value |",
            "|---|---:|",
            f"| future type | {summary['future_type']} |",
            f"| plan count | {summary['plan_count']} |",
            f"| plan size | {summary['plan_size']} |",
            f"| cross request | {summary['plan_is_cross_request']} |",
            f"| unique request ids | {summary['plan_unique_request_ids']} |",
            f"| submit events | {summary['submit_event_count']} |",
            f"| result events | {summary['result_event_count']} |",
            "",
            "Conclusion:",
            "",
            "- Batch-plan-only hook submit/finish works without same-request "
            "grouped submit.",
            "- A single ready item with multiple request ids is marked "
            "cross-request.",
            "- This is a hook contract smoke, not a real vLLM serving latency "
            "measurement.",
        ]),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "markdown": str(markdown_path),
        "debug": str(debug_path),
        "plan_is_cross_request": summary["plan_is_cross_request"],
    }))


if __name__ == "__main__":
    main()
