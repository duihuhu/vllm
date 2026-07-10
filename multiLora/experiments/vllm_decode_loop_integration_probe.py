#!/usr/bin/env python3
"""Probe the vLLM decode-loop boundary for edge-owned LoRA scheduling.

This script does not patch vLLM.  It mirrors the relevant data flow:

1. SchedulerOutput carries scheduled request IDs and token counts.
2. GPUModelRunner updates a persistent InputBatch.
3. InputBatch.make_lora_inputs builds token/prompt LoRA mappings.
4. A runtime LoRA policy attaches per-request remote execution metadata.

The output is intended to make the eventual vLLM integration points concrete
before touching the main runtime.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any


@dataclass(frozen=True)
class LoRARequestLite:
    lora_name: str
    lora_int_id: int
    adapter_id: int


@dataclass
class RequestStateLite:
    req_id: str
    lora_request: LoRARequestLite | None
    num_computed_tokens: int = 0
    output_tokens: int = 0


class InputBatchLite:
    """Small mirror of the LoRA-related fields in GPU InputBatch."""

    def __init__(self) -> None:
        self.requests: list[RequestStateLite] = []
        self.req_id_to_index: dict[str, int] = {}
        self.lora_id_to_lora_request: dict[int, LoRARequestLite] = {}
        self.lora_id_to_request_ids: dict[int, set[str]] = defaultdict(set)

    def add_request(self, request: RequestStateLite) -> None:
        if request.req_id in self.req_id_to_index:
            return
        self.req_id_to_index[request.req_id] = len(self.requests)
        self.requests.append(request)
        if request.lora_request is not None:
            lora_id = request.lora_request.lora_int_id
            self.lora_id_to_lora_request[lora_id] = request.lora_request
            self.lora_id_to_request_ids[lora_id].add(request.req_id)

    def remove_unscheduled(self, scheduled_req_ids: set[str]) -> None:
        kept = [req for req in self.requests if req.req_id in scheduled_req_ids]
        self.requests = []
        self.req_id_to_index = {}
        self.lora_id_to_lora_request = {}
        self.lora_id_to_request_ids = defaultdict(set)
        for request in kept:
            self.add_request(request)

    def make_lora_inputs(
        self,
        num_scheduled_tokens: dict[str, int],
        num_sampled_tokens: dict[str, int],
    ) -> dict[str, Any]:
        prompt_lora_mapping: list[int] = []
        token_lora_mapping: list[int] = []
        req_lora_mapping: dict[str, int] = {}
        for request in self.requests:
            lora_id = (
                request.lora_request.lora_int_id
                if request.lora_request is not None
                else 0
            )
            req_lora_mapping[request.req_id] = lora_id
            prompt_lora_mapping.extend(
                [lora_id] * int(num_sampled_tokens.get(request.req_id, 0))
            )
            token_lora_mapping.extend(
                [lora_id] * int(num_scheduled_tokens.get(request.req_id, 0))
            )
        return {
            "req_lora_mapping": req_lora_mapping,
            "prompt_lora_mapping": prompt_lora_mapping,
            "token_lora_mapping": token_lora_mapping,
            "active_lora_ids": sorted(self.lora_id_to_lora_request),
        }


def load_runtime_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("runtime_probe_source", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import runtime prototype from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_edge_metadata_module() -> Any:
    path = Path("vllm/lora/edge_lora_metadata.py")
    spec = importlib.util.spec_from_file_location("edge_lora_metadata_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import edge metadata helper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def active_layers_for_decision(decision: dict[str, Any], total_layers: int) -> list[int]:
    active_layers = int(float(decision["active_layers"]))
    placement = str(decision["chosen_placement"])
    if active_layers >= total_layers or placement == "full":
        return list(range(total_layers))
    if "balanced" in placement:
        early = active_layers // 2
        late = active_layers - early
        return list(range(early)) + list(range(total_layers - late, total_layers))
    return list(range(total_layers - active_layers, total_layers))


def block_ranges(layers: list[int], block_layers: int) -> list[list[int]]:
    if not layers:
        return []
    ranges: list[list[int]] = []
    current = [layers[0]]
    for layer in layers[1:]:
        previous = current[-1]
        same_block = layer // block_layers == previous // block_layers
        adjacent = layer == previous + 1
        if same_block and adjacent:
            current.append(layer)
        else:
            ranges.append(current)
            current = [layer]
    ranges.append(current)
    return ranges


def build_remote_call_groups(
    decisions: dict[str, dict[str, Any]],
    total_layers: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for req_id, decision in decisions.items():
        block_layers = int(float(decision["block_layers"]))
        layers = active_layers_for_decision(decision, total_layers)
        for layer_range in block_ranges(layers, block_layers):
            key = (
                str(decision["chosen_policy"]),
                str(decision["chosen_precision"]),
                str(decision["chosen_placement"]),
                block_layers,
                tuple(layer_range),
            )
            entry = grouped.setdefault(
                key,
                {
                    "policy": key[0],
                    "precision": key[1],
                    "placement": key[2],
                    "block_layers": block_layers,
                    "layer_range": [layer_range[0], layer_range[-1]],
                    "request_ids": [],
                    "adapter_ids": [],
                    "wire_bytes": 0.0,
                    "remote_ms": 0.0,
                    "compute_ms": 0.0,
                },
            )
            entry["request_ids"].append(req_id)
            entry["adapter_ids"].append(int(decision["adapter_id"]))
            scale = len(layer_range) / max(float(decision["active_layers"]), 1.0)
            entry["wire_bytes"] += float(decision["wire_bytes"]) * scale
            entry["remote_ms"] = max(entry["remote_ms"], float(decision["remote_ms"]))
            entry["compute_ms"] = max(entry["compute_ms"], float(decision["compute_ms"]))
    return sorted(
        grouped.values(),
        key=lambda item: (
            item["layer_range"][0],
            item["precision"],
            item["policy"],
            item["request_ids"],
        ),
    )


def make_requests(num_requests: int, adapters: int) -> list[RequestStateLite]:
    requests = []
    for idx in range(num_requests):
        adapter_id = idx % adapters
        requests.append(
            RequestStateLite(
                req_id=f"req_{idx}",
                lora_request=LoRARequestLite(
                    lora_name=f"adapter_{adapter_id}",
                    lora_int_id=adapter_id + 1,
                    adapter_id=adapter_id,
                ),
            )
        )
    return requests


def scheduled_ids_for_step(requests: list[RequestStateLite], step: int) -> list[str]:
    if step == 0:
        return [req.req_id for req in requests[: min(4, len(requests))]]
    if step == 1:
        return [req.req_id for req in requests[: min(6, len(requests))]]
    if step == 2:
        return [req.req_id for req in requests[1: min(6, len(requests))]]
    return [req.req_id for req in requests[2: min(6, len(requests))]]


def build_scheduler_output_lite(
    requests_by_id: dict[str, RequestStateLite],
    previously_seen: set[str],
    scheduled_req_ids: list[str],
    step: int,
) -> dict[str, Any]:
    scheduled_set = set(scheduled_req_ids)
    new_ids = [req_id for req_id in scheduled_req_ids if req_id not in previously_seen]
    cached_ids = [req_id for req_id in scheduled_req_ids if req_id in previously_seen]
    num_tokens = {
        req_id: (8 if step == 0 and req_id in new_ids else 1)
        for req_id in scheduled_req_ids
    }
    return {
        "scheduled_new_reqs": [
            {
                "req_id": req_id,
                "lora_int_id": (
                    requests_by_id[req_id].lora_request.lora_int_id
                    if requests_by_id[req_id].lora_request is not None
                    else 0
                ),
                "adapter_id": (
                    requests_by_id[req_id].lora_request.adapter_id
                    if requests_by_id[req_id].lora_request is not None
                    else None
                ),
            }
            for req_id in new_ids
        ],
        "scheduled_cached_reqs": {
            "req_ids": cached_ids,
            "num_computed_tokens": [
                requests_by_id[req_id].num_computed_tokens for req_id in cached_ids
            ],
        },
        "num_scheduled_tokens": num_tokens,
        "total_num_scheduled_tokens": sum(num_tokens.values()),
        "finished_req_ids": sorted(set(previously_seen) - scheduled_set)
        if step >= 2
        else [],
    }


def summarize_steps(steps: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = [
        decision
        for step in steps
        for decision in step["edge_lora_execution_metadata"].values()
    ]
    remote_calls = [call for step in steps for call in step["remote_block_calls"]]
    materialized = [
        decision
        for step in steps
        for decision in step["materialized_edge_lora_execution_metadata"].values()
    ]
    ttfts = [float(row["ttft_ms"]) for row in decisions]
    wire = [float(row["wire_bytes"]) for row in decisions]
    return {
        "steps": len(steps),
        "scheduled_request_events": len(decisions),
        "remote_block_call_groups": len(remote_calls),
        "materialized_request_events": len(materialized),
        "mean_materialized_layer_names": mean(
            [len(row["layer_names"]) for row in materialized]),
        "mean_policy_remote_ms": mean(
            [float(row["remote_ms"]) for row in decisions]
        ),
        "p95_policy_ttft_ms": percentile(ttfts, 95),
        "mean_policy_wire_bytes": mean(wire),
        "policy_counts": dict(Counter(str(row["chosen_policy"]) for row in decisions)),
        "precision_counts": dict(
            Counter(str(row["chosen_precision"]) for row in decisions)
        ),
        "cache_hit_rate": (
            sum(1 for row in decisions if row["cache_hit"]) / len(decisions)
        ),
        "active_lora_counts_by_step": [
            len(step["lora_inputs"]["active_lora_ids"]) for step in steps
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument(
        "--runtime-prototype",
        default="multiLora/experiments/real_block_runtime_scheduler_prototype.py",
    )
    parser.add_argument(
        "--block-cost",
        default=(
            "multiLora/experiments/"
            "real_adapter_block_cost_model_qwen2p5_3b_layer0_proxy_20260628.json"
        ),
    )
    parser.add_argument(
        "--output",
        default="multiLora/experiments/vllm_decode_loop_integration_probe_20260628.json",
    )
    parser.add_argument(
        "--summary-output",
        default=(
            "multiLora/experiments/"
            "vllm_decode_loop_integration_probe_summary_20260628.json"
        ),
    )
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--adapters", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--base-ttft-ms", type=float, default=25.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=120.0)
    parser.add_argument("--cache-slots", type=int, default=2)
    parser.add_argument("--edge-workers", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=float, default=8.0)
    parser.add_argument("--adapter-mb", type=int, default=512)
    args = parser.parse_args()

    repo = Path(args.repo)
    runtime = load_runtime_module(Path(args.runtime_prototype))
    edge_metadata = load_edge_metadata_module()
    block_cost = runtime.load_json(Path(args.block_cost))
    total_layers = int(block_cost["assumptions"]["layers"])
    quality = runtime.load_quality(repo)
    candidates = runtime.build_candidates(block_cost, quality)
    config = runtime.RuntimeConfig(
        base_ttft_ms=args.base_ttft_ms,
        ttft_slo_ms=args.ttft_slo_ms,
        cache_slots=args.cache_slots,
        edge_workers=args.edge_workers,
        effective_batch_size=args.effective_batch_size,
        cold_load_ms=runtime.cold_load_ms(repo, args.adapter_mb),
        load_blocks_worker=False,
        service_model="remote_tpot",
        adapters=args.adapters,
    )
    scheduler = runtime.RuntimeScheduler(config, candidates)
    provider_config = {
        "type": "jetson_cuda",
        "host": "100.119.106.3",
        "port": 9065,
        "rank": int(block_cost["assumptions"]["rank"]),
        "block_size": 1,
        "dtype": "fp16",
    }

    requests = make_requests(args.requests, args.adapters)
    requests_by_id = {request.req_id: request for request in requests}
    seen: set[str] = set()
    input_batch = InputBatchLite()
    steps: list[dict[str, Any]] = []

    for step in range(args.steps):
        scheduled_req_ids = scheduled_ids_for_step(requests, step)
        scheduler_output = build_scheduler_output_lite(
            requests_by_id, seen, scheduled_req_ids, step
        )
        input_batch.remove_unscheduled(set(scheduled_req_ids))
        for new_req in scheduler_output["scheduled_new_reqs"]:
            input_batch.add_request(requests_by_id[str(new_req["req_id"])])
        for req_id in scheduler_output["scheduled_cached_reqs"]["req_ids"]:
            input_batch.add_request(requests_by_id[str(req_id)])

        num_scheduled_tokens = {
            str(key): int(value)
            for key, value in scheduler_output["num_scheduled_tokens"].items()
        }
        num_sampled_tokens = {req_id: 1 for req_id in scheduled_req_ids}
        lora_inputs = input_batch.make_lora_inputs(
            num_scheduled_tokens, num_sampled_tokens
        )

        decisions: dict[str, dict[str, Any]] = {}
        for req_id in scheduled_req_ids:
            request = requests_by_id[req_id]
            adapter_id = (
                request.lora_request.adapter_id
                if request.lora_request is not None
                else -1
            )
            decision = scheduler.handle_request({
                "request_id": len(decisions) + step * args.requests,
                "arrival_ms": step * 10.0,
                "adapter_id": adapter_id,
            })
            decisions[req_id] = decision
            request.num_computed_tokens += num_scheduled_tokens[req_id]
            request.output_tokens += 1

        materialized_metadata = (
            edge_metadata.materialize_edge_lora_runtime_metadata(
                decisions,
                total_layers=total_layers,
                provider_config=provider_config,
            )
        )
        remote_calls = build_remote_call_groups(decisions, total_layers)
        steps.append({
            "decode_step": step,
            "scheduler_output_lite": scheduler_output,
            "input_batch_req_id_to_index": dict(input_batch.req_id_to_index),
            "lora_inputs": lora_inputs,
            "edge_lora_execution_metadata": decisions,
            "materialized_edge_lora_execution_metadata": materialized_metadata,
            "remote_block_calls": remote_calls,
        })
        seen.update(scheduled_req_ids)

    hook_points = [
        {
            "file": "vllm/v1/core/sched/scheduler.py",
            "function": "Scheduler.schedule",
            "observed_lines": "383 and 1031",
            "role": (
                "Constructs SchedulerOutput; add per-request LoRA execution "
                "metadata here or in a scheduler-side extension."
            ),
        },
        {
            "file": "vllm/v1/core/sched/output.py",
            "function": "SchedulerOutput",
            "observed_lines": "181",
            "role": (
                "Carrier for req_id -> policy/precision/block/cache metadata "
                "from scheduler to worker."
            ),
        },
        {
            "file": "vllm/v1/worker/gpu_model_runner.py",
            "function": "GPUModelRunner._update_states",
            "observed_lines": "1127 and 1236",
            "role": (
                "Worker receives SchedulerOutput and caches request LoRA state "
                "before preparing tensors."
            ),
        },
        {
            "file": "vllm/v1/worker/gpu_model_runner.py",
            "function": "GPUModelRunner._prepare_inputs",
            "observed_lines": "2189",
            "role": (
                "Calls set_active_loras; dynamic edge-LoRA metadata must be "
                "available before or alongside this call."
            ),
        },
        {
            "file": "vllm/v1/worker/gpu_input_batch.py",
            "function": "InputBatch.make_lora_inputs",
            "observed_lines": "976",
            "role": (
                "Builds token/prompt LoRA mappings; edge metadata should align "
                "with this req/token ordering."
            ),
        },
        {
            "file": "vllm/v1/worker/lora_model_runner_mixin.py",
            "function": "LoRAModelRunnerMixin.set_active_loras",
            "observed_lines": "73",
            "role": (
                "Activates local Punica LoRA adapters; a hybrid design either "
                "bypasses selected local layers or injects remote residuals at "
                "LoRA layer wrappers."
            ),
        },
        {
            "file": "vllm/lora/layers/base_linear.py",
            "function": "BaseLinearLayerWithLoRA._apply_lora_to_output",
            "observed_lines": "206",
            "role": (
            "Layer-level residual application boundary; remote residual "
                "hooks consume materialized layer/module metadata and inject "
                "remote residuals."
            ),
        },
    ]

    summary = summarize_steps(steps)
    result = {
        "benchmark": "vllm_decode_loop_integration_probe",
        "date": "2026-06-28",
        "scenario": {
            "requests": args.requests,
            "adapters": args.adapters,
            "steps": args.steps,
            "cache_slots": args.cache_slots,
            "edge_workers": args.edge_workers,
            "effective_batch_size": args.effective_batch_size,
            "block_cost": args.block_cost,
        },
        "summary": summary,
        "hook_points": hook_points,
        "candidate_policies": candidates,
        "steps": steps,
        "interpretation": [
            "The scheduler-to-worker boundary can carry per-request LoRA policy metadata without changing the existing token scheduling shape.",
            "InputBatch LoRA mappings already provide the req/token ordering needed to batch remote block calls.",
            "Runtime decisions can be materialized into layer/module targets consumed by the LoRA residual hook.",
        ],
    }
    summary_result = {
        "benchmark": "vllm_decode_loop_integration_probe_summary",
        "date": "2026-06-28",
        "source": args.output,
        "scenario": result["scenario"],
        "summary": summary,
        "hook_points": hook_points,
        "next_integration_steps": [
            "Add an optional edge_lora_execution_metadata field to SchedulerOutput.",
            "Store the metadata in GPUModelRunner/InputBatch using req_id ordering.",
            "Replace the probe provider config with scheduler-owned worker endpoint/cache placement decisions.",
            "Wire materialized metadata into a small real vLLM request with --enable-lora.",
            "Run a small vLLM request with --enable-lora to verify metadata propagation under real scheduling.",
        ],
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    Path(args.summary_output).write_text(
        json.dumps(summary_result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
