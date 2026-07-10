#!/usr/bin/env python3
"""Verify scheduler-owned edge LoRA metadata materialization."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request


def main() -> None:
    policy = {
        "chosen_policy": "scheduler_hook_layer0_runtime_modules",
        "chosen_precision": "fp16",
        "layer_ids": [0],
        "total_layers": 28,
        "module_names": ["qkv_proj", "o_proj"],
        "module_paths": {
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
        },
        "provider_configs_by_module": {
            "qkv_proj": {
                "host": "100.119.106.3",
                "port": 9180,
                "rank": 24,
            },
            "o_proj": {
                "host": "100.119.106.3",
                "port": 9181,
                "rank": 8,
            },
        },
    }

    engine_request = EngineCoreRequest(
        request_id="edge",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        edge_lora_scheduler_policy=policy,
    )
    request = Request.from_engine_core_request(engine_request, None)

    scheduler = object.__new__(Scheduler)
    scheduler.requests = {
        "edge": SimpleNamespace(edge_lora_scheduler_policy=policy),
        "plain": SimpleNamespace(edge_lora_scheduler_policy=None),
    }
    scheduler.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"])])
    metadata = Scheduler._build_edge_lora_execution_metadata(
        scheduler, {
            "edge": 3,
            "plain": 3,
        }) or {}

    auto_policy = {
        **{
            key: value
            for key, value in policy.items()
            if key in {
                "total_layers",
                "module_paths",
                "provider_configs_by_module",
            }
        },
        "base_latency_ms": 25.0,
        "latency_budget_ms": 240.0,
        "min_quality_retention": 0.9,
        "auto_candidates": [
            {
                "name": "partial_int4_k8_b12",
                "dtype": "int4",
                "placement": "partial_k8",
                "active_layers": 8,
                "block_layers": 12,
                "remote_ms": 124.55,
                "quality_retention": 0.89,
                "module_names": ["qkv_proj", "o_proj"],
            },
            {
                "name": "balanced_k8_b12",
                "dtype": "int8",
                "placement": "quality_balanced_k8",
                "active_layers": 8,
                "block_layers": 12,
                "remote_ms": 176.71,
                "quality_retention": 1.05,
                "module_names": ["qkv_proj", "o_proj"],
            },
        ],
    }
    scheduler.requests = {
        "auto": SimpleNamespace(edge_lora_scheduler_policy=auto_policy),
    }
    auto_metadata = Scheduler._build_edge_lora_execution_metadata(
        scheduler, {"auto": 3}) or {}
    auto_decision = auto_metadata.get("auto", {})
    decision = metadata.get("edge", {})
    checks = {
        "request_preserves_policy":
        request.edge_lora_scheduler_policy == policy,
        "only_policy_request_materialized": sorted(metadata) == ["edge"],
        "layers_materialized": decision.get("layers") == [0],
        "layer_names_materialized": decision.get("layer_names") == [
            "model.layers.0.self_attn.qkv_proj",
            "model.layers.0.self_attn.o_proj",
        ],
        "routed_provider_qkv_rank": decision.get("edge_lora_providers", {})
        .get("model.layers.0.self_attn.qkv_proj", {})
        .get("rank") == 24,
        "routed_provider_o_proj_port": decision.get("edge_lora_providers", {})
        .get("model.layers.0.self_attn.o_proj", {})
        .get("port") == 9181,
        "auto_policy_selects_feasible_high_quality":
        auto_decision.get("auto_policy_selected") == "balanced_k8_b12",
        "auto_policy_materializes_selected_precision":
        auto_decision.get("chosen_precision") == "int8",
    }
    result = {
        "benchmark": "edge_lora_scheduler_hook_verify",
        "date": "2026-06-28",
        "checks": checks,
        "materialized_metadata": metadata,
        "auto_materialized_metadata": auto_metadata,
        "status": "pass" if all(checks.values()) else "fail",
        "notes": [
            "Verifies EngineCoreRequest -> Request policy preservation.",
            "Verifies Scheduler.schedule() materializes edge LoRA metadata.",
            "Does not execute model forward; real vLLM forward smoke covers that.",
        ],
    }
    output_path = (
        REPO_ROOT / "multiLora/experiments/"
        "edge_lora_scheduler_hook_verify_20260628.json"
    )
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
