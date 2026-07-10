#!/usr/bin/env python3
"""Verify materializing scheduler decisions into edge-LoRA hook metadata."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load_metadata_module():
    module_path = ROOT / "vllm/lora/edge_lora_metadata.py"
    spec = importlib.util.spec_from_file_location("edge_lora_metadata", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = load_metadata_module()
    decisions = {
        "req_0": {
            "adapter_id": 0,
            "chosen_policy": "partial_int4_k8_b12",
            "chosen_precision": "int4",
            "chosen_placement": "partial_k8",
            "active_layers": 8.0,
            "block_layers": 12.0,
            "remote_ms": 124.55,
            "wire_bytes": 1663424.0,
        }
    }
    provider_config = {
        "type": "jetson_cuda",
        "host": "100.119.106.3",
        "port": 9065,
        "rank": 64,
        "block_size": 1,
        "dtype": "fp16",
    }
    materialized = module.materialize_edge_lora_runtime_metadata(
        decisions,
        total_layers=36,
        provider_config=provider_config,
    )
    req = materialized["req_0"]
    expected_layers = list(range(28, 36))
    q_proj = "model.layers.35.self_attn.q_proj"
    k_proj = "model.layers.35.self_attn.k_proj"
    inactive_q_proj = "model.layers.20.self_attn.q_proj"

    checks = {
        "layers_are_last_k_for_partial": req["layers"] == expected_layers,
        "all_default_modules_present": set(req["module_names"]) == set(
            module.DEFAULT_EDGE_LORA_MODULES),
        "layer_names_cover_7_modules_x_8_layers": len(req["layer_names"]) == 56,
        "q_proj_target_matches": module.should_apply_edge_lora_remote_residual(
            q_proj, materialized),
        "k_proj_target_matches": module.should_apply_edge_lora_remote_residual(
            k_proj, materialized),
        "inactive_layer_does_not_match":
        not module.should_apply_edge_lora_remote_residual(
            inactive_q_proj, materialized),
        "provider_config_attached": req["edge_lora_provider"] == provider_config,
        "precision_preserved": req["chosen_precision"] == "int4",
        "block_layers_preserved": float(req["block_layers"]) == 12.0,
    }

    balanced = module.materialize_edge_lora_runtime_metadata(
        {
            "req_1": {
                "chosen_placement": "quality_balanced_k8",
                "active_layers": 8,
                "block_layers": 12,
                "module_names": ["q_proj"],
            }
        },
        total_layers=36,
    )["req_1"]
    checks["balanced_layers_are_early_plus_late"] = (
        balanced["layers"] == [0, 1, 2, 3, 32, 33, 34, 35])
    checks["custom_module_list_used"] = balanced["module_names"] == ["q_proj"]

    routed = module.materialize_edge_lora_runtime_metadata(
        {
            "req_2": {
                "chosen_placement": "explicit_layer0",
                "layer_ids": [0],
                "module_names": [
                    "qkv_proj",
                    "o_proj",
                    "gate_up_proj",
                    "down_proj",
                ],
            }
        },
        total_layers=28,
        module_paths={
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
            "gate_up_proj": "mlp.gate_up_proj",
            "down_proj": "mlp.down_proj",
        },
        provider_configs_by_module={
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
            "gate_up_proj": {
                "host": "100.119.106.3",
                "port": 9182,
                "rank": 16,
            },
            "down_proj": {
                "host": "100.119.106.3",
                "port": 9183,
                "rank": 8,
            },
        },
    )["req_2"]
    checks["routed_provider_layer_names_cover_runtime_modules"] = (
        routed["layer_names"] == [
            "model.layers.0.self_attn.qkv_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_up_proj",
            "model.layers.0.mlp.down_proj",
        ])
    checks["routed_providers_cover_each_layer_name"] = (
        sorted(routed["edge_lora_providers"]) == sorted(routed["layer_names"]))
    checks["routed_provider_preserves_module_specific_rank"] = (
        routed["edge_lora_providers"]["model.layers.0.self_attn.qkv_proj"]
        ["rank"] == 24
        and routed["edge_lora_providers"]["model.layers.0.mlp.gate_up_proj"]
        ["rank"] == 16)

    result = {
        "benchmark": "edge_lora_runtime_metadata_materializer_verify",
        "date": "2026-06-28",
        "checks": checks,
        "materialized_req_0": req,
        "balanced_req_1": balanced,
        "routed_req_2": routed,
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "Verifies metadata expansion and target matching without importing torch.",
            "It does not execute vLLM forward; Jetson execution is covered by metadata-driven smoke.",
        ],
    }
    output = (
        ROOT / "multiLora/experiments/"
        "edge_lora_runtime_metadata_materializer_verify_20260628.json"
    )
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
