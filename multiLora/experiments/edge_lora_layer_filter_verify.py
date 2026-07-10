#!/usr/bin/env python3
"""Verify layer/module targeting for edge-LoRA remote residuals."""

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
    q_proj = "model.layers.7.self_attn.q_proj"
    k_proj = "model.layers.7.self_attn.k_proj"
    down_proj = "model.layers.9.mlp.down_proj"

    checks = {
        "plain_provider_metadata_does_not_apply_all_layers":
        not module.should_apply_edge_lora_remote_residual(
            q_proj,
            {"req": {"edge_worker_host": "100.119.106.3", "rank": 64}},
        ),
        "module_name_match": module.should_apply_edge_lora_remote_residual(
            q_proj, {"req": {"module_names": ["q_proj"]}}
        ),
        "module_name_mismatch": not module.should_apply_edge_lora_remote_residual(
            k_proj, {"req": {"module_names": ["q_proj"]}}
        ),
        "full_layer_name_match": module.should_apply_edge_lora_remote_residual(
            q_proj, {"req": {"layer_names": [q_proj]}}
        ),
        "module_suffix_match": module.should_apply_edge_lora_remote_residual(
            down_proj, {"req": {"module_suffixes": ["mlp.down_proj"]}}
        ),
        "layer_id_match": module.should_apply_edge_lora_remote_residual(
            q_proj, {"req": {"layer_ids": [7]}}
        ),
        "layer_id_mismatch": not module.should_apply_edge_lora_remote_residual(
            down_proj, {"req": {"layer_ids": [7]}}
        ),
        "layer_range_match": module.should_apply_edge_lora_remote_residual(
            q_proj, {"req": {"layer_start": 4, "layer_end": 8}}
        ),
        "layer_range_mismatch": not module.should_apply_edge_lora_remote_residual(
            down_proj, {"req": {"layer_start": 4, "layer_end": 8}}
        ),
        "apply_all_layers_override": module.should_apply_edge_lora_remote_residual(
            k_proj, {"req": {"apply_all_layers": True}}
        ),
        "multi_request_any_match": module.should_apply_edge_lora_remote_residual(
            q_proj,
            {
                "req_a": {"module_names": ["k_proj"]},
                "req_b": {"module_names": ["q_proj"]},
            },
        ),
    }
    result = {
        "benchmark": "edge_lora_layer_filter_verify",
        "date": "2026-06-28",
        "checks": checks,
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "Verifies layer/module matching semantics without importing torch or vLLM runtime.",
            "It does not execute the LoRA linear hook; that is covered by tests/lora/test_layers.py when dependencies are available.",
        ],
    }
    output = ROOT / "multiLora/experiments/edge_lora_layer_filter_verify_20260628.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

