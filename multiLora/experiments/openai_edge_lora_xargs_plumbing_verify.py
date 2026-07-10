#!/usr/bin/env python3
"""Verify OpenAI request xargs can carry edge LoRA scheduler policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.v1.engine.input_processor import _decode_edge_lora_scheduler_policy


OUT = (
    REPO_ROOT
    / "multiLora/experiments/openai_edge_lora_xargs_plumbing_verify_20260629.json"
)


def sample_policy() -> dict[str, object]:
    return {
        "chosen_policy": "openai_serving_layer0_full_modules_mixed_wire",
        "chosen_precision": "mixed",
        "chosen_placement": "explicit_layer0_full_modules",
        "layer_ids": [0],
        "total_layers": 28,
        "active_layers": 1,
        "module_names": ["qkv_proj", "o_proj"],
        "module_paths": {
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
        },
        "provider_configs_by_module": {
            "qkv_proj": {
                "type": "jetson_cuda",
                "host": "100.119.106.3",
                "port": 9210,
                "rank": 24,
                "codec_backend": "torch_cuda",
            },
            "o_proj": {
                "type": "jetson_cuda",
                "host": "100.119.106.3",
                "port": 9211,
                "rank": 8,
                "codec_backend": "torch_cuda",
            },
        },
        "wire_dtypes_by_module": {
            "qkv_proj": "int8",
            "o_proj": "int4",
        },
    }


def main() -> None:
    policy = sample_policy()
    request = CompletionRequest.model_validate({
        "model": "Qwen3-0.6B",
        "prompt": "hello",
        "max_tokens": 1,
        "stream": True,
        "vllm_xargs": {
            "edge_lora_scheduler_policy": json.dumps(policy),
        },
    })
    sampling_params = request.to_sampling_params(max_tokens=1)
    raw_policy = sampling_params.extra_args["edge_lora_scheduler_policy"]
    decoded = _decode_edge_lora_scheduler_policy(raw_policy)
    invalid = _decode_edge_lora_scheduler_policy("{not-json")
    result = {
        "benchmark": "openai_edge_lora_xargs_plumbing_verify",
        "status": "pass" if decoded == policy and invalid is None else "fail",
        "request_vllm_xargs_type": type(request.vllm_xargs).__name__,
        "raw_policy_type": type(raw_policy).__name__,
        "decoded_policy_type": type(decoded).__name__,
        "decoded_policy": decoded,
        "sampling_extra_args_keys": sorted(sampling_params.extra_args or {}),
        "boundary": (
            "This is a protocol/plumbing unit check. It does not start "
            "OpenAI serving or run GPU inference; it verifies that a nested "
            "edge_lora_scheduler_policy can be tunneled as a JSON string "
            "through vllm_xargs and decoded before V1 scheduling."
        ),
    }
    OUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
