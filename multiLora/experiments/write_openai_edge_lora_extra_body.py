#!/usr/bin/env python3
"""Write OpenAI extra-body JSON for edge LoRA scheduler policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_policy(args: argparse.Namespace) -> dict[str, Any]:
    modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    module_paths = {
        "qkv_proj": "self_attn.qkv_proj",
        "o_proj": "self_attn.o_proj",
        "gate_up_proj": "mlp.gate_up_proj",
        "down_proj": "mlp.down_proj",
    }
    ports = {
        "qkv_proj": args.qkv_port,
        "o_proj": args.o_port,
        "gate_up_proj": args.gate_up_port,
        "down_proj": args.down_port,
    }
    ranks = {
        "qkv_proj": 24,
        "o_proj": 8,
        "gate_up_proj": 16,
        "down_proj": 8,
    }
    policy = {
        "chosen_policy": "openai_serving_layer0_full_modules_mixed_wire",
        "chosen_precision": "mixed",
        "chosen_placement": "explicit_layer0_full_modules",
        "layer_ids": [0],
        "total_layers": 28,
        "active_layers": 1,
        "block_layers": 1,
        "module_names": list(modules),
        "module_paths": module_paths,
        "provider_configs_by_module": {
            module: {
                "type": "jetson_cuda",
                "host": args.jetson_host,
                "port": ports[module],
                "rank": ranks[module],
                "block_size": 1,
                "dtype": "fp16",
                "codec_backend": "torch_cuda",
                "timeout_s": args.provider_timeout_s,
            }
            for module in modules
        },
        "wire_dtypes_by_module": {
            "qkv_proj": "int8",
            "o_proj": "int4",
            "gate_up_proj": "int8",
            "down_proj": "fp16",
        },
    }
    if args.provider_group_id:
        policy["edge_lora_provider_group_id"] = args.provider_group_id
    if args.split_provider_groups_by_stage:
        policy["edge_lora_split_provider_groups_by_stage"] = True
    if args.coalesced_port is not None:
        policy["edge_lora_provider_group_id"] = args.provider_group_id
        policy["edge_lora_split_provider_groups_by_stage"] = True
        policy["edge_lora_coalesced_host"] = args.coalesced_host
        policy["edge_lora_coalesced_port"] = args.coalesced_port
        policy["edge_lora_coalesced_timeout_s"] = args.coalesced_timeout_s
    if args.stage_batch_port is not None:
        policy["edge_lora_provider_group_id"] = args.provider_group_id
        policy["edge_lora_split_provider_groups_by_stage"] = True
        policy["edge_lora_stage_batch_host"] = args.stage_batch_host
        policy["edge_lora_stage_batch_port"] = args.stage_batch_port
        policy["edge_lora_stage_batch_timeout_s"] = args.stage_batch_timeout_s
        policy["edge_lora_stage_batch_codec_backend"] = (
            args.stage_batch_codec_backend)
    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jetson-host", default="100.119.106.3")
    parser.add_argument("--qkv-port", type=int, default=9210)
    parser.add_argument("--o-port", type=int, default=9211)
    parser.add_argument("--gate-up-port", type=int, default=9212)
    parser.add_argument("--down-port", type=int, default=9213)
    parser.add_argument("--provider-timeout-s", type=float, default=120.0)
    parser.add_argument("--provider-group-id", default="layer0_full")
    parser.add_argument("--split-provider-groups-by-stage",
                        action="store_true")
    parser.add_argument("--coalesced-host", default="100.119.106.3")
    parser.add_argument("--coalesced-port", type=int)
    parser.add_argument("--coalesced-timeout-s", type=float, default=120.0)
    parser.add_argument("--stage-batch-host", default="100.119.106.3")
    parser.add_argument("--stage-batch-port", type=int)
    parser.add_argument("--stage-batch-timeout-s", type=float, default=120.0)
    parser.add_argument("--stage-batch-codec-backend", default="torch_cuda")
    parser.add_argument("--output", type=Path, default=Path(
        "multiLora/experiments/"
        "openai_edge_lora_extra_body_layer0_mixed_20260629.json"))
    args = parser.parse_args()
    policy = build_policy(args)
    extra_body = {
        "vllm_xargs": {
            "edge_lora_scheduler_policy": json.dumps(policy, sort_keys=True),
        },
    }
    args.output.write_text(
        json.dumps(extra_body, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "modules": policy["module_names"],
        "provider_host": args.jetson_host,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
