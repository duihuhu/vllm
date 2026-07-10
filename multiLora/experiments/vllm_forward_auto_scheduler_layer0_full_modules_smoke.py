"""Smoke real vLLM V2 forward with auto-selected edge LoRA policy."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main() -> None:
    import vllm.lora.edge_lora_provider as edge_provider
    import vllm.v1.worker.gpu_worker as gpu_worker

    model = (
        "/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
        "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
    )
    lora = (
        "/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/"
        "snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7"
    )
    output_path = Path(
        "multiLora/experiments/"
        "vllm_forward_auto_scheduler_layer0_full_modules_smoke_"
        "qwen3_0p6b_meow_20260628.json"
    )
    modules = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    module_paths = {
        "qkv_proj": "self_attn.qkv_proj",
        "o_proj": "self_attn.o_proj",
        "gate_up_proj": "mlp.gate_up_proj",
        "down_proj": "mlp.down_proj",
    }
    provider_configs_by_module = {
        "qkv_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9180,
            "rank": 24,
            "block_size": 1,
            "dtype": "fp16",
            "timeout_s": 120.0,
        },
        "o_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9181,
            "rank": 8,
            "block_size": 1,
            "dtype": "fp16",
            "timeout_s": 120.0,
        },
        "gate_up_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9182,
            "rank": 16,
            "block_size": 1,
            "dtype": "fp16",
            "timeout_s": 120.0,
        },
        "down_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9183,
            "rank": 8,
            "block_size": 1,
            "dtype": "fp16",
            "timeout_s": 120.0,
        },
    }
    auto_policy = {
        "base_latency_ms": 25.0,
        "latency_budget_ms": 240.0,
        "min_quality_retention": 0.9,
        "total_layers": 28,
        "module_paths": module_paths,
        "provider_configs_by_module": provider_configs_by_module,
        "auto_candidates": [
            {
                "name": "layer0_full_runtime_int4_low_latency",
                "dtype": "int4",
                "placement": "explicit_layer0",
                "layer_ids": [0],
                "active_layers": 1,
                "block_layers": 1,
                "remote_ms": 124.55,
                "wire_bytes": 1663424,
                "quality_retention": 0.89,
                "module_names": modules,
            },
            {
                "name": "layer0_full_runtime_balanced_int8",
                "dtype": "int8",
                "placement": "explicit_layer0",
                "layer_ids": [0],
                "active_layers": 1,
                "block_layers": 1,
                "remote_ms": 176.71,
                "wire_bytes": 3326400,
                "quality_retention": 1.05,
                "module_names": modules,
            },
        ],
    }
    expected_layers = {
        f"model.layers.0.{module_paths[module]}"
        for module in modules
    }
    provider_meta: list[dict[str, Any]] = []
    selected_policies: set[str] = set()
    selected_precisions: set[str] = set()
    wire_dtypes: set[str] = set()
    dtype_ids: set[int] = set()

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

    def observed_provider_call(self: Any, *args: Any,
                               **kwargs: Any) -> Any:
        layer = kwargs.get("layer")
        metadata = kwargs.get("metadata") or {}
        layer_name = str(getattr(getattr(layer, "base_layer", None), "prefix",
                                 ""))
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            selected = decision.get("auto_policy_selected")
            precision = decision.get("chosen_precision")
            if selected:
                selected_policies.add(str(selected))
            if precision:
                selected_precisions.add(str(precision))
        residual = original_provider_call(self, *args, **kwargs)
        meta = getattr(self, "last_meta", None)
        if meta is not None:
            wire_dtype = meta.get("request_wire_dtype")
            dtype_id = meta.get("request_dtype_id")
            if wire_dtype:
                wire_dtypes.add(str(wire_dtype))
            if dtype_id is not None:
                dtype_ids.add(int(dtype_id))
            provider_meta.append({
                **dict(meta),
                "layer_name": layer_name,
                "provider_port": self.port,
            })
        return residual

    gpu_worker.kernel_warmup = patched_kernel_warmup
    edge_provider.EdgeLoRAResidualProvider.__call__ = observed_provider_call

    start = time.time()
    try:
        llm = LLM(
            model=model,
            trust_remote_code=True,
            gpu_memory_utilization=0.35,
            max_model_len=512,
            enforce_eager=True,
            enable_lora=True,
            max_lora_rank=64,
            max_loras=1,
        )
        outputs = llm.generate(
            ["What sound does a cat make?"],
            SamplingParams(
                max_tokens=4,
                temperature=0.0,
                extra_args={
                    "edge_lora_scheduler_policy": auto_policy,
                },
            ),
            lora_request=LoRARequest("meow", 1, lora),
        )
        calls_by_layer: dict[str, int] = {}
        calls_by_port: dict[str, int] = {}
        for meta in provider_meta:
            layer_name = str(meta.get("layer_name"))
            port = str(meta.get("provider_port"))
            calls_by_layer[layer_name] = calls_by_layer.get(layer_name, 0) + 1
            calls_by_port[port] = calls_by_port.get(port, 0) + 1
        result = {
            "status": "pass",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "texts": [out.outputs[0].text for out in outputs],
            "auto_policy": auto_policy,
            "expected_auto_selected": "layer0_full_runtime_balanced_int8",
            "calls_by_layer": calls_by_layer,
            "calls_by_port": calls_by_port,
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:12],
            "unique_backends": sorted({
                str(meta.get("backend"))
                for meta in provider_meta
                if meta.get("backend")
            }),
            "observed_selected_policy_fields": sorted(selected_policies),
            "observed_selected_precisions": sorted(selected_precisions),
            "observed_wire_dtypes": sorted(wire_dtypes),
            "observed_dtype_ids": sorted(dtype_ids),
            "notes": [
                "real vLLM V2 LoRA forward",
                "Scheduler chooses an auto policy candidate before materialization",
                "Jetson workers use real Meow LoRA weights",
                "chosen_precision controls provider wire dtype",
            ],
        }
    except Exception as exc:
        result = {
            "status": "fail",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:12],
        }

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if (
        result["status"] != "pass"
        or set(result.get("calls_by_layer", {})) != expected_layers
        or int(result.get("provider_meta_count", 0)) != 16
        or result.get("observed_selected_policy_fields")
        != ["layer0_full_runtime_balanced_int8"]
        or result.get("observed_selected_precisions") != ["int8"]
        or result.get("observed_wire_dtypes") != ["int8"]
        or result.get("observed_dtype_ids") != [1]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
