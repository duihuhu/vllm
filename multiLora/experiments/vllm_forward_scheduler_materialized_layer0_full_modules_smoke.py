"""Smoke real vLLM V2 forward with scheduler-materialized edge metadata."""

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
from vllm.lora.edge_lora_metadata import materialize_edge_lora_runtime_metadata
from vllm.lora.request import LoRARequest


def main() -> None:
    import vllm.lora.edge_lora_provider as edge_provider
    import vllm.v1.worker.gpu.model_runner as v2_model_runner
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
        "vllm_forward_scheduler_materialized_layer0_full_modules_smoke_"
        "qwen3_0p6b_meow_20260628.json"
    )
    modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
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
    expected_layers = {
        f"model.layers.0.{module_paths[module]}"
        for module in modules
    }
    scheduler_decision_template = {
        "chosen_policy": "scheduler_materialized_layer0_full_runtime_modules",
        "chosen_precision": "fp16",
        "chosen_placement": "explicit_layer0",
        "layer_ids": [0],
        "active_layers": 1,
        "block_layers": 1,
        "module_names": list(modules),
    }
    materialized_metadata_sample: dict[str, dict[str, Any]] | None = None
    provider_meta: list[dict[str, Any]] = []

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    original_execute_model = v2_model_runner.GPUModelRunner.execute_model
    original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

    def observed_provider_call(self: Any, *args: Any,
                               **kwargs: Any) -> Any:
        layer = kwargs.get("layer")
        layer_name = str(getattr(getattr(layer, "base_layer", None), "prefix",
                                 ""))
        residual = original_provider_call(self, *args, **kwargs)
        meta = getattr(self, "last_meta", None)
        if meta is not None:
            provider_meta.append({
                **dict(meta),
                "layer_name": layer_name,
                "provider_port": self.port,
            })
        return residual

    def patched_execute_model(self: Any, scheduler_output: Any, *args: Any,
                              **kwargs: Any) -> Any:
        nonlocal materialized_metadata_sample
        req_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if not str(req_id).startswith("_")
        ]
        if req_ids:
            decisions = {
                req_id: dict(scheduler_decision_template)
                for req_id in req_ids
            }
            materialized = materialize_edge_lora_runtime_metadata(
                decisions,
                total_layers=28,
                modules=modules,
                module_paths=module_paths,
                provider_configs_by_module=provider_configs_by_module,
            )
            scheduler_output.edge_lora_execution_metadata = materialized
            if materialized_metadata_sample is None:
                first_req_id = next(iter(materialized))
                materialized_metadata_sample = {
                    first_req_id: materialized[first_req_id]
                }
        return original_execute_model(self, scheduler_output, *args, **kwargs)

    gpu_worker.kernel_warmup = patched_kernel_warmup
    edge_provider.EdgeLoRAResidualProvider.__call__ = observed_provider_call
    v2_model_runner.GPUModelRunner.execute_model = patched_execute_model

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
            SamplingParams(max_tokens=4, temperature=0.0),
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
            "scheduler_decision_template": scheduler_decision_template,
            "materialized_metadata_sample": materialized_metadata_sample,
            "calls_by_layer": calls_by_layer,
            "calls_by_port": calls_by_port,
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:12],
            "unique_backends": sorted({
                str(meta.get("backend"))
                for meta in provider_meta
                if meta.get("backend")
            }),
            "notes": [
                "real vLLM V2 LoRA forward",
                "scheduler decision is materialized before SchedulerOutput injection",
                "materializer creates layer-routed edge_lora_providers",
                "Jetson workers use real Meow LoRA weights",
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
            "materialized_metadata_sample": materialized_metadata_sample,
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
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
