"""Smoke real vLLM V2 forward with per-layer mixed edge-LoRA wire dtype."""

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
        "vllm_forward_jetson_qkv_multilayer_mixed_wire_smoke_"
        "qwen3_0p6b_meow_20260628.json"
    )
    layer_to_port = {
        "model.layers.0.self_attn.qkv_proj": 9160,
        "model.layers.1.self_attn.qkv_proj": 9161,
    }
    wire_dtypes_by_layer = {
        "model.layers.0.self_attn.qkv_proj": "int8",
        "model.layers.1.self_attn.qkv_proj": "int4",
    }
    expected_dtype_ids = {
        "model.layers.0.self_attn.qkv_proj": [1],
        "model.layers.1.self_attn.qkv_proj": [2],
    }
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

    def provider_config(port: int) -> dict[str, Any]:
        return {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": port,
            "rank": 24,
            "block_size": 1,
            "dtype": "fp16",
            "timeout_s": 120.0,
        }

    def patched_execute_model(self: Any, scheduler_output: Any, *args: Any,
                              **kwargs: Any) -> Any:
        req_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if not str(req_id).startswith("_warmup_")
        ]
        if req_ids:
            scheduler_output.edge_lora_execution_metadata = {
                req_id: {
                    "policy": "jetson_layer0_1_qkv_mixed_wire_forward",
                    "chosen_precision": "mixed",
                    "layer_names": list(layer_to_port),
                    "module_names": ["qkv_proj"],
                    "wire_dtypes_by_layer": wire_dtypes_by_layer,
                    "edge_lora_providers": {
                        layer_name: provider_config(port)
                        for layer_name, port in layer_to_port.items()
                    },
                }
                for req_id in req_ids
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
        dtype_ids_by_layer: dict[str, set[int]] = {}
        wire_dtypes_seen_by_layer: dict[str, set[str]] = {}
        activation_bytes_by_layer: dict[str, list[int]] = {}
        delta_bytes_by_layer: dict[str, list[int]] = {}
        for meta in provider_meta:
            layer_name = str(meta.get("layer_name"))
            port = str(meta.get("provider_port"))
            calls_by_layer[layer_name] = calls_by_layer.get(layer_name, 0) + 1
            calls_by_port[port] = calls_by_port.get(port, 0) + 1
            if meta.get("request_dtype_id") is not None:
                dtype_ids_by_layer.setdefault(layer_name, set()).add(
                    int(meta["request_dtype_id"]))
            if meta.get("request_wire_dtype") is not None:
                wire_dtypes_seen_by_layer.setdefault(layer_name, set()).add(
                    str(meta["request_wire_dtype"]))
            if meta.get("activation_payload_bytes") is not None:
                activation_bytes_by_layer.setdefault(layer_name, []).append(
                    int(meta["activation_payload_bytes"]))
            if meta.get("delta_bytes") is not None:
                delta_bytes_by_layer.setdefault(layer_name, []).append(
                    int(meta["delta_bytes"]))
        result = {
            "status": "pass",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "texts": [out.outputs[0].text for out in outputs],
            "expected_wire_dtypes_by_layer": wire_dtypes_by_layer,
            "calls_by_layer": calls_by_layer,
            "calls_by_port": calls_by_port,
            "dtype_ids_by_layer": {
                layer_name: sorted(ids)
                for layer_name, ids in dtype_ids_by_layer.items()
            },
            "wire_dtypes_seen_by_layer": {
                layer_name: sorted(dtypes)
                for layer_name, dtypes in wire_dtypes_seen_by_layer.items()
            },
            "activation_bytes_by_layer": activation_bytes_by_layer,
            "delta_bytes_by_layer": delta_bytes_by_layer,
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:8],
            "unique_backends": sorted({
                str(meta.get("backend"))
                for meta in provider_meta
                if meta.get("backend")
            }),
            "notes": [
                "real vLLM V2 LoRA forward",
                "same request uses per-layer mixed wire dtype",
                "layer0 qkv uses INT8 wire; layer1 qkv uses INT4 wire",
                "Jetson workers use layer-specific fused q/k/v real weights",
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
            "provider_meta_head": provider_meta[:8],
        }

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if (
        result["status"] != "pass"
        or set(result.get("calls_by_layer", {})) != set(layer_to_port)
        or result.get("dtype_ids_by_layer") != expected_dtype_ids
        or result.get("wire_dtypes_seen_by_layer") != {
            layer: [dtype]
            for layer, dtype in wire_dtypes_by_layer.items()
        }
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
