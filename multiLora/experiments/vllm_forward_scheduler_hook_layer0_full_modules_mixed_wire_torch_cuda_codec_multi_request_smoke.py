"""Smoke multi-request scheduler-owned mixed wire with torch_cuda codec."""

from __future__ import annotations

import json
import os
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
        "vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_"
        "torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json"
    )
    trace_path = output_path.with_suffix(".provider_trace.jsonl")
    trace_path.unlink(missing_ok=True)
    os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(
        trace_path.resolve())
    prompts = [
        "What sound does a cat make?",
        "Please answer with a cat sound.",
        "Say the animal noise made by a cat.",
    ]
    max_tokens = 4
    modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    module_paths = {
        "qkv_proj": "self_attn.qkv_proj",
        "o_proj": "self_attn.o_proj",
        "gate_up_proj": "mlp.gate_up_proj",
        "down_proj": "mlp.down_proj",
    }
    layer_names = {
        module: f"model.layers.0.{module_paths[module]}"
        for module in modules
    }
    provider_configs_by_module = {
        "qkv_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9210,
            "rank": 24,
            "block_size": 1,
            "dtype": "fp16",
            "codec_backend": "torch_cuda",
            "timeout_s": 120.0,
        },
        "o_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9211,
            "rank": 8,
            "block_size": 1,
            "dtype": "fp16",
            "codec_backend": "torch_cuda",
            "timeout_s": 120.0,
        },
        "gate_up_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9212,
            "rank": 16,
            "block_size": 1,
            "dtype": "fp16",
            "codec_backend": "torch_cuda",
            "timeout_s": 120.0,
        },
        "down_proj": {
            "type": "jetson_cuda",
            "host": "100.119.106.3",
            "port": 9213,
            "rank": 8,
            "block_size": 1,
            "dtype": "fp16",
            "codec_backend": "torch_cuda",
            "timeout_s": 120.0,
        },
    }
    wire_dtypes_by_module = {
        "qkv_proj": "int8",
        "o_proj": "int4",
        "gate_up_proj": "int8",
        "down_proj": "fp16",
    }
    expected_dtype_ids_by_layer = {
        layer_names["qkv_proj"]: [1],
        layer_names["o_proj"]: [2],
        layer_names["gate_up_proj"]: [1],
        layer_names["down_proj"]: [0],
    }
    expected_wire_dtypes_by_layer = {
        layer_names[module]: [wire_dtypes_by_module[module]]
        for module in modules
    }
    edge_lora_scheduler_policy = {
        "chosen_policy": (
            "scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_"
            "multi_request"
        ),
        "chosen_precision": "mixed",
        "chosen_placement": "explicit_layer0_full_modules",
        "layer_ids": [0],
        "total_layers": 28,
        "active_layers": 1,
        "block_layers": 1,
        "module_names": list(modules),
        "module_paths": module_paths,
        "provider_configs_by_module": provider_configs_by_module,
        "wire_dtypes_by_module": wire_dtypes_by_module,
    }
    provider_meta: list[dict[str, Any]] = []

    def load_provider_trace() -> list[dict[str, Any]]:
        if not trace_path.exists():
            return []
        rows = []
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

    def observed_provider_call(self: Any, *args: Any, **kwargs: Any) -> Any:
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
            prompts,
            SamplingParams(
                max_tokens=max_tokens,
                temperature=0.0,
                ignore_eos=True,
                extra_args={
                    "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
                },
            ),
            lora_request=LoRARequest("meow", 1, lora),
        )
        trace_meta = load_provider_trace()
        if trace_meta:
            provider_meta = trace_meta
        calls_by_layer: dict[str, int] = {}
        calls_by_port: dict[str, int] = {}
        dtype_ids_by_layer: dict[str, set[int]] = {}
        wire_dtypes_seen_by_layer: dict[str, set[str]] = {}
        codec_backends_by_layer: dict[str, set[str]] = {}
        activation_codec_backends_by_layer: dict[str, set[str]] = {}
        delta_codec_backends_by_layer: dict[str, set[str]] = {}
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
            if meta.get("provider_codec_backend") is not None:
                codec_backends_by_layer.setdefault(layer_name, set()).add(
                    str(meta["provider_codec_backend"]))
            if meta.get("activation_codec_backend") is not None:
                activation_codec_backends_by_layer.setdefault(
                    layer_name, set()).add(str(meta["activation_codec_backend"]))
            if meta.get("delta_codec_backend") is not None:
                delta_codec_backends_by_layer.setdefault(layer_name, set()).add(
                    str(meta["delta_codec_backend"]))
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
            "prompts": prompts,
            "num_prompts": len(prompts),
            "max_tokens": max_tokens,
            "texts": [out.outputs[0].text for out in outputs],
            "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
            "expected_wire_dtypes_by_layer": expected_wire_dtypes_by_layer,
            "expected_provider_meta_count": (max_tokens + 1) * len(modules),
            "expected_calls_per_layer": max_tokens + 1,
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
            "codec_backends_by_layer": {
                layer_name: sorted(backends)
                for layer_name, backends in codec_backends_by_layer.items()
            },
            "activation_codec_backends_by_layer": {
                layer_name: sorted(backends)
                for layer_name, backends in
                activation_codec_backends_by_layer.items()
            },
            "delta_codec_backends_by_layer": {
                layer_name: sorted(backends)
                for layer_name, backends in delta_codec_backends_by_layer.items()
            },
            "activation_bytes_by_layer": activation_bytes_by_layer,
            "delta_bytes_by_layer": delta_bytes_by_layer,
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:12],
            "provider_trace_path": str(trace_path),
            "provider_trace_rows": len(trace_meta),
            "unique_backends": sorted({
                str(meta.get("backend"))
                for meta in provider_meta
                if meta.get("backend")
            }),
            "notes": [
                "real vLLM V2 LoRA forward with multiple prompts",
                "edge metadata is produced by Scheduler.schedule from SamplingParams.extra_args",
                "same scheduler policy is applied to all prompts in LLM.generate",
                "layer0 qkv/gate_up use INT8, o_proj uses INT4, down_proj uses FP16",
                "all provider codecs use torch_cuda and Jetson real Meow LoRA weights",
                "vLLM batches prompts before the provider call, so request count is visible in activation rows/bytes rather than one provider call per prompt",
                "this validates the multi-request batched runtime path, not request-rate throughput",
            ],
        }
    except Exception as exc:
        trace_meta = load_provider_trace()
        if trace_meta:
            provider_meta = trace_meta
        result = {
            "status": "fail",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "prompts": prompts,
            "num_prompts": len(prompts),
            "max_tokens": max_tokens,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:12],
            "provider_trace_path": str(trace_path),
            "provider_trace_rows": len(trace_meta),
        }

    expected_codec_backends_by_layer = {
        layer_name: ["torch_cuda"]
        for layer_name in layer_names.values()
    }
    expected_calls_per_layer = max_tokens + 1
    validation_errors = []
    if result["status"] != "pass":
        validation_errors.append("generation failed")
    if len(result.get("texts", [])) != len(prompts):
        validation_errors.append("unexpected number of generated texts")
    if set(result.get("calls_by_layer", {})) != set(layer_names.values()):
        validation_errors.append("provider calls did not cover all target layers")
    if any(
        int(calls) != expected_calls_per_layer
        for calls in result.get("calls_by_layer", {}).values()
    ):
        validation_errors.append("unexpected provider calls per layer")
    if int(result.get("provider_meta_count", 0)) != (
        (max_tokens + 1) * len(modules)
    ):
        validation_errors.append("unexpected provider metadata count")
    if result.get("dtype_ids_by_layer") != expected_dtype_ids_by_layer:
        validation_errors.append("unexpected wire dtype ids")
    if result.get("wire_dtypes_seen_by_layer") != expected_wire_dtypes_by_layer:
        validation_errors.append("unexpected wire dtype names")
    if result.get("codec_backends_by_layer") != expected_codec_backends_by_layer:
        validation_errors.append("unexpected provider codec backends")
    if (
        result.get("activation_codec_backends_by_layer")
        != expected_codec_backends_by_layer
    ):
        validation_errors.append("unexpected activation codec backends")
    if result.get("delta_codec_backends_by_layer") != expected_codec_backends_by_layer:
        validation_errors.append("unexpected delta codec backends")
    result["validation_errors"] = validation_errors
    if validation_errors:
        result["status"] = "fail"

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if validation_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
