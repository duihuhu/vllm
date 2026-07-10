"""Smoke test edge-LoRA metadata through a real vLLM V2 LoRA forward."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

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
        "vllm_forward_edge_metadata_smoke_qwen3_0p6b_meow_5090_20260628.json"
    )
    calls: list[dict[str, Any]] = []
    resolver_calls: list[dict[str, Any]] = []

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    class FakeEdgeProvider:
        config_key = ("fake", 0, 0, 1, "fp16", 0.0)

        def close(self) -> None:
            pass

        def __call__(
            self,
            *,
            layer: Any,
            x: torch.Tensor,
            output: torch.Tensor,
            metadata: dict[str, dict[str, Any]],
        ) -> torch.Tensor:
            layer_name = getattr(getattr(layer, "base_layer", None), "prefix", "")
            calls.append({
                "layer_name": str(layer_name),
                "x_shape": list(x.shape),
                "output_shape": list(output.shape),
                "metadata_key_count": len(metadata),
                "metadata_keys_head": sorted(metadata.keys())[:5],
            })
            return torch.zeros_like(output)

    def fake_resolver(metadata: Any, existing_provider: Any = None) -> Any:
        metadata_keys = sorted(metadata.keys()) if metadata else []
        resolver_calls.append({
            "has_metadata": bool(metadata),
            "metadata_key_count": len(metadata_keys),
            "metadata_keys_head": metadata_keys[:5],
            "has_existing_provider": existing_provider is not None,
        })
        if metadata:
            return existing_provider or FakeEdgeProvider()
        return existing_provider

    original_execute_model = v2_model_runner.GPUModelRunner.execute_model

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
                    "policy": "fake_edge_runtime_forward",
                    "module_names": ["qkv_proj"],
                    "edge_lora_provider": {
                        "type": "socket",
                        "host": "fake",
                        "port": 1,
                        "rank": 64,
                        "block_size": 1,
                    },
                }
                for req_id in req_ids
            }
        return original_execute_model(self, scheduler_output, *args, **kwargs)

    gpu_worker.kernel_warmup = patched_kernel_warmup
    v2_model_runner.GPUModelRunner.execute_model = patched_execute_model
    edge_provider.resolve_edge_lora_residual_provider = fake_resolver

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
        result = {
            "status": "pass",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "texts": [out.outputs[0].text for out in outputs],
            "resolver_call_count": len(resolver_calls),
            "resolver_calls_head": resolver_calls[:10],
            "provider_call_count": len(calls),
            "provider_calls_head": calls[:10],
            "qkv_proj_call_count": sum(
                1 for call in calls if str(call["layer_name"]).endswith("qkv_proj")
            ),
            "notes": [
                "real vLLM V2 LoRA forward",
                "scheduler_output.edge_lora_execution_metadata injected by smoke",
                "fake provider returns zero residual",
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
            "resolver_call_count": len(resolver_calls),
            "resolver_calls_head": resolver_calls[:10],
            "provider_call_count": len(calls),
            "provider_calls_head": calls[:10],
        }

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass" or result.get("provider_call_count", 0) <= 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
