"""Smoke real vLLM V2 LoRA forward with torch_cuda provider codec."""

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
        "vllm_forward_jetson_qkv_torch_cuda_codec_smoke_"
        "qwen3_0p6b_meow_20260628.json"
    )
    provider_meta: list[dict[str, Any]] = []

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    original_execute_model = v2_model_runner.GPUModelRunner.execute_model
    original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

    def observed_provider_call(self: Any, *args: Any,
                               **kwargs: Any) -> Any:
        residual = original_provider_call(self, *args, **kwargs)
        meta = getattr(self, "last_meta", None)
        if meta is not None:
            provider_meta.append(dict(meta))
        return residual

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
                    "policy": "jetson_layer0_qkv_torch_cuda_codec_forward",
                    "chosen_precision": "int4",
                    "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                    "module_names": ["qkv_proj"],
                    "edge_lora_provider": {
                        "type": "jetson_cuda",
                        "host": "100.119.106.3",
                        "port": 9201,
                        "rank": 24,
                        "block_size": 1,
                        "dtype": "fp16",
                        "codec_backend": "torch_cuda",
                        "timeout_s": 120.0,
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
        unique_backends = sorted({
            str(meta.get("backend"))
            for meta in provider_meta
            if meta.get("backend")
        })
        codec_backends = sorted({
            str(meta.get("provider_codec_backend"))
            for meta in provider_meta
            if meta.get("provider_codec_backend")
        })
        wire_dtypes = sorted({
            str(meta.get("request_wire_dtype"))
            for meta in provider_meta
            if meta.get("request_wire_dtype")
        })
        result = {
            "status": "pass",
            "model": model,
            "lora": lora,
            "elapsed_s": time.time() - start,
            "texts": [out.outputs[0].text for out in outputs],
            "provider_meta_count": len(provider_meta),
            "provider_meta_head": provider_meta[:8],
            "unique_backends": unique_backends,
            "codec_backends": codec_backends,
            "wire_dtypes": wire_dtypes,
            "notes": [
                "real vLLM V2 LoRA forward",
                "metadata targets only layer0 runtime qkv_proj",
                "provider config opts into codec_backend=torch_cuda",
                "Jetson worker uses fused q/k/v real Meow LoRA weights",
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
        or not result.get("provider_meta_count")
        or result.get("codec_backends") != ["torch_cuda"]
        or result.get("wire_dtypes") != ["int4"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
