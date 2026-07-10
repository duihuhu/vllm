"""Repeated real vLLM forward benchmark with edge-owned residual workers."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def load_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    compute = [float(row.get("compute_ms", 0.0)) for row in rows]
    activation = [int(row.get("activation_payload_bytes", 0)) for row in rows]
    delta = [int(row.get("delta_bytes", 0)) for row in rows]
    by_layer: dict[str, int] = {}
    dtypes_by_layer: dict[str, set[str]] = {}
    for row in rows:
        layer = str(row.get("layer_name", ""))
        by_layer[layer] = by_layer.get(layer, 0) + 1
        if row.get("request_wire_dtype") is not None:
            dtypes_by_layer.setdefault(layer, set()).add(
                str(row["request_wire_dtype"]))
    return {
        "provider_calls": len(rows),
        "calls_by_layer": by_layer,
        "wire_dtypes_by_layer": {
            layer: sorted(dtypes)
            for layer, dtypes in dtypes_by_layer.items()
        },
        "server_compute_ms": sum(compute),
        "mean_provider_compute_ms": statistics.mean(compute) if compute else 0.0,
        "p95_provider_compute_ms": percentile(compute, 95),
        "activation_bytes": sum(activation),
        "delta_bytes": sum(delta),
        "unique_backends": sorted({
            str(row.get("backend"))
            for row in rows
            if row.get("backend")
        }),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--request-interval-s", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(
        "multiLora/experiments/"
        "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_20260629.json"))
    args = parser.parse_args()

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
    trace_path = args.output.with_suffix(".provider_trace.jsonl")
    trace_path.unlink(missing_ok=True)
    os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(
        trace_path.resolve())

    prompts = [
        "What sound does a cat make?",
        "Please answer with a cat sound.",
        "Say the animal noise made by a cat.",
    ]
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
    edge_lora_scheduler_policy = {
        "chosen_policy": (
            "repeated_generate_layer0_full_modules_mixed_wire_torch_cuda"
        ),
        "chosen_precision": "mixed",
        "chosen_placement": "explicit_layer0_full_modules",
        "layer_ids": [0],
        "total_layers": 28,
        "active_layers": 1,
        "block_layers": 1,
        "module_names": list(modules),
        "module_paths": module_paths,
        "provider_configs_by_module": {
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
        },
        "wire_dtypes_by_module": {
            "qkv_proj": "int8",
            "o_proj": "int4",
            "gate_up_proj": "int8",
            "down_proj": "fp16",
        },
    }

    provider_meta: list[dict[str, Any]] = []
    original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    def observed_provider_call(self: Any, *args_: Any, **kwargs: Any) -> Any:
        layer = kwargs.get("layer")
        layer_name = str(getattr(getattr(layer, "base_layer", None), "prefix",
                                 ""))
        residual = original_provider_call(self, *args_, **kwargs)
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

    total_start = time.perf_counter()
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
    init_s = time.perf_counter() - total_start
    sampling = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        ignore_eos=True,
        extra_args={
            "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
        },
    )
    lora_request = LoRARequest("meow", 1, lora)
    rounds = []
    last_trace_count = 0
    for round_id in range(args.rounds):
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, lora_request=lora_request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        trace_rows = load_trace(trace_path)
        new_trace = trace_rows[last_trace_count:]
        last_trace_count = len(trace_rows)
        trace_summary = summarize_trace(new_trace)
        rounds.append({
            "round_id": round_id,
            "elapsed_ms": elapsed_ms,
            "generated_texts": [out.outputs[0].text for out in outputs],
            "trace": trace_summary,
        })
        if round_id != args.rounds - 1 and args.request_interval_s > 0:
            time.sleep(args.request_interval_s)

    all_trace = load_trace(trace_path)
    expected_calls_per_round = (args.max_tokens + 1) * len(modules)
    validation_errors = []
    for row in rounds:
        if row["trace"]["provider_calls"] != expected_calls_per_round:
            validation_errors.append(
                f"round {row['round_id']} provider call count mismatch")
        if set(row["trace"]["calls_by_layer"]) != set(layer_names.values()):
            validation_errors.append(
                f"round {row['round_id']} layer coverage mismatch")

    elapsed_values = [float(row["elapsed_ms"]) for row in rounds]
    result = {
        "benchmark": "vllm_edge_residual_repeated_generate",
        "status": "pass" if not validation_errors else "fail",
        "model": model,
        "lora": lora,
        "rounds": args.rounds,
        "request_interval_s": args.request_interval_s,
        "prompts_per_round": len(prompts),
        "max_tokens": args.max_tokens,
        "engine_init_s": init_s,
        "summary": {
            "mean_generate_ms": statistics.mean(elapsed_values),
            "p50_generate_ms": statistics.median(elapsed_values),
            "p95_generate_ms": percentile(elapsed_values, 95),
            "p99_generate_ms": percentile(elapsed_values, 99),
            "throughput_rounds_per_s": (
                len(rounds) / sum(elapsed_values) * 1000.0
                if elapsed_values else 0.0
            ),
            "expected_provider_calls_per_round": expected_calls_per_round,
            "total_provider_trace_rows": len(all_trace),
            "total_server_compute_ms": sum(
                float(row.get("compute_ms", 0.0)) for row in all_trace),
        },
        "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
        "round_rows": rounds,
        "provider_trace_path": str(trace_path),
        "validation_errors": validation_errors,
        "notes": [
            "Single LLM engine is initialized once; repeated generate calls reuse it.",
            "Measures in-process repeated generate latency, not OpenAI server TTFT.",
            "Each round should produce batched prefill + decode provider calls.",
            "This is a bridge toward full request-rate serving with real residual.",
        ],
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "rounds": args.rounds,
        "mean_generate_ms": result["summary"]["mean_generate_ms"],
        "p95_generate_ms": result["summary"]["p95_generate_ms"],
        "total_provider_trace_rows": len(all_trace),
        "validation_errors": validation_errors,
    }, ensure_ascii=False, sort_keys=True))
    if validation_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
