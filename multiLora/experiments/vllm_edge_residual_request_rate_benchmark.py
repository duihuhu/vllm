"""Request-rate bridge benchmark for real edge-owned LoRA residual."""

from __future__ import annotations

import argparse
import json
import os
import random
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


def summarize_provider_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    compute = [float(row.get("compute_ms", 0.0)) for row in rows]
    activation = [int(row.get("activation_payload_bytes", 0)) for row in rows]
    delta = [int(row.get("delta_bytes", 0)) for row in rows]
    by_layer: dict[str, int] = {}
    by_port: dict[str, int] = {}
    dtypes_by_layer: dict[str, set[str]] = {}
    for row in rows:
        layer = str(row.get("layer_name", ""))
        port = str(row.get("provider_port", ""))
        by_layer[layer] = by_layer.get(layer, 0) + 1
        by_port[port] = by_port.get(port, 0) + 1
        if row.get("request_wire_dtype") is not None:
            dtypes_by_layer.setdefault(layer, set()).add(
                str(row["request_wire_dtype"]))
    return {
        "provider_calls": len(rows),
        "calls_by_layer": by_layer,
        "calls_by_port": by_port,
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


def poisson_arrivals(requests: int, request_rate: float,
                     seed: int) -> list[float]:
    rng = random.Random(seed)
    now_s = 0.0
    arrivals = []
    for _ in range(requests):
        if request_rate == float("inf"):
            now_s = 0.0
        else:
            now_s += rng.expovariate(request_rate)
        arrivals.append(now_s)
    return arrivals


def make_policy(args: argparse.Namespace) -> tuple[dict[str, Any], tuple[str, ...]]:
    modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    module_paths = {
        "qkv_proj": "self_attn.qkv_proj",
        "o_proj": "self_attn.o_proj",
        "gate_up_proj": "mlp.gate_up_proj",
        "down_proj": "mlp.down_proj",
    }
    provider_ports = {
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
    provider_configs_by_module = {
        module: {
            "type": "jetson_cuda",
            "host": args.jetson_host,
            "port": provider_ports[module],
            "rank": ranks[module],
            "block_size": 1,
            "dtype": "fp16",
            "codec_backend": "torch_cuda",
            "timeout_s": args.provider_timeout_s,
        }
        for module in modules
    }
    return {
        "chosen_policy": "request_rate_layer0_full_modules_mixed_wire_torch_cuda",
        "chosen_precision": "mixed",
        "chosen_placement": "explicit_layer0_full_modules",
        "layer_ids": [0],
        "total_layers": 28,
        "active_layers": 1,
        "block_layers": 1,
        "module_names": list(modules),
        "module_paths": module_paths,
        "provider_configs_by_module": provider_configs_by_module,
        "wire_dtypes_by_module": {
            "qkv_proj": "int8",
            "o_proj": "int4",
            "gate_up_proj": "int8",
            "down_proj": "fp16",
        },
    }, modules


def summarize_request_rows(rows: list[dict[str, Any]],
                           args: argparse.Namespace) -> dict[str, Any]:
    ttft = [float(row["ttft_ms"]) for row in rows]
    tpot = [float(row["tpot_ms"]) for row in rows]
    e2e = [float(row["e2e_ms"]) for row in rows]
    slo_hits = [
        row for row in rows
        if row["ttft_ms"] <= args.ttft_slo_ms
        and row["tpot_ms"] <= args.tpot_slo_ms
    ]
    first_arrival = min(float(row["scheduled_arrival_s"]) for row in rows)
    last_finish = max(
        float(row["scheduled_arrival_s"]) + float(row["e2e_ms"]) / 1000.0
        for row in rows
    )
    duration_s = max(last_finish - first_arrival, 1e-9)
    return {
        "requests": len(rows),
        "completed": len(rows),
        "p50_ttft_ms": percentile(ttft, 50),
        "p95_ttft_ms": percentile(ttft, 95),
        "p99_ttft_ms": percentile(ttft, 99),
        "mean_ttft_ms": statistics.mean(ttft) if ttft else 0.0,
        "p95_tpot_ms": percentile(tpot, 95),
        "p99_tpot_ms": percentile(tpot, 99),
        "mean_tpot_ms": statistics.mean(tpot) if tpot else 0.0,
        "p95_e2e_ms": percentile(e2e, 95),
        "p99_e2e_ms": percentile(e2e, 99),
        "throughput_req_s": len(rows) / duration_s,
        "slo_attainment": len(slo_hits) / len(rows) if rows else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--request-rate", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["edge_residual", "local_lora", "base_only"],
        default="edge_residual",
    )
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=120.0)
    parser.add_argument("--model", default=(
        "/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
        "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"))
    parser.add_argument("--lora", default=(
        "/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/"
        "snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7"))
    parser.add_argument("--jetson-host", default="100.119.106.3")
    parser.add_argument("--qkv-port", type=int, default=9210)
    parser.add_argument("--o-port", type=int, default=9211)
    parser.add_argument("--gate-up-port", type=int, default=9212)
    parser.add_argument("--down-port", type=int, default=9213)
    parser.add_argument("--provider-timeout-s", type=float, default=120.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path(
        "multiLora/experiments/"
        "vllm_edge_residual_request_rate_qwen3_0p6b_meow_20260629.json"))
    args = parser.parse_args()

    import vllm.v1.worker.gpu_worker as gpu_worker
    if args.mode == "edge_residual":
        import vllm.lora.edge_lora_provider as edge_provider
    else:
        edge_provider = None

    trace_path = args.output.with_suffix(".provider_trace.jsonl")
    trace_path.unlink(missing_ok=True)
    if args.mode == "edge_residual":
        os.environ["VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL"] = str(
            trace_path.resolve())

    if args.mode == "edge_residual":
        edge_lora_scheduler_policy, modules = make_policy(args)
        module_paths = edge_lora_scheduler_policy["module_paths"]
        layer_names = {
            module: f"model.layers.0.{module_paths[module]}"
            for module in modules
        }
    else:
        edge_lora_scheduler_policy = None
        modules = ()
        layer_names = {}
    prompts = [
        "What sound does a cat make?",
        "Please answer with a cat sound.",
        "Say the animal noise made by a cat.",
        "Answer with a short cat-like response.",
        "Complete this phrase: the cat says",
        "Give one animal sound for a cat.",
    ]

    provider_meta: list[dict[str, Any]] = []

    def patched_kernel_warmup(worker: Any) -> None:
        return None

    gpu_worker.kernel_warmup = patched_kernel_warmup
    if args.mode == "edge_residual" and edge_provider is not None:
        original_provider_call = edge_provider.EdgeLoRAResidualProvider.__call__

        def observed_provider_call(self: Any, *args_: Any,
                                   **kwargs: Any) -> Any:
            layer = kwargs.get("layer")
            layer_name = str(
                getattr(getattr(layer, "base_layer", None), "prefix", ""))
            residual = original_provider_call(self, *args_, **kwargs)
            meta = getattr(self, "last_meta", None)
            if meta is not None:
                provider_meta.append({
                    **dict(meta),
                    "layer_name": layer_name,
                    "provider_port": self.port,
                })
            return residual

        edge_provider.EdgeLoRAResidualProvider.__call__ = observed_provider_call

    total_started = time.perf_counter()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
    )
    engine_init_s = time.perf_counter() - total_started
    sampling = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        ignore_eos=True,
        extra_args=({
            "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
        } if args.mode == "edge_residual" else {}),
    )
    lora_request = (
        None if args.mode == "base_only" else LoRARequest("meow", 1, args.lora)
    )

    arrivals = poisson_arrivals(args.requests, args.request_rate, args.seed)
    warmup_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    last_trace_count = 0

    for warmup_id in range(args.warmup_batches):
        batch_prompts = [
            prompts[(warmup_id * args.batch_size + idx) % len(prompts)]
            for idx in range(args.batch_size)
        ]
        started = time.perf_counter()
        outputs = llm.generate(
            batch_prompts,
            sampling,
            lora_request=lora_request,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        trace_rows = load_trace(trace_path)
        new_trace = trace_rows[last_trace_count:]
        last_trace_count = len(trace_rows)
        warmup_rows.append({
            "warmup_id": warmup_id,
            "batch_size": len(batch_prompts),
            "elapsed_ms": elapsed_ms,
            "generated_texts": [out.outputs[0].text for out in outputs],
            "trace": summarize_provider_trace(new_trace),
        })

    wall_start = time.perf_counter()
    for batch_start in range(0, args.requests, args.batch_size):
        batch_indices = list(
            range(batch_start, min(batch_start + args.batch_size, args.requests)))
        scheduled_arrival_s = max(arrivals[idx] for idx in batch_indices)
        wait_s = wall_start + scheduled_arrival_s - time.perf_counter()
        if wait_s > 0:
            time.sleep(wait_s)
        batch_prompts = [prompts[idx % len(prompts)] for idx in batch_indices]
        started = time.perf_counter()
        outputs = llm.generate(
            batch_prompts,
            sampling,
            lora_request=lora_request,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        trace_rows = load_trace(trace_path)
        new_trace = trace_rows[last_trace_count:]
        last_trace_count = len(trace_rows)
        trace_summary = summarize_provider_trace(new_trace)
        expected_calls = (
            (args.max_tokens + 1) * len(modules)
            if args.mode == "edge_residual" else 0
        )
        batch_tpot_ms = elapsed_ms / max(args.max_tokens, 1)
        for offset, request_id in enumerate(batch_indices):
            request_rows.append({
                "request_id": request_id,
                "batch_start": batch_start,
                "batch_size": len(batch_indices),
                "scheduled_arrival_s": arrivals[request_id],
                "batch_scheduled_arrival_s": scheduled_arrival_s,
                "dispatch_lag_ms": max(
                    0.0, (scheduled_arrival_s - arrivals[request_id]) * 1000.0),
                "ttft_ms": elapsed_ms,
                "tpot_ms": batch_tpot_ms,
                "e2e_ms": elapsed_ms,
                "generated_text": outputs[offset].outputs[0].text,
                "batch_trace": trace_summary,
                "expected_provider_calls_for_batch": expected_calls,
            })

    all_trace = load_trace(trace_path)
    validation_errors = []
    for row in request_rows:
        trace = row["batch_trace"]
        if args.mode != "edge_residual":
            continue
        if int(trace["provider_calls"]) != int(row["expected_provider_calls_for_batch"]):
            validation_errors.append(
                f"batch {row['batch_start']} provider call count mismatch")
        if set(trace["calls_by_layer"]) != set(layer_names.values()):
            validation_errors.append(
                f"batch {row['batch_start']} layer coverage mismatch")
    if len(request_rows) != args.requests:
        validation_errors.append("request count mismatch")

    summary = summarize_request_rows(request_rows, args)
    result = {
        "benchmark": "vllm_edge_residual_request_rate",
        "status": "pass" if not validation_errors else "fail",
        "date": "2026-06-29",
        "mode": args.mode,
        "model": args.model,
        "lora": args.lora,
        "requests": args.requests,
        "request_rate": args.request_rate,
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "max_tokens": args.max_tokens,
        "engine_init_s": engine_init_s,
        "summary": summary,
        "provider_trace_summary": summarize_provider_trace(all_trace),
        "edge_lora_scheduler_policy": edge_lora_scheduler_policy,
        "warmup_rows": warmup_rows,
        "request_rows": request_rows,
        "provider_trace_path": str(trace_path),
        "validation_errors": sorted(set(validation_errors)),
        "boundary": (
            "In-process LLM.generate micro-batch harness. edge_residual uses "
            "the real vLLM forward path with Jetson residual provider; "
            "local_lora and base_only are same-harness controls. This is a "
            "bridge toward OpenAI serving request-rate proof, not the final "
            "production server result."
        ),
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "output": str(args.output),
        "mode": args.mode,
        "requests": args.requests,
        "request_rate": args.request_rate,
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "p95_tpot_ms": summary["p95_tpot_ms"],
        "slo_attainment": summary["slo_attainment"],
        "provider_trace_rows": result["provider_trace_summary"][
            "provider_calls"],
        "validation_errors": result["validation_errors"],
    }, ensure_ascii=False, sort_keys=True))
    if validation_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
