"""Repeated vLLM local-LoRA generate benchmark for comparison."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--request-interval-s", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(
        "multiLora/experiments/"
        "vllm_local_lora_repeated_generate_qwen3_0p6b_meow_20260629.json"))
    args = parser.parse_args()

    import vllm.v1.worker.gpu_worker as gpu_worker

    def patched_kernel_warmup(worker: object) -> None:
        return None

    gpu_worker.kernel_warmup = patched_kernel_warmup

    model = (
        "/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
        "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
    )
    lora = (
        "/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/"
        "snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7"
    )
    prompts = [
        "What sound does a cat make?",
        "Please answer with a cat sound.",
        "Say the animal noise made by a cat.",
    ]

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
    )
    lora_request = LoRARequest("meow", 1, lora)
    rounds = []
    for round_id in range(args.rounds):
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, lora_request=lora_request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rounds.append({
            "round_id": round_id,
            "elapsed_ms": elapsed_ms,
            "generated_texts": [out.outputs[0].text for out in outputs],
        })
        if round_id != args.rounds - 1 and args.request_interval_s > 0:
            time.sleep(args.request_interval_s)

    values = [float(row["elapsed_ms"]) for row in rounds]
    result = {
        "benchmark": "vllm_local_lora_repeated_generate",
        "status": "pass",
        "model": model,
        "lora": lora,
        "rounds": args.rounds,
        "request_interval_s": args.request_interval_s,
        "prompts_per_round": len(prompts),
        "max_tokens": args.max_tokens,
        "engine_init_s": init_s,
        "summary": {
            "mean_generate_ms": statistics.mean(values),
            "p50_generate_ms": statistics.median(values),
            "p95_generate_ms": percentile(values, 95),
            "p99_generate_ms": percentile(values, 99),
            "throughput_rounds_per_s": (
                len(rounds) / sum(values) * 1000.0 if values else 0.0
            ),
        },
        "round_rows": rounds,
        "notes": [
            "Same model, LoRA, prompts, max tokens, eager mode and repeated generate shape as edge benchmark.",
            "No edge_lora_scheduler_policy is passed, so LoRA executes locally in vLLM.",
            "This is an in-process baseline, not OpenAI serving TTFT/TPOT.",
        ],
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "mean_generate_ms": result["summary"]["mean_generate_ms"],
        "p95_generate_ms": result["summary"]["p95_generate_ms"],
        "rounds": args.rounds,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
