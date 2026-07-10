"""Run an all-edge base/base+LoRA baseline with Transformers + PEFT.

This intentionally avoids the vLLM runtime so the Jetson baseline can answer
the first-order reviewer question: can the 64GB edge device run the full base
model and adapter locally, and what are TTFT/TPOT/memory costs?
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def _read_meminfo() -> dict[str, int]:
    meminfo: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            parts = value.strip().split()
            if parts:
                meminfo[key] = int(parts[0])
    except OSError:
        pass
    return meminfo


def _torch_memory(torch: Any) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    torch.cuda.synchronize()
    index = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(index),
        "memory_allocated_bytes": int(torch.cuda.memory_allocated(index)),
        "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
        "memory_reserved_bytes": int(torch.cuda.memory_reserved(index)),
        "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
    }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class TokenTimingStreamer:
    """Minimal batch=1 streamer that records first generated-token time."""

    def __init__(self, prompt_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.seen_tokens = 0
        self.generated_ids: list[int] = []
        self.first_token_s: float | None = None

    def put(self, value: Any) -> None:
        ids = value.detach().cpu().tolist()
        if ids and isinstance(ids[0], list):
            if len(ids) != 1:
                raise ValueError("TokenTimingStreamer only supports batch=1")
            ids = ids[0]
        now = time.perf_counter()
        for token_id in ids:
            if self.seen_tokens < self.prompt_tokens:
                self.seen_tokens += 1
                continue
            if self.first_token_s is None:
                self.first_token_s = now
            self.generated_ids.append(int(token_id))
            self.seen_tokens += 1

    def end(self) -> None:
        return None


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, float | int | None]:
    ttft = [r["ttft_ms"] for r in runs if r.get("ttft_ms") is not None]
    tpot = [r["tpot_ms"] for r in runs if r.get("tpot_ms") is not None]
    total = [r["total_generate_ms"] for r in runs]
    toks = [r["tokens_per_s"] for r in runs if r.get("tokens_per_s") is not None]
    return {
        "runs": len(runs),
        "mean_ttft_ms": statistics.mean(ttft) if ttft else None,
        "p95_ttft_ms": _percentile(ttft, 95),
        "mean_tpot_ms": statistics.mean(tpot) if tpot else None,
        "p95_tpot_ms": _percentile(tpot, 95),
        "mean_total_generate_ms": statistics.mean(total) if total else None,
        "p95_total_generate_ms": _percentile(total, 95),
        "mean_tokens_per_s": statistics.mean(toks) if toks else None,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.generation.utils as generation_utils

    if args.lora:
        from peft import PeftModel
    else:
        PeftModel = None

    # NVIDIA's JetPack 5.x PyTorch wheels can omit distributed c10d symbols.
    # This baseline is single-device inference, so avoid importing FSDP/ZeRO
    # helpers from Transformers generation.
    generation_utils.is_deepspeed_zero3_enabled = lambda: False
    generation_utils.is_fsdp_managed_module = lambda _module: False

    dtype = getattr(torch, args.dtype)
    result: dict[str, Any] = {
        "status": "started",
        "mode": "base_plus_lora" if args.lora else "base_only",
        "model": args.model,
        "lora": args.lora,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "num_runs": args.num_runs,
        "env": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda": getattr(torch.version, "cuda", None),
            "pid": os.getpid(),
        },
        "meminfo_before_kb": _read_meminfo(),
    }

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    result["tokenizer_load_s"] = time.perf_counter() - t0

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        low_cpu_mem_usage=True,
    )
    result["base_load_s"] = time.perf_counter() - t0
    result["memory_after_base_load"] = _torch_memory(torch)

    if args.lora:
        if PeftModel is None:
            raise RuntimeError("PEFT is required when --lora is set")
        t0 = time.perf_counter()
        model = PeftModel.from_pretrained(
            model,
            args.lora,
            local_files_only=args.local_files_only,
        )
        result["lora_load_s"] = time.perf_counter() - t0
        result["memory_after_lora_load"] = _torch_memory(torch)

    model.eval()

    prompts = args.prompt or [
        "What sound does a cat make?",
        "Correct the sentence: I has a apple.",
    ]
    runs: list[dict[str, Any]] = []
    with torch.inference_mode():
        for run_idx in range(args.num_runs):
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt")
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                prompt_tokens = int(inputs["input_ids"].shape[-1])
                streamer = TokenTimingStreamer(prompt_tokens)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                start = time.perf_counter()
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    streamer=streamer,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end = time.perf_counter()
                generated_ids = output_ids[0, prompt_tokens:].detach().cpu().tolist()
                generated_tokens = len(generated_ids)
                ttft_ms = None
                if streamer.first_token_s is not None:
                    ttft_ms = (streamer.first_token_s - start) * 1000.0
                total_ms = (end - start) * 1000.0
                tpot_ms = None
                if ttft_ms is not None and generated_tokens > 1:
                    tpot_ms = (total_ms - ttft_ms) / (generated_tokens - 1)
                tokens_per_s = None
                if total_ms > 0:
                    tokens_per_s = generated_tokens / (total_ms / 1000.0)
                runs.append({
                    "run_idx": run_idx,
                    "prompt": prompt,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "output_text": tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=True,
                    ),
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "total_generate_ms": total_ms,
                    "tokens_per_s": tokens_per_s,
                    "memory": _torch_memory(torch),
                })

    result["runs"] = runs
    result["summary"] = _summarize_runs(runs)
    result["meminfo_after_kb"] = _read_meminfo()
    result["status"] = "pass"
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = run(args)
    except Exception as exc:
        result = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "model": args.model,
            "lora": args.lora,
            "meminfo_kb": _read_meminfo(),
        }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
