#!/usr/bin/env python3
"""Run a small fair warmed pressure smoke for the edge-owned LoRA topic."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


BASE_MODEL = (
    "/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
MANIFEST = "multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json"
PROMPTS = "multiLora/experiments/gsm8k_math_prompts.jsonl"
EXTRA_BODY = (
    "multiLora/experiments/"
    "openai_edge_lora_extra_body_layer0_qkv_only_int8_scheduler_prewarm_20260701.json"
)
PORT_MAP = {
    "qwen3_0p6b_meow": 9210,
    "qwen3_0p6b_oink": 9212,
    "qwen3_0p6b_woof": 9213,
}
SOURCE_NAMES = [
    "qwen3_0p6b_meow",
    "qwen3_0p6b_oink",
    "qwen3_0p6b_woof",
]
MODES = [
    "all_cloud_hot",
    "all_cloud_cache_limited",
    "ours_edge_owned",
]


def alias_names(adapter_count: int) -> list[str]:
    return [
        f"{SOURCE_NAMES[idx % len(SOURCE_NAMES)]}_alias_{idx}"
        for idx in range(adapter_count)
    ]


def unload_adapters(base_url: str, names: list[str]) -> None:
    for name in names:
        subprocess.run(
            [
                "curl",
                "-s",
                "-m",
                "20",
                "-X",
                "POST",
                f"{base_url.rstrip('/')}/v1/unload_lora_adapter",
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps({"lora_name": name}),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def run_one(
    *,
    args: argparse.Namespace,
    mode: str,
    rate: float,
) -> Path:
    output = (
        Path(args.output_dir)
        / (
            "openai_8016_fair_warmed_pressure_a10_"
            f"{mode}_r{int(rate)}_20260702.json"
        )
    )
    command = [
        sys.executable,
        "multiLora/experiments/multi_adapter_request_rate_benchmark.py",
        "--base-url",
        args.base_url,
        "--base-model",
        args.base_model,
        "--adapter-manifest",
        args.adapter_manifest,
        "--adapter-count",
        str(args.adapter_count),
        "--alias-adapters",
        "--prompts",
        args.prompts,
        "--mode",
        mode,
        "--label",
        f"{mode}_hotcold_a10_r{int(rate)}_fair_warmed_pressure_20260702",
        "--requests",
        str(args.requests),
        "--request-rate",
        str(rate),
        "--workload",
        "hot_cold",
        "--max-tokens",
        str(args.max_tokens),
        "--cloud-cache-slots",
        str(args.cloud_cache_slots),
        "--edge-cache-slots",
        str(args.edge_cache_slots),
        "--base-cloud-memory-gib",
        str(args.base_cloud_memory_gib),
        "--output",
        str(output),
    ]
    if mode == "ours_edge_owned":
        command.extend([
            "--simulate-edge-cache",
            "--edge-prefetch-all",
            "--prewarm-adapters-before-measure",
            "--prewarm-requests-per-adapter",
            "1",
            "--prewarm-concurrency",
            "1",
            "--prewarm-max-tokens",
            "4",
            "--prewarm-bucket-rows",
            str(args.prewarm_bucket_rows),
            "--require-prewarm-success",
            "--prewarm-max-ttft-ms",
            str(args.prewarm_max_ttft_ms),
            "--prewarm-max-e2e-ms",
            str(args.prewarm_max_e2e_ms),
            "--prewarm-max-provider-roundtrip-ms",
            str(args.prewarm_max_provider_roundtrip_ms),
            "--include-prewarm-rows",
            "--extra-body-json-file",
            args.ours_extra_body_json_file,
            "--edge-provider-port-by-adapter-json",
            json.dumps(PORT_MAP, separators=(",", ":")),
            "--model-field",
            "base_model",
        ])
        if args.prewarm_provider_trace_jsonl:
            command.extend([
                "--require-prewarm-provider-ready",
                "--prewarm-provider-trace-jsonl",
                args.prewarm_provider_trace_jsonl,
            ])
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8016")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--adapter-manifest", default=MANIFEST)
    parser.add_argument("--prompts", default=PROMPTS)
    parser.add_argument("--output-dir", default="multiLora/experiments")
    parser.add_argument("--ours-extra-body-json-file", default=EXTRA_BODY)
    parser.add_argument("--adapter-count", type=int, default=10)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--rates", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--cloud-cache-slots", type=int, default=2)
    parser.add_argument("--edge-cache-slots", type=int, default=2)
    parser.add_argument("--base-cloud-memory-gib", type=float, default=6.45)
    parser.add_argument("--prewarm-max-ttft-ms", type=float, default=2000.0)
    parser.add_argument("--prewarm-max-e2e-ms", type=float, default=2000.0)
    parser.add_argument("--prewarm-max-provider-roundtrip-ms",
                        type=float,
                        default=2000.0)
    parser.add_argument("--prewarm-provider-trace-jsonl", default="")
    parser.add_argument("--prewarm-bucket-rows", type=int, default=32)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    names = alias_names(args.adapter_count)
    outputs = []
    for rate in args.rates:
        for mode in MODES:
            unload_adapters(args.base_url, names)
            outputs.append(str(run_one(args=args, mode=mode, rate=rate)))
    print(json.dumps({"outputs": outputs}, indent=2))


if __name__ == "__main__":
    main()
