#!/usr/bin/env python3
"""Measure single-request Z-Image runtime in no/warm/cold LoRA modes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from experiment_common import (
    CONFIGS_ROOT,
    DERIVED_ADAPTER_ROOT,
    PROCESSED_ROOT,
    RAW_ROOT,
    first_existing_path,
    ensure_layout,
    utc_timestamp,
    write_json,
)


def _build_sampling_params(args: argparse.Namespace, lora_request: Any) -> Any:
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        num_outputs_per_prompt=1,
        lora_request=lora_request,
        lora_scale=args.lora_scale,
    )


def _run_generate(omni: Any, prompt: dict[str, Any], params: Any) -> tuple[list[Any], float]:
    t0 = time.perf_counter()
    outputs = omni.generate(prompt, params)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    return outputs, duration_ms


def _extract_metrics(outputs: list[Any]) -> dict[str, Any]:
    metrics = None
    if outputs:
        metrics = getattr(outputs[0], "metrics", None)
    if metrics is None:
        return {}
    if isinstance(metrics, dict):
        return metrics
    return json.loads(json.dumps(metrics, default=lambda obj: getattr(obj, "__dict__", str(obj))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default=str(
            first_existing_path(
                [
                    Path("/data/models/Tongyi-MAI--Z-Image-Turbo"),
                    Path("/home/hucc/models/Tongyi-MAI--Z-Image-Turbo"),
                ]
            )
        ),
    )
    ap.add_argument("--prompt", default="a detailed studio portrait")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--num-inference-steps", type=int, default=9)
    ap.add_argument("--guidance-scale", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--deploy-config",
        type=Path,
        default=CONFIGS_ROOT / "cloud" / "z_image_cloud_clean.yaml",
    )
    ap.add_argument(
        "--mode",
        choices=("no_lora", "warm_lora", "cold_lora"),
        default="no_lora",
    )
    ap.add_argument(
        "--lora-path",
        type=Path,
        default=DERIVED_ADAPTER_ROOT / "zimage_distill_patch_vllm",
    )
    ap.add_argument("--lora-name", default="zimage_distill_patch")
    ap.add_argument("--lora-int-id", type=int, default=1)
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument(
        "--base-prewarm",
        action="store_true",
        help="Run one no-LoRA request before measured requests to equalize kernel/cache warmup.",
    )
    args = ap.parse_args()

    ensure_layout()
    t_import0 = time.perf_counter()
    from vllm.lora.request import LoRARequest
    from vllm_omni import Omni

    import_ms = (time.perf_counter() - t_import0) * 1000.0
    lora_request = None
    if args.mode in {"warm_lora", "cold_lora"}:
        lora_request = LoRARequest(
            lora_name=args.lora_name,
            lora_int_id=args.lora_int_id,
            lora_path=str(args.lora_path),
        )

    t0 = time.perf_counter()
    omni = Omni(
        model=args.model,
        deploy_config=str(args.deploy_config),
    )
    init_ms = (time.perf_counter() - t0) * 1000.0

    prompt = {"prompt": args.prompt}
    base_prewarm_ms = None
    base_prewarm_metrics = None
    if args.base_prewarm:
        base_params = _build_sampling_params(args, None)
        base_outputs, base_prewarm_ms = _run_generate(omni, prompt, base_params)
        base_prewarm_metrics = _extract_metrics(base_outputs)

    warmup_ms = None
    warmup_metrics = None
    if args.mode == "warm_lora":
        warmup_params = _build_sampling_params(args, lora_request)
        warmup_outputs, warmup_ms = _run_generate(omni, prompt, warmup_params)
        warmup_metrics = _extract_metrics(warmup_outputs)

    params = _build_sampling_params(args, lora_request)
    outputs, gen_ms = _run_generate(omni, prompt, params)
    output_metrics = _extract_metrics(outputs)
    omni.close()

    run_id = utc_timestamp()
    payload = {
        "run_id": run_id,
        "mode": args.mode,
        "model": args.model,
        "deploy_config": str(args.deploy_config),
        "prompt": args.prompt,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "import_ms": import_ms,
        "omni_init_ms": init_ms,
        "base_prewarm_generation_ms": base_prewarm_ms,
        "warmup_generation_ms": warmup_ms,
        "generation_ms": gen_ms,
        "output_count": len(outputs) if outputs is not None else 0,
        "lora_path": str(args.lora_path) if lora_request is not None else None,
        "lora_scale": args.lora_scale if lora_request is not None else None,
        "metrics": output_metrics,
        "base_prewarm_metrics": base_prewarm_metrics,
        "warmup_metrics": warmup_metrics,
        "python": sys.version.replace("\n", " "),
    }
    raw_path = RAW_ROOT / "exp2" / run_id / f"single_request_{args.mode}.json"
    processed_path = PROCESSED_ROOT / f"single_request_{args.mode}.json"
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    print(processed_path)


if __name__ == "__main__":
    main()
