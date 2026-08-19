#!/usr/bin/env python3
"""Run Experiment 3 activation communication accounting on real model hooks."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from experiment_common import (
    DERIVED_ADAPTER_ROOT,
    PROCESSED_ROOT,
    RAW_ROOT,
    ensure_layout,
    first_existing_path,
    read_json,
    utc_timestamp,
    write_json,
)

from vllm_omni.diffusion.lora.edge_dit_lora_runtime import (
    consume_provider_meta_log,
    edge_dit_lora_runtime_state,
    reset_edge_dit_lora_runtime_state,
)


DEFAULT_MODEL = first_existing_path(
    [
        Path("/data/models/Tongyi-MAI--Z-Image-Turbo"),
        Path("/home/hucc/models/Tongyi-MAI--Z-Image-Turbo"),
    ]
)
DEFAULT_LORA = DERIVED_ADAPTER_ROOT / "zimage_distill_patch_vllm"
BANDWIDTH_GBPS = (1.0, 10.0, 25.0, 100.0)
RTT_MS = (0.1, 1.0, 5.0, 20.0)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _time_call(fn, sync_device: str, *args, **kwargs) -> tuple[Any, float]:
    _sync(sync_device)
    t0 = time.perf_counter()
    value = fn(*args, **kwargs)
    _sync(sync_device)
    return value, (time.perf_counter() - t0) * 1000.0


@dataclass
class ModuleEvent:
    step_idx: int
    module_name: str
    block_name: str
    input_shape: list[int]
    input_dtype: str
    input_numel: int
    input_bytes: int
    input_ptr: int
    output_shape: list[int]
    output_dtype: str
    output_numel: int
    output_bytes: int


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _block_name(module_name: str) -> str:
    parts = module_name.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else module_name


def _load_target_modules(lora_dir: Path) -> set[str]:
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    return {key.rsplit(".lora_", 1)[0] for key in state if ".lora_" in key}


def _measure_serialization_ms(
    device: str,
    shapes: dict[tuple[tuple[int, ...], str], int],
    samples_per_shape: int,
) -> dict[str, Any]:
    per_shape = {}
    total_ms = 0.0
    for (shape, dtype_name), count in shapes.items():
        dtype = getattr(torch, dtype_name.split(".")[-1])
        tensor = torch.empty(shape, dtype=dtype, device=device)
        sample_times = []
        for _ in range(samples_per_shape):
            _, duration_ms = _time_call(
                lambda t=tensor: t.detach().to(torch.float32).cpu().numpy().tobytes()
                if t.dtype == torch.bfloat16
                else t.detach().cpu().numpy().tobytes(),
                device,
            )
            sample_times.append(duration_ms)
        mean_ms = statistics.fmean(sample_times)
        per_shape[f"{shape}|{dtype_name}"] = {
            "count": count,
            "mean_ms": mean_ms,
            "total_ms": mean_ms * count,
        }
        total_ms += mean_ms * count
        del tensor
    return {"total_ms": total_ms, "per_shape": per_shape}


def _scenario_transfer_ms(total_bytes: int, message_count: int, bandwidth_gbps: float, rtt_ms: float) -> float:
    transfer_ms = total_bytes * 8.0 / (bandwidth_gbps * 1e9) * 1000.0
    return transfer_ms + message_count * rtt_ms


def _load_exp2_compute_reference() -> tuple[float, float]:
    result_roots = [PROCESSED_ROOT, Path(__file__).resolve().parents[1] / "result" / "processed"]
    summary_path = next(
        (root / "experiment2_summary.json" for root in result_roots
         if (root / "experiment2_summary.json").exists()),
        None,
    )
    if summary_path is not None:
        exp2_summary = read_json(summary_path)
        no_lora_mean = exp2_summary["summary"]["no_lora"]["base_dit_compute"]["mean_ms"]
        warm_mean = (
            exp2_summary["summary"]["warm_lora"]["base_dit_compute"]["mean_ms"]
            + exp2_summary["summary"]["warm_lora"]["lora_compute"]["mean_ms"]
        )
        return no_lora_mean, warm_mean

    fallback_root = result_roots[-1]
    no_lora = read_json(fallback_root / "single_request_no_lora.json")
    warm_lora = read_json(fallback_root / "single_request_warm_lora.json")
    no_lora_mean = no_lora["metrics"]["stage_metrics"]["0"]["stage_gen_time_ms"]
    warm_mean = warm_lora["metrics"]["stage_metrics"]["0"]["stage_gen_time_ms"]
    return no_lora_mean, warm_mean


def _collect_for_resolution(pipe: Any, args: argparse.Namespace, height: int, width: int) -> dict[str, Any]:
    device = args.device
    current_step = {"idx": -1}
    events: list[ModuleEvent] = []
    handles: list[Any] = []
    target_modules = _load_target_modules(args.lora_dir)
    named_modules = dict(pipe.transformer.named_modules())

    no_lora_mean, warm_mean = _load_exp2_compute_reference()
    base_dit_compute_ms = no_lora_mean
    warm_lora_reference_ms = warm_mean
    lora_apply_reference_ms = warm_mean - no_lora_mean

    original_transformer_forward = pipe.transformer.forward
    original_scheduler_step = pipe.scheduler.step
    original_vae_decode = pipe.vae.decode

    stage_timings = {"transformer_ms": 0.0, "scheduler_ms": 0.0, "vae_decode_ms": 0.0}
    stage_counts = {"transformer_calls": 0, "scheduler_calls": 0, "vae_decode_calls": 0}

    def wrapped_transformer_forward(*inner_args, **inner_kwargs):
        current_step["idx"] += 1
        timed, duration_ms = _time_call(original_transformer_forward, device, *inner_args, **inner_kwargs)
        stage_timings["transformer_ms"] += duration_ms
        stage_counts["transformer_calls"] += 1
        return timed

    def wrapped_scheduler_step(*inner_args, **inner_kwargs):
        timed, duration_ms = _time_call(original_scheduler_step, device, *inner_args, **inner_kwargs)
        stage_timings["scheduler_ms"] += duration_ms
        stage_counts["scheduler_calls"] += 1
        return timed

    def wrapped_vae_decode(*inner_args, **inner_kwargs):
        timed, duration_ms = _time_call(original_vae_decode, device, *inner_args, **inner_kwargs)
        stage_timings["vae_decode_ms"] += duration_ms
        stage_counts["vae_decode_calls"] += 1
        return timed

    pipe.transformer.forward = wrapped_transformer_forward
    pipe.scheduler.step = wrapped_scheduler_step
    pipe.vae.decode = wrapped_vae_decode

    def register_one(module_name: str) -> None:
        module = named_modules[module_name]
        stash: dict[str, Any] = {}

        def pre_hook(_module, inputs):
            tensor = inputs[0]
            stash["input_shape"] = list(tensor.shape)
            stash["input_dtype"] = str(tensor.dtype)
            stash["input_numel"] = tensor.numel()
            stash["input_bytes"] = _tensor_nbytes(tensor)
            stash["input_ptr"] = tensor.data_ptr()

        def post_hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            events.append(
                ModuleEvent(
                    step_idx=current_step["idx"],
                    module_name=module_name,
                    block_name=_block_name(module_name),
                    input_shape=stash["input_shape"],
                    input_dtype=stash["input_dtype"],
                    input_numel=stash["input_numel"],
                    input_bytes=stash["input_bytes"],
                    input_ptr=stash["input_ptr"],
                    output_shape=list(tensor.shape),
                    output_dtype=str(tensor.dtype),
                    output_numel=tensor.numel(),
                    output_bytes=_tensor_nbytes(tensor),
                )
            )

        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))

    for module_name in sorted(target_modules):
        if module_name in named_modules:
            register_one(module_name)

    try:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        (prompt_embeds, negative_prompt_embeds), prompt_encode_ms = _time_call(
            pipe.encode_prompt,
            device,
            prompt=args.prompt,
            device=torch.device(device),
            do_classifier_free_guidance=args.guidance_scale > 1.0,
            negative_prompt="",
            max_sequence_length=args.max_sequence_length,
        )
        _, pipe_ms = _time_call(
            pipe,
            device,
            prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            height=height,
            width=width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            num_images_per_prompt=1,
            generator=generator,
            output_type="pil",
            return_dict=True,
            max_sequence_length=args.max_sequence_length,
        )
    finally:
        pipe.transformer.forward = original_transformer_forward
        pipe.scheduler.step = original_scheduler_step
        pipe.vae.decode = original_vae_decode
        for handle in handles:
            handle.remove()

    rows = [event.__dict__ for event in events]
    total_tx_bytes = sum(event.input_bytes for event in events)
    total_rx_bytes = sum(event.output_bytes for event in events)
    provider_meta_log = consume_provider_meta_log()
    runtime_state = edge_dit_lora_runtime_state()
    request_transport = {
        "request_payload_bytes": 0,
        "activation_payload_bytes": 0,
        "request_frame_bytes": 0,
        "activation_frame_bytes": 0,
        "response_payload_bytes": 0,
        "provider_connect_ms": 0.0,
        "provider_header_send_ms": 0.0,
        "provider_activation_send_ms": 0.0,
        "provider_send_ms": 0.0,
        "provider_recv_ms": 0.0,
        "provider_decode_ms": 0.0,
        "provider_roundtrip_ms": 0.0,
    }
    if runtime_state.last_provider_meta:
        request_transport.update(runtime_state.last_provider_meta)
    if provider_meta_log:
        request_transport["provider_meta_log"] = provider_meta_log
    dedup_tx_groups = {}
    block_rx_bytes = defaultdict(int)
    block_invocations = defaultdict(int)
    for event in events:
        dedup_key = (
            event.step_idx,
            event.block_name,
            tuple(event.input_shape),
            event.input_dtype,
            event.input_ptr,
        )
        dedup_tx_groups.setdefault(dedup_key, event.input_bytes)
        block_rx_bytes[(event.step_idx, event.block_name)] += event.output_bytes
        block_invocations[(event.step_idx, event.block_name)] += 1
    dedup_tx_bytes = sum(dedup_tx_groups.values())
    dedup_rx_bytes = total_rx_bytes
    dedup_message_count = len(block_rx_bytes)
    naive_message_count = len(events)

    shape_counter = defaultdict(int)
    for event in events:
        shape_counter[(tuple(event.input_shape), event.input_dtype)] += 1
        shape_counter[(tuple(event.output_shape), event.output_dtype)] += 1
    serialization = _measure_serialization_ms(
        device=device,
        shapes=shape_counter,
        samples_per_shape=args.serialization_samples,
    )

    total_jct_ms = prompt_encode_ms + pipe_ms
    transformer_ms = stage_timings["transformer_ms"]
    scheduler_ms = stage_timings["scheduler_ms"]
    vae_decode_ms = stage_timings["vae_decode_ms"]
    lora_apply_ms = max(transformer_ms - base_dit_compute_ms, 0.0)
    other_ms = max(total_jct_ms - prompt_encode_ms - transformer_ms - scheduler_ms - vae_decode_ms, 0.0)

    warm_lora_lt_no_lora = warm_lora_reference_ms < no_lora_mean
    anomaly_flag = "warm_lora_faster_than_no_lora" if warm_lora_lt_no_lora else None

    scenarios = []
    for bandwidth_gbps in BANDWIDTH_GBPS:
        for rtt_ms in RTT_MS:
            naive_transfer_ms = _scenario_transfer_ms(
                total_tx_bytes + total_rx_bytes,
                naive_message_count,
                bandwidth_gbps,
                rtt_ms,
            )
            dedup_transfer_ms = _scenario_transfer_ms(
                dedup_tx_bytes + dedup_rx_bytes,
                dedup_message_count,
                bandwidth_gbps,
                rtt_ms,
            )
            scenarios.append(
                {
                    "bandwidth_gbps": bandwidth_gbps,
                    "rtt_ms": rtt_ms,
                    "naive_transfer_ms": naive_transfer_ms,
                    "dedup_transfer_ms": dedup_transfer_ms,
                    "serialization_ms": serialization["total_ms"],
                    "text_encoder_ms": prompt_encode_ms,
                    "base_dit_compute_ms": base_dit_compute_ms,
                    "lora_apply_ms": lora_apply_ms,
                    "edge_compute_ms": lora_apply_ms,
                    "vae_decode_ms": vae_decode_ms,
                    "naive_total_jct_ms": naive_transfer_ms + serialization["total_ms"] + total_jct_ms,
                    "dedup_total_jct_ms": dedup_transfer_ms + serialization["total_ms"] + total_jct_ms,
                }
            )

    module_bytes = defaultdict(lambda: {"tx_bytes": 0, "rx_bytes": 0, "count": 0})
    block_bytes = defaultdict(lambda: {"tx_bytes": 0, "rx_bytes": 0, "count": 0})
    for event in events:
        module_bytes[event.module_name]["tx_bytes"] += event.input_bytes
        module_bytes[event.module_name]["rx_bytes"] += event.output_bytes
        module_bytes[event.module_name]["count"] += 1
        block_bytes[event.block_name]["tx_bytes"] += event.input_bytes
        block_bytes[event.block_name]["rx_bytes"] += event.output_bytes
        block_bytes[event.block_name]["count"] += 1

    request_breakdown = {
        "text_encoder_ms": prompt_encode_ms,
        "base_dit_compute_ms": base_dit_compute_ms,
        "lora_apply_ms": lora_apply_ms,
        "scheduler_ms": scheduler_ms,
        "vae_decode_ms": vae_decode_ms,
        "other_ms": other_ms,
        "total_jct_ms": total_jct_ms,
        "transformer_ms": transformer_ms,
    }

    request_breakdown_raw = {
        "prompt_encode_ms": prompt_encode_ms,
        "transformer_ms": transformer_ms,
        "scheduler_ms": scheduler_ms,
        "vae_decode_ms": vae_decode_ms,
        "base_dit_compute_ms": base_dit_compute_ms,
        "warm_lora_reference_ms": warm_lora_reference_ms,
        "no_lora_reference_ms": no_lora_mean,
        "lora_apply_reference_ms": lora_apply_reference_ms,
        "total_jct_ms": total_jct_ms,
        "stage_counts": stage_counts,
    }

    return {
        "height": height,
        "width": width,
        "num_inference_steps": args.num_inference_steps,
        "rows": rows,
        "request_breakdown": request_breakdown,
        "request_breakdown_raw": request_breakdown_raw,
        "warm_lora_lt_no_lora": warm_lora_lt_no_lora,
        "warm_minus_no_lora_ms": warm_lora_reference_ms - no_lora_mean,
        "anomaly_flag": anomaly_flag,
        "naive": {
            "tx_bytes": total_tx_bytes,
            "rx_bytes": total_rx_bytes,
            "total_bytes": total_tx_bytes + total_rx_bytes,
            "message_count": naive_message_count,
        },
        "deduplicated": {
            "tx_bytes": dedup_tx_bytes,
            "rx_bytes": dedup_rx_bytes,
            "total_bytes": dedup_tx_bytes + dedup_rx_bytes,
            "message_count": dedup_message_count,
        },
        "bytes_per_step": {
            str(step_idx): {
                "tx_bytes": sum(event.input_bytes for event in events if event.step_idx == step_idx),
                "rx_bytes": sum(event.output_bytes for event in events if event.step_idx == step_idx),
            }
            for step_idx in sorted({event.step_idx for event in events})
        },
        "bytes_per_block": dict(sorted(block_bytes.items())),
        "bytes_per_module": dict(sorted(module_bytes.items())),
        "serialization": serialization,
        "scenarios": scenarios,
        "edge_compute_reference_ms": lora_apply_reference_ms,
        "provider_transport": request_transport,
        "provider_meta_log": provider_meta_log,
        "runtime_state": {
            "calls": runtime_state.call_counts.get("calls", 0),
            "module_calls": runtime_state.call_counts.get("module_calls", {}),
            "last_provider_meta": runtime_state.last_provider_meta,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lora-dir", type=Path, default=Path(DEFAULT_LORA))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt", default="a detailed studio portrait with soft cinematic lighting")
    ap.add_argument("--height-list", default="512,768,1024")
    ap.add_argument("--width-list", default="512,768,1024")
    ap.add_argument("--num-inference-steps", type=int, default=9)
    ap.add_argument("--guidance-scale", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-sequence-length", type=int, default=512)
    ap.add_argument("--serialization-samples", type=int, default=2)
    args = ap.parse_args()

    heights = [int(part) for part in args.height_list.split(",")]
    widths = [int(part) for part in args.width_list.split(",")]
    if len(heights) != len(widths):
        raise ValueError("height-list and width-list must have the same length")

    ensure_layout()
    run_id = utc_timestamp()
    from diffusers import DiffusionPipeline

    pipe, load_ms = _time_call(
        DiffusionPipeline.from_pretrained,
        "cpu",
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    )
    _, to_device_ms = _time_call(pipe.to, args.device, args.device)
    pipe.set_progress_bar_config(disable=True)

    payload = {
        "run_id": run_id,
        "model": args.model,
        "lora_dir": str(args.lora_dir),
        "device": args.device,
        "prompt": args.prompt,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "pipeline_load_ms": load_ms,
        "pipeline_to_device_ms": to_device_ms,
        "load_lora_ms": None,
        "resolutions": [],
    }

    try:
        reset_edge_dit_lora_runtime_state()
        for height, width in zip(heights, widths):
            payload["resolutions"].append(_collect_for_resolution(pipe, args, height, width))
    finally:
        del pipe
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    raw_path = RAW_ROOT / "exp3" / run_id / "experiment3_raw.json"
    processed_path = PROCESSED_ROOT / "experiment3_summary.json"
    write_json(raw_path, payload)
    write_json(processed_path, payload)
    print(json.dumps({"raw_path": str(raw_path), "processed_path": str(processed_path)}, indent=2))


if __name__ == "__main__":
    main()
