#!/usr/bin/env python3
"""Run real single-GPU diffusion batch-gate trials with runtime telemetry."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from experiment_common import (
    CONFIGS_ROOT,
    DERIVED_ADAPTER_ROOT,
    RAW_ROOT,
    ensure_layout,
    first_existing_path,
    percentile,
    utc_timestamp,
    write_json,
)


def _load_target_modules(path: Path) -> list[str]:
    from safetensors.torch import load_file

    state = load_file(str(path / "adapter_model.safetensors"))
    logical_modules = {
        key.rsplit(".lora_", 1)[0] for key in state if ".lora_" in key
    }
    runtime_modules: set[str] = set()
    for module in logical_modules:
        if module.endswith(
            (".attention.to_q", ".attention.to_k", ".attention.to_v")
        ):
            module = module.rsplit(".", 1)[0] + ".to_qkv"
        elif module.endswith((".feed_forward.w1", ".feed_forward.w3")):
            module = module.rsplit(".", 1)[0] + ".w13"
        runtime_modules.add("transformer." + module)
    return sorted(runtime_modules)


def _validated_mixed_catalog_paths(
    catalog_root: Path,
) -> tuple[list[Path], dict[str, Any]]:
    """Return manifest-ordered, distinct generated adapters for mixed batches."""
    from verify_lora_catalog_manifest import verify_catalog

    summary = verify_catalog(catalog_root)
    manifest = json.loads(
        (catalog_root / "catalog_manifest.json").read_text(encoding="utf-8")
    )
    return [
        catalog_root / entry["adapter_name"] for entry in manifest["entries"]
    ], summary


def _sampling_params(
    args: argparse.Namespace,
    *,
    lora_request: Any,
    extra_args: dict[str, Any],
    seed: int,
) -> Any:
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=seed,
        num_outputs_per_prompt=1,
        lora_request=lora_request,
        lora_scale=args.lora_scale,
        extra_args=extra_args,
    )


def _metrics(output: Any) -> dict[str, Any]:
    value = getattr(output, "metrics", None)
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return json.loads(json.dumps(value, default=lambda item: getattr(item, "__dict__", str(item))))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _latency_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "total_ms": 0.0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    return {
        "count": len(values),
        "total_ms": sum(values),
        "mean_ms": statistics.fmean(values),
        "p50_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
        "max_ms": max(values),
    }


def _event_elapsed_summary(
    events: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    return _latency_summary(
        [
            float(event["elapsed_ms"])
            for event in events
            if event.get("elapsed_ms") is not None
        ]
    )


def _swap_cycle_latency_summary(
    swap_out_events: list[dict[str, Any]],
    swap_in_events: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    pending: dict[tuple[Any, ...], list[int]] = {}
    paired_latencies_ms: list[float] = []
    events = sorted(
        [*swap_out_events, *swap_in_events],
        key=lambda event: int(event.get("monotonic_ns", 0)),
    )
    for event in events:
        worker = (event.get("process_id"), event.get("cuda_visible_devices"))
        slot_index = event.get("slot_index")
        if event.get("event") == "lora_gpu_slot_swap_out":
            key = (
                worker,
                slot_index,
                event.get("adapter_id"),
                event.get("replacement_adapter_id"),
            )
            pending.setdefault(key, []).append(int(event["monotonic_ns"]))
            continue
        key = (
            worker,
            slot_index,
            event.get("evicted_adapter_id"),
            event.get("adapter_id"),
        )
        starts = pending.get(key)
        if not starts:
            continue
        start_ns = starts.pop(0)
        paired_latencies_ms.append(
            (int(event["monotonic_ns"]) - start_ns) / 1_000_000.0
        )
    return _latency_summary(paired_latencies_ms)


def _scheduler_parallelism_summary(
    scheduler_waves: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate scheduler state across concurrently running replicas."""
    state_by_worker: dict[tuple[Any, Any], dict[str, int]] = {}
    summary_by_worker: dict[str, dict[str, Any]] = {}
    global_peak_active = 0
    global_peak_waiting = 0
    for event in sorted(
        scheduler_waves,
        key=lambda row: int(row.get("monotonic_ns", 0)),
    ):
        worker = (event.get("process_id"), event.get("cuda_visible_devices"))
        state = state_by_worker.setdefault(worker, {"active": 0, "waiting": 0})
        state["active"] = int(event.get("active_requests", 0))
        state["waiting"] = int(event.get("waiting_requests", 0))
        worker_key = f"pid={worker[0]}|cuda={worker[1]}"
        worker_summary = summary_by_worker.setdefault(
            worker_key,
            {
                "process_id": worker[0],
                "cuda_visible_devices": worker[1],
                "peak_active_requests": 0,
                "peak_waiting_requests": 0,
                "scheduler_wave_count": 0,
                "scheduled_new_request_count": 0,
                "finished_request_count": 0,
            },
        )
        worker_summary["peak_active_requests"] = max(
            worker_summary["peak_active_requests"], state["active"]
        )
        worker_summary["peak_waiting_requests"] = max(
            worker_summary["peak_waiting_requests"], state["waiting"]
        )
        worker_summary["scheduler_wave_count"] += 1
        worker_summary["scheduled_new_request_count"] += len(
            event.get("scheduled_new_request_ids", [])
        )
        worker_summary["finished_request_count"] += len(
            event.get("finished_request_ids", [])
        )
        global_peak_active = max(
            global_peak_active,
            sum(item["active"] for item in state_by_worker.values()),
        )
        global_peak_waiting = max(
            global_peak_waiting,
            sum(item["waiting"] for item in state_by_worker.values()),
        )
    return {
        "global_peak_active_requests": global_peak_active,
        "global_peak_waiting_requests": global_peak_waiting,
        "per_worker": list(summary_by_worker.values()),
    }


def _burst_lifecycle_summary(
    trials: list[dict[str, Any]],
    scheduler_waves: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recover per-request burst timing from real scheduler telemetry.

    The input order of ``scheduled_new_request_ids`` is matched to the input
    order recorded by ``_trial``. A single ``omni.generate`` call submits the
    whole burst, so all requests use the same client arrival timestamp.
    """
    trial_summaries: list[dict[str, Any]] = []
    for trial in trials:
        for wave in trial.get("waves", []):
            request_rows = list(wave.get("requests", []))
            if not request_rows:
                continue
            arrival_ns = int(wave["client_submit_monotonic_ns"])
            return_ns = int(wave["client_return_monotonic_ns"])
            relevant_events = [
                event
                for event in scheduler_waves
                if arrival_ns <= int(event.get("monotonic_ns", 0)) <= return_ns
            ]
            scheduled_ids = [
                request_id
                for event in relevant_events
                for request_id in event.get("scheduled_new_request_ids", [])
            ]
            completed_at_ns: dict[str, int] = {}
            for event in relevant_events:
                event_time_ns = int(event.get("monotonic_ns", 0))
                for request_id in event.get("finished_request_ids", []):
                    completed_at_ns.setdefault(str(request_id), event_time_ns)

            use_scheduler_ids = len(scheduled_ids) == len(request_rows)
            rows = []
            for request_index, request_row in enumerate(request_rows):
                runtime_request_id = (
                    str(scheduled_ids[request_index]) if use_scheduler_ids else None
                )
                completed_ns = (
                    completed_at_ns.get(runtime_request_id)
                    if runtime_request_id is not None
                    else None
                )
                completion_source = "scheduler_finished_request_id"
                if completed_ns is None:
                    completed_ns = return_ns
                    completion_source = "client_return_fallback"
                rows.append(
                    {
                        **request_row,
                        "runtime_request_id": runtime_request_id,
                        "arrival_monotonic_ns": arrival_ns,
                        "completion_monotonic_ns": completed_ns,
                        "completion_source": completion_source,
                        "latency_ms": (completed_ns - arrival_ns) / 1_000_000.0,
                    }
                )
            latencies_ms = [float(row["latency_ms"]) for row in rows]
            completed_rows = [
                row
                for row in rows
                if row["completion_source"] == "scheduler_finished_request_id"
            ]
            client_completed_request_count = min(
                int(wave.get("output_count", 0)), len(rows)
            )
            last_completion_ns = max(
                (int(row["completion_monotonic_ns"]) for row in rows),
                default=return_ns,
            )
            trial_summaries.append(
                {
                    "trial_index": trial.get("trial_index"),
                    "wave_index": wave["wave_index"],
                    "client_submit_monotonic_ns": arrival_ns,
                    "client_return_monotonic_ns": return_ns,
                    "request_count": len(rows),
                    "scheduler_admitted_request_count": len(scheduled_ids),
                    "scheduler_completed_request_count": len(completed_rows),
                    "client_completed_request_count": client_completed_request_count,
                    "last_completion_monotonic_ns": last_completion_ns,
                    "makespan_ms": (last_completion_ns - arrival_ns) / 1_000_000.0,
                    "p50_request_latency_ms": percentile(latencies_ms, 50.0),
                    "p95_request_latency_ms": percentile(latencies_ms, 95.0),
                    "p99_request_latency_ms": percentile(latencies_ms, 99.0),
                    "completion_timestamp_source": (
                        "scheduler_finished_request_id"
                        if len(completed_rows) == len(rows)
                        else "mixed_scheduler_and_client_return_fallback"
                    ),
                    "requests": rows,
                }
            )

    primary = trial_summaries[-1] if trial_summaries else None
    return {
        "trials": trial_summaries,
        "measured_trial": primary,
        "completed_request_count": (
            primary["client_completed_request_count"] if primary else 0
        ),
        "failed_request_count": (
            primary["request_count"] - primary["client_completed_request_count"]
            if primary
            else 0
        ),
        "makespan_ms": primary["makespan_ms"] if primary else None,
        "p50_request_latency_ms": (
            primary["p50_request_latency_ms"] if primary else None
        ),
        "p95_request_latency_ms": (
            primary["p95_request_latency_ms"] if primary else None
        ),
        "p99_request_latency_ms": (
            primary["p99_request_latency_ms"] if primary else None
        ),
    }


def _edge_remote_rpc_summary(lora_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize real remote residual calls without assuming one call per block."""
    rpc_events = [
        event
        for event in lora_events
        if event.get("event") == "edge_lora_residual"
    ]
    module_counts: dict[str, int] = {}
    request_step_module_counts: dict[str, dict[str, dict[str, int]]] = {}
    provider_roundtrip_ms: list[float] = []
    invocation_elapsed_ms: list[float] = []
    activation_payload_bytes = 0
    response_payload_bytes = 0
    for event in rpc_events:
        module_name = str(event.get("module_name", "unknown"))
        module_counts[module_name] = module_counts.get(module_name, 0) + 1
        runtime_request_ids = event.get("runtime_request_ids")
        if not isinstance(runtime_request_ids, list) or not runtime_request_ids:
            runtime_request_ids = [
                event.get("runtime_request_id")
                or event.get("request_id")
                or "unknown"
            ]
        step_index = str(event.get("denoise_step_index", "unknown"))
        for request_id in runtime_request_ids:
            request_steps = request_step_module_counts.setdefault(
                str(request_id), {}
            )
            step_modules = request_steps.setdefault(step_index, {})
            step_modules[module_name] = step_modules.get(module_name, 0) + 1
        provider_meta = event.get("provider_meta") or {}
        if isinstance(provider_meta, dict):
            roundtrip = provider_meta.get("provider_roundtrip_ms")
            if roundtrip is not None:
                provider_roundtrip_ms.append(float(roundtrip))
            activation_payload_bytes += int(
                provider_meta.get("activation_payload_bytes", 0)
            )
            response_payload_bytes += int(
                provider_meta.get("response_payload_bytes", 0)
            )
        if event.get("invocation_elapsed_ms") is not None:
            invocation_elapsed_ms.append(float(event["invocation_elapsed_ms"]))
    steps_per_request = {
        request_id: len(step_counts)
        for request_id, step_counts in request_step_module_counts.items()
    }
    return {
        "rpc_event_count": len(rpc_events),
        "rpc_module_call_counts": module_counts,
        "rpc_request_step_module_call_counts": request_step_module_counts,
        "rpc_steps_observed_per_runtime_request": steps_per_request,
        "rpc_provider_roundtrip_total_ms": sum(provider_roundtrip_ms),
        "rpc_provider_roundtrip_mean_ms": (
            statistics.fmean(provider_roundtrip_ms)
            if provider_roundtrip_ms
            else None
        ),
        "rpc_invocation_elapsed_total_ms": sum(invocation_elapsed_ms),
        "rpc_activation_payload_total_bytes": activation_payload_bytes,
        "rpc_response_payload_total_bytes": response_payload_bytes,
        "rpc_bidirectional_payload_total_bytes": (
            activation_payload_bytes + response_payload_bytes
        ),
    }


def _unwrap_single_rpc_result(value: Any) -> dict[str, Any] | None:
    """Return a single-stage collective-RPC mapping when available."""
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value if isinstance(value, dict) else None


def _write_resolved_deploy_config(
    source: Path,
    output: Path,
    configured_max_batch_size: int,
    resident_lora_count: int,
    resident_gpu_lora_count: int,
    enable_mixed_lora_batch: bool,
    num_replicas: int,
    devices: str | None,
    tensor_parallel_size: int,
    data_parallel_size: int,
) -> Path:
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"deploy config must contain a mapping: {source}")
    stage_configs = list(payload.get("stages") or [])
    for stage in stage_configs:
        if isinstance(stage, dict):
            stage["max_num_seqs"] = configured_max_batch_size
            stage["max_cpu_loras"] = max(1, resident_lora_count)
            stage["max_gpu_loras"] = max(1, resident_gpu_lora_count)
            stage["enable_mixed_lora_batch"] = enable_mixed_lora_batch
            stage["num_replicas"] = num_replicas
            if devices is not None:
                stage["devices"] = devices
            parallel_config = dict(stage.get("parallel_config") or {})
            parallel_config["tensor_parallel_size"] = tensor_parallel_size
            parallel_config["data_parallel_size"] = data_parallel_size
            stage["parallel_config"] = parallel_config
    platform_configs = (payload.get("platforms") or {}).get("cuda") or {}
    for stage in list(platform_configs.get("stages") or []):
        if isinstance(stage, dict):
            stage["max_num_seqs"] = configured_max_batch_size
            stage["max_cpu_loras"] = max(1, resident_lora_count)
            stage["max_gpu_loras"] = max(1, resident_gpu_lora_count)
            stage["enable_mixed_lora_batch"] = enable_mixed_lora_batch
            stage["num_replicas"] = num_replicas
            if devices is not None:
                stage["devices"] = devices
            parallel_config = dict(stage.get("parallel_config") or {})
            parallel_config["tensor_parallel_size"] = tensor_parallel_size
            parallel_config["data_parallel_size"] = data_parallel_size
            stage["parallel_config"] = parallel_config
    output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return output


def _trial(
    omni: Any,
    args: argparse.Namespace,
    *,
    trial_index: int,
    lora_requests: list[Any],
    extra_args: dict[str, Any] | list[dict[str, Any]],
) -> dict[str, Any]:
    request_count = args.client_concurrency or args.batch_size
    working_set = args.mixed_lora_working_set or len(lora_requests)
    wave_rows: list[dict[str, Any]] = []
    total_elapsed_ms = 0.0
    for wave_index in range(args.lora_wave_count):
        prompts = [{"prompt": args.prompt} for _ in range(request_count)]
        adapter_offset = (
            args.lora_adapter_offset
            + (trial_index * args.lora_wave_count + wave_index) * working_set
        )
        params_by_request = []
        for index in range(request_count):
            if index < args.base_only_request_count:
                lora_request = None
            elif args.mode == "all_cloud" and args.mixed_lora_batch:
                lora_request = lora_requests[
                    (
                        adapter_offset
                        + ((index - args.base_only_request_count) % working_set)
                    )
                    % len(lora_requests)
                ]
            else:
                lora_request = lora_requests[
                    (adapter_offset + (index % working_set)) % len(lora_requests)
                ]
            params_by_request.append(
                _sampling_params(
                    args,
                    lora_request=lora_request,
                    extra_args=(
                        extra_args[index % len(extra_args)]
                        if isinstance(extra_args, list)
                        else extra_args
                    ),
                    seed=(
                        args.seed
                        + trial_index * args.lora_wave_count * request_count
                        + wave_index * request_count
                        + index
                    ),
                )
            )
        client_submit_monotonic_ns = time.monotonic_ns()
        client_submit_wall_time_ns = time.time_ns()
        start = time.perf_counter()
        try:
            outputs = omni.generate(
                prompts,
                params_by_request[0],
                use_tqdm=False,
                per_request_sampling_params=[[params] for params in params_by_request],
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            client_return_monotonic_ns = time.monotonic_ns()
            client_return_wall_time_ns = time.time_ns()
            errors = [
                getattr(output, "error", None)
                for output in outputs
                if getattr(output, "error", None)
            ]
            wave_rows.append(
                {
                    "wave_index": wave_index,
                    "success": not errors and len(outputs) == request_count,
                    "elapsed_ms": elapsed_ms,
                    "output_count": len(outputs),
                    "errors": errors,
                    "metrics": [_metrics(output) for output in outputs],
                    "client_submit_monotonic_ns": client_submit_monotonic_ns,
                    "client_submit_wall_time_ns": client_submit_wall_time_ns,
                    "client_return_monotonic_ns": client_return_monotonic_ns,
                    "client_return_wall_time_ns": client_return_wall_time_ns,
                    "requests": [
                        {
                            "client_request_index": index,
                            "lora_int_id": getattr(
                                params.lora_request, "lora_int_id", None
                            ),
                        }
                        for index, params in enumerate(params_by_request)
                    ],
                    "request_lora_ids": [
                        getattr(params.lora_request, "lora_int_id", None)
                        for params in params_by_request
                    ],
                    "completed_replica_ids": [
                        getattr(output, "replica_id", None) for output in outputs
                    ],
                }
            )
            total_elapsed_ms += elapsed_ms
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            client_return_monotonic_ns = time.monotonic_ns()
            client_return_wall_time_ns = time.time_ns()
            wave_rows.append(
                {
                    "wave_index": wave_index,
                    "success": False,
                    "elapsed_ms": elapsed_ms,
                    "output_count": 0,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                    "metrics": [],
                    "client_submit_monotonic_ns": client_submit_monotonic_ns,
                    "client_submit_wall_time_ns": client_submit_wall_time_ns,
                    "client_return_monotonic_ns": client_return_monotonic_ns,
                    "client_return_wall_time_ns": client_return_wall_time_ns,
                    "requests": [
                        {
                            "client_request_index": index,
                            "lora_int_id": getattr(
                                params.lora_request, "lora_int_id", None
                            ),
                        }
                        for index, params in enumerate(params_by_request)
                    ],
                    "request_lora_ids": [
                        getattr(params.lora_request, "lora_int_id", None)
                        for params in params_by_request
                    ],
                    "completed_replica_ids": [],
                }
            )
            total_elapsed_ms += elapsed_ms
            break
    return {
        "success": all(row["success"] for row in wave_rows),
        "elapsed_ms": total_elapsed_ms,
        "output_count": sum(int(row["output_count"]) for row in wave_rows),
        "errors": [error for row in wave_rows for error in row["errors"]],
        "metrics": [metric for row in wave_rows for metric in row["metrics"]],
        "request_lora_ids": [
            adapter_id
            for row in wave_rows
            for adapter_id in row["request_lora_ids"]
        ],
        "completed_replica_ids": [
            replica_id
            for row in wave_rows
            for replica_id in row["completed_replica_ids"]
        ],
        "waves": wave_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all_cloud", "offload_equivalent"), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument(
        "--client-concurrency",
        type=int,
        help=(
            "Burst request count for a C_peak trial. When set, this may exceed "
            "configured-max-batch-size and scheduler telemetry distinguishes "
            "active from waiting requests."
        ),
    )
    parser.add_argument("--configured-max-batch-size", type=int)
    parser.add_argument(
        "--base-only-request-count",
        type=int,
        default=0,
        help=(
            "Number of requests in each submitted burst that intentionally use "
            "the base model without a Cloud LoRA. Remaining requests use the "
            "selected Cloud or logical offload placement."
        ),
    )
    parser.add_argument(
        "--num-replicas",
        type=int,
        default=1,
        help="Independent diffusion replicas for DP-style topology runs.",
    )
    parser.add_argument(
        "--devices",
        help="Comma-separated CUDA device pool used by the diffusion stage.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Devices consumed by each diffusion replica.",
    )
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        default=1,
        help="Engine data-parallel groups within each diffusion replica.",
    )
    parser.add_argument(
        "--topology-name",
        default="single_gpu",
        help="Result label such as DP4, TP2DP2, or TP4.",
    )
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=5)
    parser.add_argument(
        "--model",
        type=Path,
        default=first_existing_path(
            [
                Path("/data/models/Tongyi-MAI--Z-Image-Turbo"),
                Path("/home/hucc/models/Tongyi-MAI--Z-Image-Turbo"),
            ]
        ),
    )
    parser.add_argument("--deploy-config", type=Path, default=CONFIGS_ROOT / "cloud" / "z_image_cloud_clean.yaml")
    parser.add_argument("--lora-path", type=Path, default=DERIVED_ADAPTER_ROOT / "zimage_distill_patch_vllm")
    parser.add_argument("--placeholder-lora", type=Path, default=DERIVED_ADAPTER_ROOT / "zimage_distill_patch_edge_placeholder")
    parser.add_argument("--edge-host", default="100.119.106.3")
    parser.add_argument("--edge-port", type=int, default=9262)
    parser.add_argument("--edge-adapter-id", default="synth_distill_patch_00")
    parser.add_argument(
        "--edge-adapter-ids",
        nargs="*",
        default=None,
        help=(
            "Optional per-request Edge adapter IDs. Distinct IDs require one "
            "RPC group per adapter for every targeted runtime module."
        ),
    )
    parser.add_argument("--edge-timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--offload-execution-mode",
        choices=("memory_only", "remote"),
        default="memory_only",
        help=(
            "memory_only removes Cloud LoRA residency for HBM capacity isolation; "
            "remote executes selected real residual RPCs."
        ),
    )
    parser.add_argument(
        "--edge-target-modules",
        nargs="*",
        default=None,
        help="Optional real module-name subset for bounded remote-RPC smoke tests.",
    )
    parser.add_argument(
        "--max-planned-remote-rpcs",
        type=int,
        default=64,
        help=(
            "Fail before model startup when the unbatched upper bound exceeds "
            "this bounded-smoke limit."
        ),
    )
    parser.add_argument(
        "--allow-large-remote-rpc-plan",
        action="store_true",
        help="Explicitly allow a remote plan above --max-planned-remote-rpcs.",
    )
    parser.add_argument("--lora-name", default="zimage_distill_patch")
    parser.add_argument("--lora-int-id", type=int, default=1)
    parser.add_argument("--active-lora-int-id", type=int)
    parser.add_argument("--cold-lora-before-measured", action="store_true")
    parser.add_argument("--cold-source-lora-int-id", type=int, default=1)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument(
        "--lora-diagnostic-mode",
        choices=(
            "normal",
            "route_only",
            "route_gather",
            "compute_no_writeback",
        ),
        default="normal",
        help=(
            "Controlled LoRA-path diagnostic. Non-normal modes intentionally "
            "do not produce a semantically complete LoRA residual."
        ),
    )
    parser.add_argument(
        "--lora-route-unique-mode",
        choices=("device_unique", "host_cached"),
        default="device_unique",
        help=(
            "Choose the diagnostic slot-dedup implementation. host_cached "
            "derives unique slots from the CPU request tuple and avoids "
            "torch.unique(...).tolist() synchronization."
        ),
    )
    parser.add_argument(
        "--torch-profiler-trace",
        action="store_true",
        help="Export a high-perturbation PyTorch CPU/CUDA/memory trace.",
    )
    parser.add_argument("--torch-profiler-max-steps", type=int, default=1)
    parser.add_argument("--resident-lora-count", type=int, default=0)
    parser.add_argument(
        "--resident-gpu-lora-count",
        type=int,
        help="GPU-resident slots to prepopulate; defaults to all resident LoRAs.",
    )
    parser.add_argument(
        "--resident-lora-path",
        type=Path,
        default=DERIVED_ADAPTER_ROOT / "zimage_distill_patch_vllm",
    )
    parser.add_argument(
        "--mixed-lora-batch",
        action="store_true",
        help=(
            "Run multiple preloaded LoRAs in one scheduler wave and select "
            "their GPU slots per request."
        ),
    )
    parser.add_argument(
        "--mixed-lora-catalog",
        type=Path,
        default=DERIVED_ADAPTER_ROOT / "edge_replay_cloud_catalog",
        help="Directory containing one subdirectory per distinct LoRA adapter.",
    )
    parser.add_argument(
        "--mixed-lora-working-set",
        type=int,
        help=(
            "Distinct adapters assigned round-robin to requests; defaults to "
            "the resident catalog size. This may exceed GPU slots so that "
            "real slot swap-in/out is observable."
        ),
    )
    parser.add_argument(
        "--minimum-distinct-lora-requests",
        type=int,
        default=2,
        help=(
            "Minimum distinct Cloud LoRA IDs that must be requested and mapped "
            "in a mixed-LoRA trial. Use one for an unavoidable C=1 baseline."
        ),
    )
    parser.add_argument(
        "--lora-wave-count",
        type=int,
        default=1,
        help=(
            "Sequential scheduler waves per trial. With resident LoRAs above "
            "GPU slots, each wave advances the adapter group and exercises "
            "GPU-slot LRU swap-in/out while preserving concurrent activation."
        ),
    )
    parser.add_argument(
        "--lora-adapter-offset",
        type=int,
        default=0,
        help=(
            "Offset the first adapter group selected by each trial. This makes "
            "warm GPU-slot and cold swap-in comparisons reproducible."
        ),
    )
    parser.add_argument(
        "--require-gpu-slot-swap",
        action="store_true",
        help="Fail the trial unless telemetry records at least one slot swap-in/out.",
    )
    parser.add_argument("--prompt", default="a detailed studio portrait")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default=utc_timestamp())
    args = parser.parse_args()
    if args.configured_max_batch_size is None:
        args.configured_max_batch_size = args.batch_size
    if (
        args.client_concurrency is None
        and args.configured_max_batch_size < args.batch_size
    ):
        raise ValueError("configured max batch size cannot be below requested batch size")
    if args.client_concurrency is not None and args.client_concurrency < 1:
        raise ValueError("client concurrency must be positive")
    request_count_for_validation = args.client_concurrency or args.batch_size
    if args.base_only_request_count < 0:
        raise ValueError("base-only request count cannot be negative")
    if args.base_only_request_count > request_count_for_validation:
        raise ValueError("base-only request count exceeds submitted burst size")
    if args.num_replicas < 1:
        raise ValueError("num replicas must be positive")
    if args.tensor_parallel_size < 1:
        raise ValueError("tensor parallel size must be positive")
    if args.data_parallel_size < 1:
        raise ValueError("data parallel size must be positive")
    if args.devices is not None:
        device_count = len([item for item in args.devices.split(",") if item.strip()])
        expected_devices = (
            args.num_replicas
            * args.tensor_parallel_size
            * args.data_parallel_size
        )
        if device_count != expected_devices:
            raise ValueError(
                "devices must enumerate exactly num_replicas * "
                f"tensor_parallel_size values ({expected_devices}), got {device_count}"
            )
    if args.minimum_distinct_lora_requests < 1:
        raise ValueError("minimum distinct LoRA requests must be positive")
    if (
        args.mixed_lora_batch
        and args.minimum_distinct_lora_requests
        > request_count_for_validation - args.base_only_request_count
    ):
        raise ValueError(
            "minimum distinct LoRA requests exceeds non-base requests in burst"
        )
    if args.active_lora_int_id is None:
        args.active_lora_int_id = args.lora_int_id
    if args.resident_lora_count < 0:
        raise ValueError("resident LoRA count cannot be negative")
    if args.resident_gpu_lora_count is None:
        args.resident_gpu_lora_count = args.resident_lora_count
    if args.resident_gpu_lora_count < 0:
        raise ValueError("resident GPU LoRA count cannot be negative")
    if args.mode == "all_cloud" and args.resident_lora_count:
        if not 1 <= args.active_lora_int_id <= args.resident_lora_count:
            raise ValueError("active LoRA ID must be resident")
    if args.cold_lora_before_measured:
        if args.mode != "all_cloud" or args.resident_gpu_lora_count < 1:
            raise ValueError("cold LoRA requires an All-Cloud GPU slot")
        if args.resident_lora_count < 2:
            raise ValueError("cold LoRA requires at least two resident adapters")
        if args.active_lora_int_id == args.cold_source_lora_int_id:
            raise ValueError("cold source and active LoRA IDs must differ")
        if not 1 <= args.cold_source_lora_int_id <= args.resident_lora_count:
            raise ValueError("cold source LoRA ID must be resident")
    if args.resident_gpu_lora_count > args.resident_lora_count:
        raise ValueError("resident GPU LoRA count cannot exceed resident LoRA count")
    if (
        args.mode == "all_cloud"
        and args.resident_lora_count < 1
        and args.mixed_lora_batch
    ):
        raise ValueError("mixed All-Cloud mode requires at least one resident LoRA")
    if args.mode == "offload_equivalent" and args.resident_lora_count:
        raise ValueError("Offload-Equivalent must not retain Cloud LoRA residency")
    if args.mixed_lora_batch and args.mode != "all_cloud":
        raise ValueError("mixed LoRA batch is only valid for all_cloud")
    if args.mixed_lora_batch and args.resident_gpu_lora_count < 2:
        raise ValueError("mixed LoRA batch requires at least two GPU LoRA slots")
    if args.lora_wave_count < 1:
        raise ValueError("lora wave count must be positive")
    if args.require_gpu_slot_swap:
        if not args.mixed_lora_batch:
            raise ValueError("GPU-slot swap validation requires mixed LoRA batches")
        if args.resident_lora_count <= args.resident_gpu_lora_count:
            raise ValueError(
                "GPU-slot swap validation requires resident LoRAs above GPU slots"
            )
        if (
            args.lora_wave_count < 2
            and (args.client_concurrency or args.batch_size)
            <= args.resident_gpu_lora_count
        ):
            raise ValueError("GPU-slot swap validation requires at least two waves")

    ensure_layout()
    mixed_catalog_summary: dict[str, Any] | None = None
    validated_catalog_paths: list[Path] = []
    if args.mixed_lora_batch:
        validated_catalog_paths, mixed_catalog_summary = _validated_mixed_catalog_paths(
            args.mixed_lora_catalog
        )
    experiment_kind = "c_peak" if args.client_concurrency is not None else "batch_gate"
    request_count = args.client_concurrency or args.batch_size
    run_dir = (
        RAW_ROOT
        / experiment_kind
        / args.run_id
        / args.mode
        / f"client_{request_count}_batch_{args.configured_max_batch_size}"
    )
    telemetry_dir = run_dir / "telemetry"
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_deploy_config = _write_resolved_deploy_config(
        args.deploy_config,
        run_dir / "resolved_deploy_config.yaml",
        args.configured_max_batch_size,
        args.resident_lora_count,
        args.resident_gpu_lora_count,
        args.mixed_lora_batch,
        args.num_replicas,
        args.devices,
        args.tensor_parallel_size,
        args.data_parallel_size,
    )
    os.environ["VLLM_OMNI_EXPERIMENT_TELEMETRY_DIR"] = str(telemetry_dir)
    os.environ["VLLM_OMNI_EXPERIMENT_RUN_ID"] = args.run_id
    os.environ["VLLM_OMNI_LORA_DIAGNOSTIC_MODE"] = args.lora_diagnostic_mode
    os.environ[
        "VLLM_OMNI_LORA_ROUTE_UNIQUE_MODE"
    ] = args.lora_route_unique_mode
    if args.torch_profiler_trace:
        os.environ["VLLM_OMNI_LORA_TORCH_PROFILER_DIR"] = str(
            telemetry_dir / "torch_profiler"
        )
        os.environ["VLLM_OMNI_LORA_TORCH_PROFILER_MAX_STEPS"] = str(
            args.torch_profiler_max_steps
        )
        os.environ["VLLM_OMNI_LORA_TORCH_PROFILER_SKIP_STEPS"] = str(
            args.warmup_runs * args.num_inference_steps
        )
    else:
        for name in (
            "VLLM_OMNI_LORA_TORCH_PROFILER_DIR",
            "VLLM_OMNI_LORA_TORCH_PROFILER_MAX_STEPS",
            "VLLM_OMNI_LORA_TORCH_PROFILER_SKIP_STEPS",
        ):
            os.environ.pop(name, None)

    from vllm.lora.request import LoRARequest
    from vllm_omni import Omni
    from vllm_omni.diffusion.lora.edge_dit_lora_metadata import (
        materialize_edge_dit_lora_runtime_metadata,
    )

    if args.mode == "all_cloud" and args.resident_lora_count:
        lora_requests = [
            LoRARequest(
                args.lora_name,
                args.active_lora_int_id,
                str(args.lora_path),
            )
        ]
        extra_args: dict[str, Any] = {}
    elif args.mode == "all_cloud":
        lora_requests = [None]
        extra_args = {}
    elif args.offload_execution_mode == "memory_only":
        lora_requests = [None]
        extra_args = {}
    else:
        lora_requests = [
            LoRARequest(
                "edge_placeholder",
                args.active_lora_int_id,
                str(args.placeholder_lora),
            )
        ]
        target_modules = _load_target_modules(args.placeholder_lora)
        if args.edge_target_modules is not None:
            requested_targets = set(args.edge_target_modules)
            target_modules = [
                module for module in target_modules if module in requested_targets
            ]
            missing_targets = requested_targets - set(target_modules)
            if missing_targets:
                raise ValueError(
                    "unknown edge target modules: " + ", ".join(sorted(missing_targets))
                )
        if not target_modules:
            raise ValueError("remote offload requires at least one target module")
        edge_adapter_ids = list(args.edge_adapter_ids or [args.edge_adapter_id])
        if not edge_adapter_ids:
            raise ValueError("remote offload requires at least one Edge adapter ID")
        request_edge_adapter_ids = [
            edge_adapter_ids[index % len(edge_adapter_ids)]
            for index in range(request_count)
        ]
        planned_remote_adapter_groups_per_wave = len(
            set(request_edge_adapter_ids)
        )
        planned_remote_rpcs_per_denoise_wave = (
            len(target_modules) * planned_remote_adapter_groups_per_wave
        )
        planned_remote_rpcs_per_batched_request_group = (
            planned_remote_rpcs_per_denoise_wave * args.num_inference_steps
        )
        planned_remote_rpc_upper_bound = (
            len(target_modules) * args.num_inference_steps * request_count
        )
        if (
            planned_remote_rpc_upper_bound > args.max_planned_remote_rpcs
            and not args.allow_large_remote_rpc_plan
        ):
            raise ValueError(
                "remote plan exceeds bounded-smoke limit: "
                f"{len(target_modules)} runtime LoRA modules x "
                f"{planned_remote_adapter_groups_per_wave} adapter groups x "
                f"{args.num_inference_steps} denoise steps = "
                f"{planned_remote_rpcs_per_batched_request_group} RPCs per "
                "fully batched request group; unbatched upper bound for "
                f"{request_count} requests is {planned_remote_rpc_upper_bound}; pass "
                "--allow-large-remote-rpc-plan only after reviewing transport "
                "time and worker capacity"
            )
        extra_args = [
            {
                "edge_dit_lora_metadata": (
                    materialize_edge_dit_lora_runtime_metadata(
                        {
                            "batch_gate": {
                                "modules": target_modules,
                                "placement": "edge_remote",
                                "wire_precision": "fp16",
                                "edge_worker_host": args.edge_host,
                                "edge_worker_port": args.edge_port,
                                "adapter_id": edge_adapter_id,
                                "scale": args.lora_scale,
                                "fail_closed": True,
                                "timeout_s": args.edge_timeout_s,
                            }
                        }
                    )
                )
            }
            for edge_adapter_id in request_edge_adapter_ids
        ]

    try:
        omni = Omni(model=str(args.model), deploy_config=str(resolved_deploy_config))
    except Exception as exc:
        startup_failure = {
            "success": False,
            "failure_stage": "engine_startup",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "topology": {
                "name": args.topology_name,
                "num_replicas": args.num_replicas,
                "tensor_parallel_size": args.tensor_parallel_size,
                "data_parallel_size": args.data_parallel_size,
                "devices": args.devices,
                "total_gpu_count": (
                    args.num_replicas
                    * args.tensor_parallel_size
                    * args.data_parallel_size
                ),
            },
            "mixed_lora_batch": args.mixed_lora_batch,
            "mixed_catalog_summary": mixed_catalog_summary,
            "telemetry_dir": str(telemetry_dir),
            "resolved_deploy_config": str(resolved_deploy_config),
            "resolved_config": vars(args),
        }
        write_json(telemetry_dir.parent / "result.json", startup_failure)
        print(telemetry_dir.parent / "result.json")
        raise
    try:
        prewarm_rows = []
        adapter_sources: dict[int, str] = {}
        after_model_init_hbm_all = omni.engine.collective_rpc(
            method="get_cuda_memory_snapshot", stage_ids=[0]
        )
        after_model_init_hbm = _unwrap_single_rpc_result(after_model_init_hbm_all)
        if args.mode == "all_cloud":
            catalog_paths = validated_catalog_paths if args.mixed_lora_batch else []
            if args.mixed_lora_batch and not catalog_paths:
                raise ValueError(
                    "mixed LoRA catalog contains no adapters: "
                    f"{args.mixed_lora_catalog}"
                )
            if args.mixed_lora_batch and args.resident_lora_count > len(catalog_paths):
                raise ValueError(
                    "resident LoRA count exceeds the tensor-content-distinct "
                    f"catalog size: {args.resident_lora_count} > {len(catalog_paths)}"
                )
            for adapter_id in range(1, args.resident_lora_count + 1):
                adapter_path = (
                    catalog_paths[(adapter_id - 1) % len(catalog_paths)]
                    if catalog_paths
                    else args.resident_lora_path
                )
                request = LoRARequest(
                    f"resident_distill_{adapter_id:02d}",
                    adapter_id,
                    str(adapter_path),
                )
                adapter_sources[adapter_id] = str(adapter_path)
                add_results = omni.engine.collective_rpc(
                    method="add_lora",
                    args=(request,),
                    stage_ids=[0],
                )
                pin_results = omni.engine.collective_rpc(
                    method="pin_lora",
                    args=(adapter_id,),
                    stage_ids=[0],
                )
                gpu_slot_results = []
                if adapter_id <= args.resident_gpu_lora_count:
                    gpu_slot_results = omni.engine.collective_rpc(
                        method="preload_lora_to_gpu_slot",
                        args=(adapter_id, adapter_id - 1, args.lora_scale),
                        stage_ids=[0],
                    )
                prewarm_rows.append(
                    {
                        "adapter_id": adapter_id,
                        "add_results": add_results,
                        "pin_results": pin_results,
                        "gpu_slot_results": gpu_slot_results,
                    }
                )
            resident_lora_ids = omni.engine.collective_rpc(
                method="list_loras",
                stage_ids=[0],
            )
            resident_gpu_lora_slots = omni.engine.collective_rpc(
                method="list_gpu_lora_slots",
                stage_ids=[0],
            )
            if args.mixed_lora_batch:
                working_set = args.mixed_lora_working_set or args.resident_lora_count
                if working_set < 2:
                    raise ValueError("mixed LoRA working set must contain two adapters")
                if working_set > args.resident_lora_count:
                    raise ValueError(
                        "mixed LoRA working set exceeds the resident CPU catalog"
                    )
                lora_requests = [
                    LoRARequest(
                        f"resident_distill_{adapter_id:02d}",
                        adapter_id,
                        adapter_sources[adapter_id],
                    )
                    for adapter_id in range(1, args.resident_lora_count + 1)
                ]
        else:
            resident_lora_ids = []
            resident_gpu_lora_slots = []
        after_resident_pool_hbm_all = omni.engine.collective_rpc(
            method="get_cuda_memory_snapshot", stage_ids=[0]
        )
        after_resident_pool_hbm = _unwrap_single_rpc_result(after_resident_pool_hbm_all)
        reset_after_resident_pool_hbm_all = omni.engine.collective_rpc(
            method="get_cuda_memory_snapshot", args=(True,), stage_ids=[0]
        )
        reset_after_resident_pool_hbm = _unwrap_single_rpc_result(
            reset_after_resident_pool_hbm_all
        )
        warmups = [
            _trial(
                omni,
                args,
                trial_index=index,
                lora_requests=lora_requests,
                extra_args=extra_args,
            )
            for index in range(args.warmup_runs)
        ]
        cold_lora_prepare = []
        if args.cold_lora_before_measured:
            cold_lora_prepare = omni.engine.collective_rpc(
                method="preload_lora_to_gpu_slot",
                args=(args.cold_source_lora_int_id, 0, args.lora_scale),
                stage_ids=[0],
            )
        after_warmup_hbm_all = omni.engine.collective_rpc(
            method="get_cuda_memory_snapshot", stage_ids=[0]
        )
        after_warmup_hbm = _unwrap_single_rpc_result(after_warmup_hbm_all)
        reset_before_measured_hbm_all = omni.engine.collective_rpc(
            method="get_cuda_memory_snapshot", args=(True,), stage_ids=[0]
        )
        reset_before_measured_hbm = _unwrap_single_rpc_result(
            reset_before_measured_hbm_all
        )
        measured = [
            _trial(
                omni,
                args,
                trial_index=args.warmup_runs + index,
                lora_requests=lora_requests,
                extra_args=extra_args,
            )
            for index in range(args.measured_runs)
        ]
        post_measurement_snapshot_error = None
        try:
            after_measured_hbm_all = omni.engine.collective_rpc(
                method="get_cuda_memory_snapshot", stage_ids=[0]
            )
            after_measured_hbm = _unwrap_single_rpc_result(after_measured_hbm_all)
        except Exception as exc:
            after_measured_hbm_all = []
            after_measured_hbm = None
            post_measurement_snapshot_error = f"{type(exc).__name__}: {exc}"
    finally:
        omni.close()

    success_rows = [row for row in measured if row["success"]]
    dit_events = _read_jsonl(telemetry_dir / "dit_events.jsonl")
    scheduler_events = _read_jsonl(telemetry_dir / "scheduler_events.jsonl")
    lora_events = _read_jsonl(telemetry_dir / "lora_events.jsonl")
    edge_remote_rpc_summary = _edge_remote_rpc_summary(lora_events)
    lora_batch_mappings = [
        event
        for event in lora_events
        if event.get("event") == "lora_batch_mapping"
    ]
    lora_slot_apply_events = [
        event
        for event in lora_events
        if event.get("event") == "lora_batch_slot_applied"
    ]
    lora_slot_swap_out_events = [
        event
        for event in lora_events
        if event.get("event") == "lora_gpu_slot_swap_out"
    ]
    lora_slot_swap_in_events = [
        event
        for event in lora_events
        if event.get("event") == "lora_gpu_slot_swap_in"
    ]
    lora_cache_add_events = [
        event for event in lora_events if event.get("event") == "lora_cache_add"
    ]
    lora_gpu_preload_events = [
        event
        for event in lora_events
        if event.get("event") == "lora_gpu_slot_preload"
    ]
    lora_swap_in_latency = _event_elapsed_summary(lora_slot_swap_in_events)
    lora_swap_cycle_latency = _swap_cycle_latency_summary(
        lora_slot_swap_out_events,
        lora_slot_swap_in_events,
    )
    lora_cache_add_latency = _event_elapsed_summary(lora_cache_add_events)
    lora_gpu_preload_latency = _event_elapsed_summary(lora_gpu_preload_events)
    scheduler_waves = [
        event
        for event in scheduler_events
        if event.get("event") == "scheduler_wave"
    ]
    scheduler_parallelism = _scheduler_parallelism_summary(scheduler_waves)
    burst_lifecycle = _burst_lifecycle_summary(measured, scheduler_waves)
    actual_batches = [
        event["actual_batch_size"]
        for event in dit_events
        if event.get("event") == "dit_step_start"
    ]
    hbm_peaks = [
        event["hbm"].get("cuda_max_allocated_bytes")
        for event in dit_events
        if event.get("hbm") and event["hbm"].get("cuda_max_allocated_bytes") is not None
    ]
    elapsed_ms = [float(row["elapsed_ms"]) for row in success_rows]
    successful_output_count = sum(int(row["output_count"]) for row in success_rows)
    completed_replica_ids = sorted(
        {
            int(replica_id)
            for row in measured
            for replica_id in row.get("completed_replica_ids", [])
            if replica_id is not None
        }
    )
    requested_lora_ids = sorted(
        {
            adapter_id
            for row in measured
            for adapter_id in row.get("request_lora_ids", [])
            if adapter_id is not None
        }
    )
    mapped_lora_ids = sorted(
        {
            adapter_id
            for event in lora_batch_mappings
            for adapter_id in event.get("unique_adapter_ids", [])
        }
    )
    resident_weight_artifacts = {
        adapter_id: str(
            (Path(adapter_path) / "adapter_model.safetensors").resolve()
        )
        for adapter_id, adapter_path in adapter_sources.items()
    }
    requested_weight_artifacts = sorted(
        {
            resident_weight_artifacts[adapter_id]
            for adapter_id in requested_lora_ids
            if adapter_id in resident_weight_artifacts
        }
    )
    mapped_slot_indices = sorted(
        {
            slot_index
            for event in lora_batch_mappings
            for slot_index in event.get("unique_slot_indices", [])
            if slot_index is not None
        }
    )
    applied_slot_indices = sorted(
        {
            slot_index
            for event in lora_slot_apply_events
            for slot_index in event.get("applied_slot_indices", [])
            if slot_index is not None
        }
    )
    def _worker_identity(event: dict[str, Any]) -> tuple[Any, Any]:
        return event.get("process_id"), event.get("cuda_visible_devices")

    verified_mixed_mapping_events = []
    for event in lora_batch_mappings:
        expected_slots = set(event.get("unique_slot_indices", []))
        if not expected_slots:
            continue
        worker_identity = _worker_identity(event)
        if any(
            _worker_identity(apply_event) == worker_identity
            and set(apply_event.get("applied_slot_indices", [])) == expected_slots
            for apply_event in lora_slot_apply_events
        ):
            verified_mixed_mapping_events.append(event)
    all_requested_loras_mapped = set(requested_lora_ids).issubset(
        set(mapped_lora_ids)
    )
    mixed_lora_activation_verified = (
        not args.mixed_lora_batch
        or (
            len(requested_lora_ids) >= args.minimum_distinct_lora_requests
            and all_requested_loras_mapped
            and bool(verified_mixed_mapping_events)
            and (
                args.num_replicas == 1
                or completed_replica_ids == list(range(args.num_replicas))
            )
        )
    )
    payload = {
        "run_id": args.run_id,
        "mode": args.mode,
        "offload_execution_mode": (
            args.offload_execution_mode if args.mode == "offload_equivalent" else None
        ),
        "experiment_kind": experiment_kind,
        "topology": {
            "name": args.topology_name,
            "num_replicas": args.num_replicas,
            "tensor_parallel_size": args.tensor_parallel_size,
            "data_parallel_size": args.data_parallel_size,
            "devices": args.devices,
            "total_gpu_count": (
                args.num_replicas
                * args.tensor_parallel_size
                * args.data_parallel_size
            ),
        },
        "requested_batch_size": args.batch_size,
        "client_concurrency": request_count,
        "configured_max_batch_size": args.configured_max_batch_size,
        "request_composition": {
            "total_requests_per_wave": request_count,
            "base_only_request_count": args.base_only_request_count,
            "cloud_lora_request_count": (
                request_count - args.base_only_request_count
                if args.mode == "all_cloud"
                else 0
            ),
            "logical_offload_lora_request_count": (
                request_count - args.base_only_request_count
                if args.mode == "offload_equivalent"
                else 0
            ),
            "offload_equivalent_note": (
                "logical offload requests execute without Cloud LoRA residuals "
                "in memory_only mode"
                if args.mode == "offload_equivalent"
                else None
            ),
        },
        "warmup_runs": warmups,
        "measured_runs": measured,
        "all_measured_success": len(success_rows) == args.measured_runs,
        "actual_batch_sizes": actual_batches,
        "actual_batch_reached_target": bool(actual_batches)
        and max(actual_batches) >= args.batch_size,
        "actual_batch_reached_configured_max": bool(actual_batches)
        and max(actual_batches) >= args.configured_max_batch_size,
        "peak_cuda_max_allocated_bytes": (
            after_measured_hbm.get("cuda_max_allocated_bytes")
            if after_measured_hbm is not None
            else max(hbm_peaks, default=None)
        ),
        "all_forward_peak_cuda_max_allocated_bytes": max(hbm_peaks, default=None),
        "after_model_init_hbm": after_model_init_hbm,
        "after_model_init_hbm_by_replica": after_model_init_hbm_all,
        "after_resident_pool_hbm": after_resident_pool_hbm,
        "after_resident_pool_hbm_by_replica": after_resident_pool_hbm_all,
        "reset_after_resident_pool_hbm": reset_after_resident_pool_hbm,
        "reset_after_resident_pool_hbm_by_replica": reset_after_resident_pool_hbm_all,
        "after_warmup_hbm": after_warmup_hbm,
        "after_warmup_hbm_by_replica": after_warmup_hbm_all,
        "reset_before_measured_hbm": reset_before_measured_hbm,
        "reset_before_measured_hbm_by_replica": reset_before_measured_hbm_all,
        "after_measured_hbm": after_measured_hbm,
        "after_measured_hbm_by_replica": after_measured_hbm_all,
        "mean_elapsed_ms": statistics.fmean(elapsed_ms) if elapsed_ms else None,
        "p95_elapsed_ms": percentile(elapsed_ms, 95.0) if elapsed_ms else None,
        "throughput_images_per_s": (
            1000.0 * successful_output_count / sum(elapsed_ms)
            if elapsed_ms
            else None
        ),
        "burst_lifecycle": burst_lifecycle,
        "scheduler_event_count": len(scheduler_events),
        "scheduler_wave_count": len(scheduler_waves),
        "peak_active_requests": max(
            (int(event.get("active_requests", 0)) for event in scheduler_waves),
            default=0,
        ),
        "peak_waiting_requests": max(
            (int(event.get("waiting_requests", 0)) for event in scheduler_waves),
            default=0,
        ),
        "global_peak_active_requests": scheduler_parallelism[
            "global_peak_active_requests"
        ],
        "global_peak_waiting_requests": scheduler_parallelism[
            "global_peak_waiting_requests"
        ],
        "scheduler_parallelism_by_worker": scheduler_parallelism["per_worker"],
        "dit_event_count": len(dit_events),
        "lora_event_count": len(lora_events),
        "instrumentation_errors": (
            [post_measurement_snapshot_error]
            if post_measurement_snapshot_error is not None
            else []
        ),
        "edge_remote_rpc_summary": edge_remote_rpc_summary,
        "planned_remote_rpc_upper_bound": (
            planned_remote_rpc_upper_bound
            if args.mode == "offload_equivalent"
            and args.offload_execution_mode == "remote"
            else 0
        ),
        "planned_remote_adapter_groups_per_wave": (
            planned_remote_adapter_groups_per_wave
            if args.mode == "offload_equivalent"
            and args.offload_execution_mode == "remote"
            else None
        ),
        "planned_remote_rpcs_per_denoise_wave": (
            planned_remote_rpcs_per_denoise_wave
            if args.mode == "offload_equivalent"
            and args.offload_execution_mode == "remote"
            else 0
        ),
        "planned_remote_rpcs_per_batched_request_group": (
            planned_remote_rpcs_per_batched_request_group
            if args.mode == "offload_equivalent"
            and args.offload_execution_mode == "remote"
            else 0
        ),
        "resident_lora_count": args.resident_lora_count,
        "resident_lora_ids": resident_lora_ids,
        "resident_gpu_lora_count": args.resident_gpu_lora_count,
        "resident_gpu_lora_slots": resident_gpu_lora_slots,
        "resident_lora_prewarm": prewarm_rows,
        "cold_lora_prepare": cold_lora_prepare,
        "resident_lora_sources": adapter_sources,
        "resident_lora_weight_artifacts": resident_weight_artifacts,
        "mixed_lora_batch": args.mixed_lora_batch,
        "mixed_lora_requested_adapter_ids": requested_lora_ids,
        "mixed_lora_mapped_adapter_ids": mapped_lora_ids,
        "mixed_lora_requested_weight_artifacts": requested_weight_artifacts,
        "mixed_lora_distinct_weight_artifact_count": len(
            requested_weight_artifacts
        ),
        "mixed_lora_mapped_slot_indices": mapped_slot_indices,
        "mixed_lora_applied_slot_indices": applied_slot_indices,
        "mixed_lora_mapping_event_count": len(lora_batch_mappings),
        "mixed_lora_slot_apply_event_count": len(lora_slot_apply_events),
        "mixed_lora_gpu_slot_swap_out_count": len(lora_slot_swap_out_events),
        "mixed_lora_gpu_slot_swap_in_count": len(lora_slot_swap_in_events),
        "mixed_lora_gpu_slot_swap_in_latency": lora_swap_in_latency,
        "mixed_lora_gpu_slot_swap_cycle_latency": lora_swap_cycle_latency,
        "mixed_lora_cache_add_latency": lora_cache_add_latency,
        "mixed_lora_gpu_preload_latency": lora_gpu_preload_latency,
        "mixed_lora_gpu_slot_swap_verified": (
            len(lora_slot_swap_out_events) > 0
            and len(lora_slot_swap_in_events) > 0
        ),
        "mixed_lora_requested_distinct_count": len(requested_lora_ids),
        "minimum_distinct_lora_requests": args.minimum_distinct_lora_requests,
        "mixed_lora_verified_wave_count": len(verified_mixed_mapping_events),
        "mixed_lora_all_requested_ids_mapped": all_requested_loras_mapped,
        "mixed_lora_activation_verified": mixed_lora_activation_verified,
        "completed_replica_ids": completed_replica_ids,
        "all_replicas_completed_requests": (
            completed_replica_ids == list(range(args.num_replicas))
        ),
        "mixed_catalog_summary": mixed_catalog_summary,
        "telemetry_dir": str(telemetry_dir),
        "resolved_deploy_config": str(resolved_deploy_config),
        "resolved_config": vars(args),
    }
    if args.mixed_lora_batch and not mixed_lora_activation_verified:
        payload["all_measured_success"] = False
        payload["mixed_lora_validation_error"] = (
            "no scheduler wave both mapped every requested LoRA ID and consumed "
            "the same GPU slots in local LoRA residual matmuls"
        )
    if args.require_gpu_slot_swap and not payload["mixed_lora_gpu_slot_swap_verified"]:
        payload["all_measured_success"] = False
        payload["mixed_lora_validation_error"] = (
            "expected GPU-slot swap-in/out events were not observed"
        )
    if payload["instrumentation_errors"]:
        payload["all_measured_success"] = False
    output_path = telemetry_dir.parent / "result.json"
    write_json(output_path, payload)
    print(output_path)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
