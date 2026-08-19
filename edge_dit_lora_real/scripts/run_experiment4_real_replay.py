#!/usr/bin/env python3
"""Run real cloud and cloud-edge replay experiments."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from experiment_common import (
    CONFIGS_ROOT,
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


DISTILL_POOL = [
    "zimage_distill_patch",
    "synth_distill_patch_00",
    "synth_distill_patch_01",
    "synth_distill_patch_02",
    "synth_distill_patch_03",
    "synth_distill_patch_04",
    "synth_distill_patch_05",
    "synth_distill_patch_06",
]


def _build_trace_rows(source_trace: Path, request_count: int) -> list[dict]:
    payload = read_json(source_trace)
    rows = []
    remap = {}
    next_idx = 0
    for row in payload["rows"][:request_count]:
        lora_id = int(row["lora_id"])
        if lora_id not in remap:
            remap[lora_id] = DISTILL_POOL[next_idx]
            next_idx += 1
        rows.append(
            {
                "request_id": int(row["request_id"]),
                "edge_adapter_id": remap[lora_id],
                "prompt": f"a detailed studio portrait variant {remap[lora_id]}",
                "height": 1024,
                "width": 1024,
                "num_inference_steps": 9,
                "seed": 1000 + int(row["request_id"]),
            }
        )
    return rows


def _metric_lookup(metrics: object, key: str, default: float = 0.0) -> float:
    if not isinstance(metrics, dict):
        return default
    value = metrics.get(key, default)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for nested_key in ("mean_ms", "total_ms", "elapsed_ms", "value"):
            nested = value.get(nested_key)
            if isinstance(nested, (int, float)):
                return float(nested)
    return default


def _transport_summary(meta: dict[str, object] | None) -> dict[str, object]:
    base = {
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
    if meta:
        base.update(meta)
    return base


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
    ap.add_argument(
        "--deploy-config",
        type=Path,
        default=CONFIGS_ROOT / "cloud" / "z_image_cloud_clean.yaml",
    )
    ap.add_argument(
        "--pure-cloud-lora-root",
        type=Path,
        default=DERIVED_ADAPTER_ROOT / "edge_replay_cloud_catalog",
    )
    ap.add_argument(
        "--placeholder-lora",
        type=Path,
        default=DERIVED_ADAPTER_ROOT / "zimage_distill_patch_edge_placeholder",
    )
    ap.add_argument(
        "--source-trace",
        type=Path,
        default=RAW_ROOT
        / "exp1"
        / "20260809T120336Z"
        / "ws8_alpha1.2_lambda0.02"
        / "pure_cloud_gpu_resident_cache1.json",
    )
    ap.add_argument("--request-counts", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--edge-host", default="100.119.106.3")
    ap.add_argument("--edge-port", type=int, default=9260)
    ap.add_argument(
        "--edge-timeout-s",
        type=float,
        default=60.0,
        help="Per-request edge socket timeout for activation transfer and response.",
    )
    ap.add_argument("--guidance-scale", type=float, default=0.0)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["pure_cloud", "cloud_edge"],
        choices=["pure_cloud", "cloud_edge"],
    )
    args = ap.parse_args()

    ensure_layout()
    from safetensors.torch import load_file
    from vllm.lora.request import LoRARequest
    from vllm_omni import Omni
    from vllm_omni.diffusion.lora.edge_dit_lora_metadata import (
        materialize_edge_dit_lora_runtime_metadata,
    )
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    repo_root = Path(__file__).resolve().parents[2]
    worker_script = repo_root / "edge_dit_lora_real.bak" / "scripts" / "edge_dit_lora_worker.py"
    lora_lib_dir = repo_root / "vllm-omni" / "vllm_omni" / "diffusion" / "lora"
    worker_proc = subprocess.Popen(
        [
            sys.executable,
            str(worker_script),
            "--host",
            args.edge_host,
            "--port",
            str(args.edge_port),
            "--adapters-root",
            str(DERIVED_ADAPTER_ROOT / "edge_replay_cloud_catalog"),
            "--device",
            "cuda",
            "--lora-lib-dir",
            str(lora_lib_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if worker_proc.stdout is None:
        raise RuntimeError("failed to start worker stdout pipe")
    ready = False
    boot_lines = []
    t_end = time.time() + 60
    while time.time() < t_end:
        line = worker_proc.stdout.readline()
        if not line:
            if worker_proc.poll() is not None:
                break
            continue
        boot_lines.append(line.rstrip())
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "ready":
            ready = True
            break
    if not ready:
        worker_proc.terminate()
        raise RuntimeError(f"edge worker not ready: {boot_lines[-5:]}")

    placeholder_state = load_file(str(args.placeholder_lora / "adapter_model.safetensors"))
    target_modules = sorted(
        {
            "transformer." + key.rsplit(".lora_", 1)[0]
            for key in placeholder_state
            if ".lora_" in key
        }
    )

    omni = Omni(model=args.model, deploy_config=str(args.deploy_config))
    try:
        reset_edge_dit_lora_runtime_state()
        warmup = OmniDiffusionSamplingParams(
            height=1024,
            width=1024,
            num_inference_steps=9,
            guidance_scale=args.guidance_scale,
            seed=42,
            num_outputs_per_prompt=1,
        )
        omni.generate({"prompt": "base warmup"}, warmup)

        replay_payload: dict[str, dict[str, object]] = {}
        for request_count in args.request_counts:
            trace_rows = _build_trace_rows(args.source_trace, request_count)
            mode_rows: dict[str, dict[str, object]] = {}
            for mode in args.modes:
                rows = []
                total_t0 = time.perf_counter()
                mode_error = None
                mode_success = True
                total_cloud_busy_ms = 0.0
                total_edge_busy_ms = 0.0
                request_transport_rows = []
                provider_meta_log_all = []
                runtime_snapshots = []
                for idx, row in enumerate(trace_rows, start=1):
                    edge_adapter_id = row["edge_adapter_id"]
                    if mode == "pure_cloud":
                        lora_path = args.pure_cloud_lora_root / edge_adapter_id
                        extra_args = {}
                        lora_name = edge_adapter_id
                        lora_int_id = idx
                    else:
                        lora_path = args.placeholder_lora
                        metadata = materialize_edge_dit_lora_runtime_metadata(
                            {
                                f"req{idx}": {
                                    "modules": target_modules,
                                    "placement": "edge_remote",
                                    "wire_precision": "fp16",
                                    "edge_worker_host": args.edge_host,
                                    "edge_worker_port": args.edge_port,
                                    "adapter_id": edge_adapter_id,
                                    "scale": 1.0,
                                    "fail_closed": True,
                                    "timeout_s": args.edge_timeout_s,
                                }
                            }
                        )
                        extra_args = {"edge_dit_lora_metadata": metadata}
                        lora_name = "edge_placeholder"
                        lora_int_id = 1
                    sampling = OmniDiffusionSamplingParams(
                        height=row["height"],
                        width=row["width"],
                        num_inference_steps=row["num_inference_steps"],
                        guidance_scale=args.guidance_scale,
                        seed=row["seed"],
                        num_outputs_per_prompt=1,
                        lora_request=LoRARequest(
                            lora_name=lora_name,
                            lora_int_id=lora_int_id,
                            lora_path=str(lora_path),
                        ),
                        lora_scale=1.0,
                        extra_args=extra_args,
                    )
                    t0 = time.perf_counter()
                    try:
                        outputs = omni.generate({"prompt": row["prompt"]}, sampling)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        metrics = getattr(outputs[0], "metrics", None) if outputs else None
                        metrics_payload = (
                            json.loads(json.dumps(metrics, default=lambda obj: getattr(obj, "__dict__", str(obj))))
                            if metrics is not None
                            else {}
                        )
                        cloud_busy_ms = _metric_lookup(metrics_payload, "cloud_busy_time_ms", elapsed_ms)
                        edge_busy_ms = _metric_lookup(metrics_payload, "edge_busy_time_ms", 0.0)
                        total_cloud_busy_ms += cloud_busy_ms
                        total_edge_busy_ms += edge_busy_ms
                        provider_meta_log = consume_provider_meta_log()
                        runtime_state = edge_dit_lora_runtime_state()
                        provider_meta_log_all.extend(provider_meta_log)
                        runtime_snapshots.append(
                            {
                                "seq_idx": idx,
                                "request_id": row["request_id"],
                                "calls": runtime_state.call_counts.get("calls", 0),
                                "module_calls": dict(runtime_state.call_counts.get("module_calls", {})),
                                "last_provider_meta": runtime_state.last_provider_meta,
                            }
                        )
                        transport_payload = _transport_summary(runtime_state.last_provider_meta)
                        transport_payload["provider_meta_log"] = provider_meta_log
                        request_transport_rows.append(
                            {
                                "seq_idx": idx,
                                "request_id": row["request_id"],
                                "edge_adapter_id": edge_adapter_id,
                                "mode": mode,
                                **transport_payload,
                            }
                        )
                        rows.append(
                            {
                                "seq_idx": idx,
                                "request_id": row["request_id"],
                                "edge_adapter_id": edge_adapter_id,
                                "cloud_lora_path": str(lora_path),
                                "elapsed_ms": elapsed_ms,
                                "cloud_busy_ms": cloud_busy_ms,
                                "edge_busy_ms": edge_busy_ms,
                                "success": True,
                                "metrics": metrics_payload,
                                "provider_transport": transport_payload,
                            }
                        )
                    except Exception as exc:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        mode_success = False
                        mode_error = {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                            "failed_seq_idx": idx,
                            "failed_request_id": row["request_id"],
                        }
                        rows.append(
                            {
                                "seq_idx": idx,
                                "request_id": row["request_id"],
                                "edge_adapter_id": edge_adapter_id,
                                "cloud_lora_path": str(lora_path),
                                "elapsed_ms": elapsed_ms,
                                "success": False,
                                "error": mode_error,
                            }
                        )
                        break
                total_elapsed_ms = (time.perf_counter() - total_t0) * 1000.0
                success_rows = [r for r in rows if r.get("success")]
                mode_rows[mode] = {
                    "rows": rows,
                    "success": mode_success,
                    "error": mode_error,
                    "completed_requests": len(success_rows),
                    "attempted_requests": len(rows),
                    "failed_requests": len(rows) - len(success_rows),
                    "total_elapsed_ms": total_elapsed_ms,
                    "cloud_busy_time_ms": total_cloud_busy_ms,
                    "edge_busy_time_ms": total_edge_busy_ms,
                    "mean_request_ms": statistics.fmean(float(r["elapsed_ms"]) for r in success_rows)
                    if success_rows
                    else None,
                    "success_rate": len(success_rows) / len(rows) if rows else 0.0,
                    "request_transport_rows": request_transport_rows,
                    "provider_meta_log": provider_meta_log_all,
                    "runtime_state_snapshots": runtime_snapshots,
                }
            replay_payload[str(request_count)] = mode_rows

        run_id = utc_timestamp()
        payload = {
            "run_id": run_id,
            "source_trace": str(args.source_trace),
            "request_counts": args.request_counts,
            "edge_host": args.edge_host,
            "edge_port": args.edge_port,
            "edge_timeout_s": args.edge_timeout_s,
            "target_module_count": len(target_modules),
            "replays": replay_payload,
        }
        raw_path = RAW_ROOT / "exp4" / run_id / "real_replay.json"
        processed_path = PROCESSED_ROOT / "experiment4_real_replay.json"
        write_json(raw_path, payload)
        write_json(processed_path, payload)
        print(processed_path)
    finally:
        omni.close()


if __name__ == "__main__":
    main()
