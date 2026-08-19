#!/usr/bin/env python3
"""Measure adapter residency and, when requested, the full cloud pipeline."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time

import torch
from safetensors.torch import load_file

from common import OUTPUT_ROOT, ensure_layout, load_inventory, write_json


class _PowerSampler:
    def __init__(self, device_index: int, interval_s: float = 0.2) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_PowerSampler":
        started = time.perf_counter()

        def sample() -> None:
            while not self._stop.is_set():
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_index}",
                        "--query-gpu=power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                try:
                    watts = float(result.stdout.strip().splitlines()[0])
                except (IndexError, ValueError):
                    watts = 0.0
                self.samples.append(
                    {"elapsed_s": time.perf_counter() - started, "power_w": watts}
                )
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def energy_j(self) -> float:
        return sum(
            (left["power_w"] + right["power_w"])
            / 2
            * (right["elapsed_s"] - left["elapsed_s"])
            for left, right in zip(self.samples, self.samples[1:])
        )


def _snapshot(device: str) -> dict[str, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def _measure_adapter(path: str, device: str) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    before = _snapshot(device)
    started = time.perf_counter()
    state = load_file(path, device="cpu")
    file_to_cpu_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    resident = {key: tensor.to(device) for key, tensor in state.items()}
    torch.cuda.synchronize(device)
    cpu_to_gpu_ms = (time.perf_counter() - started) * 1000.0
    after = _snapshot(device)
    del resident
    del state
    torch.cuda.empty_cache()
    return {
        "path": path,
        "before": before,
        "after": after,
        "measured_resident_bytes": after["allocated_bytes"] - before["allocated_bytes"],
        "reserved_delta_bytes": after["reserved_bytes"] - before["reserved_bytes"],
        "free_delta_bytes": before["free_bytes"] - after["free_bytes"],
        "file_to_cpu_ms": file_to_cpu_ms,
        "cpu_to_gpu_ms": cpu_to_gpu_ms,
        "source": "measured",
    }


def _measure_base(args: argparse.Namespace) -> dict:
    from diffusers import DiffusionPipeline

    device = args.device
    before = _snapshot(device)
    started = time.perf_counter()
    pipe = DiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    )
    pipe.to(device)
    torch.cuda.synchronize(device)
    load_ms = (time.perf_counter() - started) * 1000.0
    after_load = _snapshot(device)
    resolutions = {}
    pipe.set_progress_bar_config(disable=True)
    device_index = int(device.rsplit(":", 1)[-1])
    for resolution in args.resolutions:
        batch_results = {}
        stop_higher_batches = False
        for batch_size in args.batches:
            if stop_higher_batches:
                batch_results[str(batch_size)] = {
                    "status": "not_run_after_oom_boundary",
                    "source": "blocked",
                }
                continue
            prompt = [args.prompt] * batch_size if batch_size > 1 else args.prompt
            try:
                for warmup_index in range(args.warmup_runs):
                    pipe(
                        prompt=prompt,
                        height=resolution,
                        width=resolution,
                        num_inference_steps=args.steps,
                        guidance_scale=0.0,
                        generator=torch.Generator(device=device).manual_seed(
                            42 + warmup_index
                        ),
                    )
                samples = []
                for sample_index in range(args.timed_runs):
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    with _PowerSampler(device_index) as power_sampler:
                        pipe(
                            prompt=prompt,
                            height=resolution,
                            width=resolution,
                            num_inference_steps=args.steps,
                            guidance_scale=0.0,
                            generator=torch.Generator(device=device).manual_seed(
                                100 + sample_index
                            ),
                        )
                    torch.cuda.synchronize(device)
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    peak = _snapshot(device)
                    peak["max_allocated_bytes"] = int(
                        torch.cuda.max_memory_allocated(device)
                    )
                    peak["max_reserved_bytes"] = int(
                        torch.cuda.max_memory_reserved(device)
                    )
                    samples.append(
                        {
                            "elapsed_ms": elapsed_ms,
                            "activation_reserve_allocated_bytes": max(
                                0,
                                peak["max_allocated_bytes"]
                                - after_load["allocated_bytes"],
                            ),
                            "activation_reserve_reserved_bytes": max(
                                0,
                                peak["max_reserved_bytes"]
                                - after_load["reserved_bytes"],
                            ),
                            "power_samples": power_sampler.samples,
                            "energy_j": power_sampler.energy_j(),
                            "peak": peak,
                        }
                    )
                median_sample = sorted(
                    samples, key=lambda sample: sample["elapsed_ms"]
                )[len(samples) // 2]
                batch_results[str(batch_size)] = {
                    **median_sample,
                    "status": "measured_success",
                    "batch_size": batch_size,
                    "elapsed_ms_median": statistics.median(
                        sample["elapsed_ms"] for sample in samples
                    ),
                    "energy_j_median": statistics.median(
                        sample["energy_j"] for sample in samples
                    ),
                    "timed_samples": samples,
                    "warmup_runs": args.warmup_runs,
                    "timed_runs": args.timed_runs,
                    "source": "measured",
                }
            except torch.OutOfMemoryError as error:
                batch_results[str(batch_size)] = {
                    "status": "oom",
                    "batch_size": batch_size,
                    "error_type": type(error).__name__,
                    "source": "measured",
                }
                stop_higher_batches = True
                torch.cuda.empty_cache()
        batch_one = batch_results.get("1", {})
        resolutions[str(resolution)] = {
            **batch_one,
            "batch_results": batch_results,
        }
    pipe = None
    torch.cuda.empty_cache()
    return {
        "model": args.model,
        "device": device,
        "pipeline_load_and_move_ms": load_ms,
        "before": before,
        "after_load": after_load,
        "base_runtime_allocated_bytes": after_load["allocated_bytes"]
        - before["allocated_bytes"],
        "base_runtime_reserved_bytes": after_load["reserved_bytes"]
        - before["reserved_bytes"],
        "resolutions": resolutions,
        "source": "measured",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default="/data/models/Tongyi-MAI--Z-Image-Turbo")
    parser.add_argument("--measure-base", action="store_true")
    parser.add_argument("--prompt", default="a detailed studio portrait")
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[512, 768, 1024])
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=3)
    parser.add_argument("--single-adapter", type=str)
    args = parser.parse_args()
    ensure_layout()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for memory calibration")
    if args.single_adapter:
        print(json.dumps(_measure_adapter(args.single_adapter, args.device)))
        return
    entries = []
    for entry in load_inventory():
        samples = []
        for _ in range(args.repetitions):
            command = [
                sys.executable,
                __file__,
                "--device",
                args.device,
                "--single-adapter",
                entry["payload_path"],
            ]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            samples.append(json.loads(result.stdout.strip().splitlines()[-1]))
        entries.append(
            {
                "path": entry["payload_path"],
                "samples": samples,
                "measured_resident_bytes": int(
                    statistics.median(
                        sample["measured_resident_bytes"] for sample in samples
                    )
                ),
                "reserved_delta_bytes": int(
                    statistics.median(
                        sample["reserved_delta_bytes"] for sample in samples
                    )
                ),
                "free_delta_bytes": int(
                    statistics.median(
                        sample["free_delta_bytes"] for sample in samples
                    )
                ),
                "file_to_cpu_ms": statistics.median(
                    sample["file_to_cpu_ms"] for sample in samples
                ),
                "cpu_to_gpu_ms": statistics.median(
                    sample["cpu_to_gpu_ms"] for sample in samples
                ),
                "independent_process_count": args.repetitions,
                "source": "measured",
            }
        )
    payload = {"adapter_measurements": entries, "source": "measured"}
    if args.measure_base:
        payload["base_pipeline"] = _measure_base(args)
    write_json(OUTPUT_ROOT / "memory_measurements.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
