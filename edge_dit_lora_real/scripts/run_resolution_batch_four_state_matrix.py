#!/usr/bin/env python3
"""Run real resolution/batch curves for Base, Warm, Cold, and Edge-remote LoRA.

This host-side orchestrator launches one fresh vLLM-Omni engine per matrix cell
inside the formal Docker/Conda environment, samples host GPU metrics, records a
status TSV, and skips larger batches after a real CUDA OOM for the same
(state,resolution) pair.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
OOM_RE = re.compile(r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError", re.I)


def parse_resolution(value: str) -> tuple[int, int, str]:
    raw = value.strip().lower().replace("*", "x")
    if "x" in raw:
        left, right = raw.split("x", 1)
        width, height = int(left), int(right)
    else:
        width = height = int(raw)
    return width, height, f"{width}x{height}"


def parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_strs(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def docker_available() -> bool:
    return subprocess.run(
        ["sg", "docker", "-c", "docker info >/dev/null 2>&1"],
        cwd=ROOT,
        shell=False,
    ).returncode == 0


def result_path(run_id: str, mode_dir: str, request_count: int, batch: int) -> Path:
    return (
        ROOT
        / "results"
        / "raw"
        / "c_peak"
        / run_id
        / mode_dir
        / f"client_{request_count}_batch_{batch}"
        / "result.json"
    )


def read_result(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def is_cuda_oom(log_path: Path, result: dict[str, Any] | None) -> bool:
    if result:
        text = json.dumps(result, ensure_ascii=False)
        if OOM_RE.search(text):
            return True
    if log_path.is_file():
        try:
            return bool(OOM_RE.search(log_path.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            return False
    return False


def mode_dir_for_state(state: str) -> str:
    return "offload_equivalent" if state == "edge_remote" else "all_cloud"


def build_gate_args(args: argparse.Namespace, state: str, width: int, height: int, batch: int, run_id: str) -> list[str]:
    base = [
        "python", "scripts/run_real_batch_gate.py",
        "--batch-size", str(batch),
        "--client-concurrency", str(batch),
        "--configured-max-batch-size", str(batch),
        "--warmup-runs", str(args.warmup_runs),
        "--measured-runs", str(args.measured_runs),
        "--model", args.model_path,
        "--deploy-config", args.deploy_config,
        "--height", str(height),
        "--width", str(width),
        "--num-inference-steps", str(args.num_inference_steps),
        "--guidance-scale", "0.0",
        "--devices", str(args.gpu),
        "--run-id", run_id,
    ]
    if state == "base":
        return base + ["--mode", "all_cloud", "--base-only-request-count", str(batch)]
    if state == "warm":
        return base + [
            "--mode", "all_cloud",
            "--base-only-request-count", "0",
            "--resident-lora-count", "1",
            "--resident-gpu-lora-count", "1",
            "--resident-lora-path", args.warm_lora_path,
            "--lora-path", args.warm_lora_path,
        ]
    if state == "cold":
        cold_batch = max(1, min(batch, args.cold_working_set))
        # Keep requested batch unchanged; only the working set and GPU slots define
        # cold swap behavior. This preserves user-visible B while forcing real swaps.
        cmd = base + [
            "--mode", "all_cloud",
            "--base-only-request-count", "0",
            "--warmup-runs", "0",
            "--resident-lora-count", str(max(args.cold_resident_loras, args.cold_working_set * 2)),
            "--resident-gpu-lora-count", str(args.cold_gpu_loras),
            "--mixed-lora-batch",
            "--mixed-lora-working-set", str(args.cold_working_set),
            "--mixed-lora-catalog", args.cold_catalog,
            "--lora-adapter-offset", str(args.cold_working_set),
            "--minimum-distinct-lora-requests", "1" if batch == 1 else str(min(cold_batch, batch)),
            "--lora-wave-count", str(args.cold_wave_count),
            "--require-gpu-slot-swap",
        ]
        return cmd
    if state == "edge_remote":
        cmd = base + [
            "--mode", "offload_equivalent",
            "--offload-execution-mode", "remote",
            "--base-only-request-count", "0",
            "--edge-host", args.edge_host,
            "--edge-port", str(args.edge_port),
            "--edge-timeout-s", str(args.edge_timeout_s),
            "--edge-adapter-id", args.edge_adapter_id,
            "--max-planned-remote-rpcs", str(args.max_planned_remote_rpcs),
        ]
        if args.edge_target_modules:
            cmd += ["--edge-target-modules", *parse_csv_strs(args.edge_target_modules)]
        if args.allow_large_remote_rpc_plan or not args.edge_target_modules:
            cmd.append("--allow-large-remote-rpc-plan")
        return cmd
    raise ValueError(f"unknown state: {state}")


def write_launch(path: Path, cmd: list[str], gpu: int) -> None:
    quoted = " ".join(subprocess.list2cmdline([part]) for part in cmd)
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -u -o pipefail\n"
        "mount -o remount,size=1g /dev/shm 2>/dev/null || true\n"
        f"export CUDA_VISIBLE_DEVICES={gpu}\n"
        "export VLLM_OMNI_EXPERIMENT_FLOPS=1\n"
        f"{quoted}\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def append_status(path: Path, row: dict[str, Any]) -> None:
    exists = path.is_file()
    fieldnames = [
        "ts", "run_id", "state", "resolution", "width", "height", "batch",
        "status", "exit_code", "result_path", "metrics_path", "log_path", "reason",
    ]
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def launch_cell(args: argparse.Namespace, state: str, width: int, height: int, res_label: str, batch: int) -> tuple[str, bool]:
    run_id = f"{args.prefix}_{state}_{res_label}_b{batch}"
    mode_dir = mode_dir_for_state(state)
    output = result_path(run_id, mode_dir, batch, batch)
    metrics_path = output.parent / "gpu_metrics_host.jsonl"
    log_path = ROOT / "results" / "raw" / f"{args.prefix}_logs" / f"{run_id}.log"
    launch_path = ROOT / "results" / "raw" / f"{args.prefix}_launches" / f"{run_id}.sh"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    launch_path.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and not args.force:
        result = read_result(output)
        ok = bool(result and result.get("all_measured_success"))
        status = "existing_ok" if ok else "existing_failed"
        print(f"[{now()}] SKIP {run_id} status={status}", flush=True)
        return status, is_cuda_oom(log_path, result)

    cmd = build_gate_args(args, state, width, height, batch, run_id)
    write_launch(launch_path, cmd, args.gpu)
    print(
        f"[{now()}] RUN state={state} res={res_label} B={batch} run_id={run_id}",
        flush=True,
    )
    sampler_cmd = [
        args.host_python,
        "scripts/sample_gpu_metrics.py",
        "--device", str(args.gpu),
        "--output", str(metrics_path.relative_to(ROOT)),
        "--interval-ms", str(args.gpu_sample_interval_ms),
    ]
    sampler = subprocess.Popen(
        sampler_cmd,
        cwd=ROOT,
        stdout=(log_path.with_suffix(log_path.suffix + ".sampler")).open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        text=True,
    )
    docker_cmd = (
        "docker exec vllm-adapter bash -lc "
        + subprocess.list2cmdline([
            "source /root/miniconda3/etc/profile.d/conda.sh && "
            "conda activate vllm-env && cd /workspace/edge_dit_lora_real && "
            f"bash {launch_path.relative_to(ROOT)}"
        ])
    )
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_fh:
        log_fh.write("command=" + docker_cmd + "\n")
        log_fh.flush()
        proc = subprocess.Popen(
            ["sg", "docker", "-c", docker_cmd],
            cwd=ROOT,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        last_report = 0.0
        while proc.poll() is None:
            elapsed = time.time() - started
            if elapsed - last_report >= args.progress_interval_s:
                print(
                    f"[{now()}] RUNNING state={state} res={res_label} B={batch} elapsed={elapsed:.0f}s",
                    flush=True,
                )
                last_report = elapsed
            time.sleep(2)
        code = int(proc.returncode or 0)
    try:
        sampler.send_signal(signal.SIGTERM)
        sampler.wait(timeout=5)
    except Exception:
        sampler.kill()
        sampler.wait(timeout=5)
    result = read_result(output)
    success = bool(result and result.get("all_measured_success"))
    oom = is_cuda_oom(log_path, result)
    if success:
        status = "ok"
        reason = ""
    elif oom:
        status = "cuda_oom"
        reason = "CUDA OOM observed; larger B for this state/resolution will be skipped"
    else:
        status = "failed"
        reason = "non-OOM failure; inspect log"
    print(
        f"[{now()}] DONE state={state} res={res_label} B={batch} status={status} exit={code} result={output.relative_to(ROOT)}",
        flush=True,
    )
    append_status(
        ROOT / "results" / "raw" / f"{args.prefix}_command_status.tsv",
        {
            "ts": now(),
            "run_id": run_id,
            "state": state,
            "resolution": res_label,
            "width": width,
            "height": height,
            "batch": batch,
            "status": status,
            "exit_code": code,
            "result_path": str(output.relative_to(ROOT)),
            "metrics_path": str(metrics_path.relative_to(ROOT)),
            "log_path": str(log_path.relative_to(ROOT)),
            "reason": reason,
        },
    )
    return status, oom


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resolutions", default="512x512,1014x1024,64x64,128x128")
    parser.add_argument("--batches", default="1,2,4,6,8,10,12,14,16,18,20")
    parser.add_argument("--states", default="base,warm,cold,edge_remote")
    parser.add_argument("--host-python", default="../.venv/bin/python")
    parser.add_argument("--model-path", default="/data/models/Tongyi-MAI--Z-Image-Turbo")
    parser.add_argument("--deploy-config", default="configs/cloud/z_image_cloud_clean.yaml")
    parser.add_argument("--warm-lora-path", default="adapters/derived/zimage_distill_patch_vllm")
    parser.add_argument("--cold-catalog", default="adapters/derived/edge_replay_cloud_catalog")
    parser.add_argument("--cold-resident-loras", type=int, default=4)
    parser.add_argument("--cold-gpu-loras", type=int, default=2)
    parser.add_argument("--cold-working-set", type=int, default=2)
    parser.add_argument("--cold-wave-count", type=int, default=2)
    parser.add_argument(
        "--edge-host",
        default="172.17.0.1",
        help=(
            "Docker-visible endpoint of the Cloud-host SSH tunnel. The tunnel "
            "must forward the internal Edge SSH endpoint "
            "test@10.204.109.116:80 to Edge localhost:9263."
        ),
    )
    parser.add_argument("--edge-port", type=int, default=19263)
    parser.add_argument("--edge-adapter-id", default="zimage_distill_patch_copy_0")
    parser.add_argument("--edge-timeout-s", type=float, default=120.0)
    parser.add_argument("--edge-target-modules", default=None)
    parser.add_argument("--max-planned-remote-rpcs", type=int, default=4096)
    parser.add_argument("--allow-large-remote-rpc-plan", action="store_true")
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=1)
    parser.add_argument("--gpu-sample-interval-ms", type=int, default=100)
    parser.add_argument("--progress-interval-s", type=float, default=30.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not Path(args.host_python).is_absolute():
        host_python = ROOT / args.host_python
        args.host_python = str(host_python)
    if not Path(args.host_python).is_file():
        raise SystemExit(f"host python not found: {args.host_python}")
    if not docker_available():
        raise SystemExit("Docker group access is required; run through newgrp docker")
    resolutions = [parse_resolution(item) for item in parse_csv_strs(args.resolutions)]
    batches = parse_csv_ints(args.batches)
    states = parse_csv_strs(args.states)
    print(
        f"[{now()}] matrix_start prefix={args.prefix} states={states} resolutions={[r[2] for r in resolutions]} batches={batches}",
        flush=True,
    )
    for state in states:
        for width, height, res_label in resolutions:
            skip_larger = False
            for batch in batches:
                if skip_larger:
                    print(
                        f"[{now()}] SKIP state={state} res={res_label} B={batch} reason=prior_cuda_oom",
                        flush=True,
                    )
                    append_status(
                        ROOT / "results" / "raw" / f"{args.prefix}_command_status.tsv",
                        {
                            "ts": now(), "run_id": f"{args.prefix}_{state}_{res_label}_b{batch}",
                            "state": state, "resolution": res_label, "width": width, "height": height,
                            "batch": batch, "status": "skipped_after_oom", "reason": "prior_cuda_oom",
                        },
                    )
                    continue
                status, oom = launch_cell(args, state, width, height, res_label, batch)
                if oom:
                    skip_larger = True
                elif status == "failed":
                    print(
                        f"[{now()}] WARN non-OOM failure retained for {state}/{res_label}/B={batch}; continuing next cell",
                        flush=True,
                    )
    print(f"[{now()}] matrix_done prefix={args.prefix}", flush=True)


if __name__ == "__main__":
    main()
