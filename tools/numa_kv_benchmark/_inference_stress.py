#!/usr/bin/env python3
"""
Experiment E: Concurrent KV Restore + GPU Inference Stress

Simulates production multi-model deployment:
  - Background GPU kernel (GEMM loop) emulates ongoing inference
  - Restore workers trigger KV restore storms via pageable->staging->GPU path
  - Measures inference kernel P99 degradation under restore load

Key metric: inference kernel latency P50/P99 with vs without restore,
            local NUMA vs remote NUMA restore.
"""
import argparse
import ctypes
import os
import statistics
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import torch


def _load_cudart():
    for name in ("libcudart.so.12", "libcudart.so.1", "libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("Cannot find libcudart")


def _alloc_buf(size: int, node: int) -> int:
    libnuma = ctypes.CDLL("libnuma.so.1")
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((size + pagesize - 1) // pagesize) * pagesize
    ptr = libnuma.numa_alloc_onnode(alloc_size, node)
    if not ptr:
        raise MemoryError("numa_alloc_onnode failed")
    return ptr


def _parse_cpulist(raw: str) -> List[int]:
    cpus = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _get_node_cpus() -> Dict[int, List[int]]:
    """Read CPU lists per NUMA node from sysfs."""
    nodes: Dict[int, List[int]] = {}
    node_dir = "/sys/devices/system/node"
    if not os.path.isdir(node_dir):
        return nodes
    for entry in sorted(os.listdir(node_dir)):
        if not entry.startswith("node"):
            continue
        node_id = int(entry[4:])
        cpulist_path = os.path.join(node_dir, entry, "cpulist")
        try:
            with open(cpulist_path) as f:
                nodes[node_id] = _parse_cpulist(f.read().strip())
        except (OSError, ValueError):
            nodes[node_id] = []
    return nodes


def _pin_buf(ptr: int, size: int) -> bool:
    try:
        libcudart = _load_cudart()
        libcudart.cudaHostRegister.restype = ctypes.c_int
        libcudart.cudaHostRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        ret = libcudart.cudaHostRegister(ptr, size, 0)
        return ret == 0
    except Exception:
        return False


def inference_worker(
    gpu_id: int, hidden_dim: int, duration_s: int,
    results: List[float], stop_event: threading.Event,
    kernel_type: str = "small_gemm",
    cpu_ids: Optional[List[int]] = None,
):
    """Continuously run GPU kernel, recording per-kernel wall time.

    kernel_type:
      - small_gemm: short GEMM (~80us), many launches, latency-sensitive
      - bandwidth: large element-wise ops on 512MB tensor, HBM BW-bound
    """
    if cpu_ids and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_ids))

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    stream = torch.cuda.Stream(device=device)

    if kernel_type == "small_gemm":
        # Short GEMM: 1024 x 8192 x 1024 → ~80μs, sensitive to jitter
        M, K, N = 1024, hidden_dim, 1024
        A = torch.randn(M, K, dtype=torch.float16, device=device)
        B = torch.randn(K, N, dtype=torch.float16, device=device)

        latencies = []
        t_end = time.time() + duration_s
        with torch.cuda.stream(stream):
            while time.time() < t_end and not stop_event.is_set():
                t0 = time.perf_counter()
                C = torch.mm(A, B)
                stream.synchronize()
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1_000_000)

    elif kernel_type == "bandwidth":
        # Large tensor ops: 4096 x 16384 FP16 ≈ 128MB, read-modify-write
        X = torch.randn(4096, 16384, dtype=torch.float16, device=device)
        latencies = []
        t_end = time.time() + duration_s
        with torch.cuda.stream(stream):
            while time.time() < t_end and not stop_event.is_set():
                t0 = time.perf_counter()
                X.mul_(0.99).add_(0.01)  # in-place, RMW, HBM BW-bound
                stream.synchronize()
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1_000_000)

    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    results.extend(latencies)


def run_restore_storm(
    filename: str, block_size: int, num_blocks: int,
    n_streams: int, pageable_node: int, staging_node: int,
    gpu_id: int, touch_mode: str,
    cpu_ids: Optional[List[int]] = None,
    duration_s: float = 0.0,
) -> List[float]:
    """Launch concurrent restore workers via subprocess for NUMA binding.

    cpu_ids: list of CPU ids on the target NUMA node. Each worker is pinned
    to one CPU from this list. If None, falls back to 0..n_streams-1.
    """
    script = os.path.join(
        os.path.dirname(__file__), "_restore_storm_worker.py")

    if cpu_ids is None:
        cpu_ids = list(range(n_streams))

    procs = []
    for i in range(n_streams):
        cpu = cpu_ids[i % len(cpu_ids)]
        cmd = [
            "numactl",
            f"--physcpubind={cpu}",
            f"--membind={pageable_node}",
            sys.executable, script,
            "--filename", filename,
            "--block-size", str(block_size),
            "--num-blocks", str(num_blocks),
            "--pageable-node", str(pageable_node),
            "--staging-node", str(staging_node),
            "--gpu-id", str(gpu_id),
            "--touch-mode", touch_mode,
            "--offset", str(i * block_size * num_blocks),
            "--duration", str(duration_s),
        ]
        procs.append(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    results = []
    for i, p in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(
                f"restore worker {i} failed with exit code {p.returncode}: "
                f"{err[:500]}")
        lats = []
        for line in out.strip().splitlines():
            try:
                lats.append(float(line.strip()))
            except ValueError:
                pass
        results.extend(lats)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Experiment E: Inference + KV Restore Stress")
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--restore-gpu-id", type=int, required=True,
                        help="GPU to restore KV into")
    parser.add_argument("--filename", type=str, required=True)
    parser.add_argument("--block-size", type=int, default=4*1024*1024)
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--n-restore-streams", type=int, default=8)
    parser.add_argument("--pageable-node", type=int, default=0,
                        help="NUMA node for pageable KV buffer")
    parser.add_argument("--staging-node", type=int, default=0,
                        help="NUMA node for pinned staging buffer")
    parser.add_argument("--hidden-dim", type=int, default=8192)
    parser.add_argument("--duration", type=int, default=30,
                        help="Test duration in seconds")
    parser.add_argument("--storm-duration", type=float, default=0.0,
                        help="Restore storm duration; 0 uses num-blocks")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--kernel-type", type=str, default="small_gemm",
                        choices=["small_gemm", "bandwidth"],
                        help="Inference kernel type (default: small_gemm)")
    parser.add_argument("--baseline", action="store_true",
                        help="Run inference only (no restore storm)")
    parser.add_argument("--inference-cpu-node", type=int, default=-1,
                        help="NUMA node for inference process CPU affinity")
    args = parser.parse_args()

    if args.label:
        label = args.label
    elif args.baseline:
        label = "baseline_no_restore"
    else:
        label = (f"pageableN{args.pageable_node}_stagingN{args.staging_node}"
                 f"_gpu{args.restore_gpu_id}")

    print(f"\n{'='*60}")
    print(f"Experiment E: {label}")
    print(f"  Inference GPU: {args.gpu_id}, Restore GPU: {args.restore_gpu_id}")
    print(f"  Pageable buffer: NUMA {args.pageable_node}")
    print(f"  Staging buffer:  NUMA {args.staging_node}")
    print(f"  Restore streams: {args.n_restore_streams}")
    print(f"  Kernel type: {args.kernel_type}")
    print(f"  Duration: {args.duration}s")
    if args.baseline:
        print(f"  Mode: BASELINE (inference only, no restore)")
    print(f"{'='*60}")

    node_cpus = _get_node_cpus()
    inference_cpu_ids: Optional[List[int]] = None
    if args.inference_cpu_node >= 0:
        inference_cpu_ids = node_cpus.get(args.inference_cpu_node, [])
        if not inference_cpu_ids:
            raise RuntimeError(
                f"no CPUs found for inference NUMA node {args.inference_cpu_node}")
        print(f"  Inference process bound to node {args.inference_cpu_node} "
              f"CPUs {inference_cpu_ids[:min(4, len(inference_cpu_ids))]}...")

    # Resolve CPU list for restore workers from the pageable buffer NUMA node
    restore_cpu_ids = node_cpus.get(args.pageable_node)
    if restore_cpu_ids is None or len(restore_cpu_ids) < args.n_restore_streams:
        if restore_cpu_ids is None:
            restore_cpu_ids = []
        print(f"  WARNING: only {len(restore_cpu_ids)} CPUs on node "
              f"{args.pageable_node}, need {args.n_restore_streams}; "
              f"using round-robin")
        if not restore_cpu_ids:
            restore_cpu_ids = list(range(args.n_restore_streams))
        else:
            restore_cpu_ids = restore_cpu_ids * ((args.n_restore_streams // len(restore_cpu_ids)) + 1)
    print(f"  Restore workers bound to node {args.pageable_node} CPUs "
          f"{restore_cpu_ids[:min(4, len(restore_cpu_ids))]}...")

    # ── Launch inference ──
    inf_results: List[float] = []
    stop_event = threading.Event()
    inf_thread = threading.Thread(
        target=inference_worker,
        args=(args.gpu_id, args.hidden_dim, args.duration, inf_results,
              stop_event, args.kernel_type, inference_cpu_ids),
    )
    inf_thread.start()

    # ── Wait then launch restore storm ──
    time.sleep(2)  # let inference stabilize

    if not args.baseline:
        print("  Launching restore storm...")
        restore_lats = run_restore_storm(
            filename=args.filename,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            n_streams=args.n_restore_streams,
            pageable_node=args.pageable_node,
            staging_node=args.staging_node,
            gpu_id=args.restore_gpu_id,
            touch_mode="sum",
            cpu_ids=restore_cpu_ids,
            duration_s=args.storm_duration,
        )
        if restore_lats:
            arr = sorted(restore_lats)
            n = len(arr)
            print(f"  Restore: P50={arr[n//2]:.0f}us "
                  f"P99={arr[int(n*0.99)]:.0f}us "
                  f"n={n}")
    else:
        restore_lats = []

    inf_thread.join()

    if inf_results:
        arr = sorted(inf_results)
        n = len(arr)
        p50 = arr[n // 2]
        p90 = arr[int(n * 0.9)]
        p99 = arr[int(n * 0.99)]
        p999 = arr[int(n * 0.999)]
        print(f"\n  Inference kernel latency ({n} samples):")
        print(f"    P50={p50:.0f}us  P90={p90:.0f}us  "
              f"P99={p99:.0f}us  P999={p999:.0f}us")
        print(f"    Mean={statistics.mean(arr):.0f}us  "
              f"Stdev={statistics.stdev(arr):.0f}us")

        csv_row = {
            "label": label,
            "gpu_id": args.gpu_id,
            "restore_gpu_id": args.restore_gpu_id,
            "pageable_node": args.pageable_node,
            "staging_node": args.staging_node,
            "n_restore_streams": args.n_restore_streams,
            "kernel_type": args.kernel_type,
            "baseline": args.baseline,
            "inf_p50_us": p50,
            "inf_p90_us": p90,
            "inf_p99_us": p99,
            "inf_p999_us": p999,
            "inf_mean_us": statistics.mean(arr),
            "inf_stdev_us": statistics.stdev(arr),
            "n_samples": n,
        }
        if args.output:
            import csv
            os.makedirs(args.output, exist_ok=True)
            path = os.path.join(args.output, "inference_stress.csv")
            write_header = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(csv_row.keys()))
                if write_header:
                    w.writeheader()
                w.writerow(csv_row)
            print(f"  -> {path}")
    else:
        print("  No inference samples collected.")


if __name__ == "__main__":
    main()
