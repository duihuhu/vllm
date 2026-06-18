#!/usr/bin/env python3
"""KV eviction concurrency microbenchmarks.

This runner separates two realistic write-out pressure shapes:

  R1: one process, one GPU, multiple CUDA streams / IO lanes
  R2: multiple processes, multiple GPUs, one rank-like worker per GPU
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List

from benchmark import KV_BLOCK_SIZES, NUMATopology, _human_size, probe_topology


@dataclass
class EvictionResult:
    config: Dict[str, Any]
    block_size_bytes: int
    num_blocks: int
    concurrency: int
    total_bytes: int
    duration_sec: float
    throughput_mbps: float
    latencies_us: List[float]
    gpu_stall_total_us: float
    ssd_write_total_us: float = 0.0

    def stats(self) -> Dict[str, Any]:
        arr = sorted(self.latencies_us)
        row = dict(self.config)
        row.update({
            "block_size_bytes": self.block_size_bytes,
            "num_blocks": self.num_blocks,
            "concurrency": self.concurrency,
            "total_bytes": self.total_bytes,
            "duration_sec": self.duration_sec,
            "throughput_mbps": self.throughput_mbps,
            "gpu_stall_total_us": self.gpu_stall_total_us,
            "ssd_write_total_us": self.ssd_write_total_us,
            "p50_us": _percentile(arr, 0.50),
            "p90_us": _percentile(arr, 0.90),
            "p99_us": _percentile(arr, 0.99),
            "p999_us": _percentile(arr, 0.999),
        })
        return row


def _percentile(arr: List[float], p: float) -> float:
    if not arr:
        return 0.0
    idx = min(int(len(arr) * p), len(arr) - 1)
    return arr[idx]


def _parse_block_sizes(spec: str) -> List[int]:
    sizes = []
    for raw in spec.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key in KV_BLOCK_SIZES:
            sizes.append(KV_BLOCK_SIZES[key])
        else:
            sizes.append(int(key))
    return sizes


def _parse_int_list(spec: str) -> List[int] | None:
    if spec == "":
        return None
    values = []
    for raw in spec.split(","):
        raw = raw.strip()
        if raw:
            values.append(int(raw))
    return values


def _write_csv(rows: List[Dict[str, Any]], output_dir: str, filename: str) -> None:
    if not rows:
        return
    os.makedirs(output_dir, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    path = os.path.join(output_dir, filename)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> Wrote {len(rows)} rows to {path}")


def _parse_worker_output(out: str) -> tuple[List[float], float, float]:
    latencies = []
    gpu_stall = 0.0
    ssd_write = 0.0
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("GPU_STALL:"):
            gpu_stall += float(line.split(":", 1)[1])
        elif line.startswith("SSD_WRITE:"):
            ssd_write += float(line.split(":", 1)[1])
        else:
            latencies.append(float(line))
    return latencies, gpu_stall, ssd_write


def _run_single_process_lanes(
    *,
    mode: str,
    block_size: int,
    num_blocks: int,
    lanes: int,
    gpu_id: int,
    cpu_ids: List[int],
    buffer_node: int,
    memory_mode: str,
    filename_prefix: str = "",
    timeout: int = 600,
) -> tuple[List[float], float, float, float]:
    script = os.path.join(os.path.dirname(__file__), "_eviction_stream_worker.py")
    cmd = [
        "numactl",
        f"--membind={buffer_node}",
        sys.executable, script,
        "--mode", mode,
        "--block-size", str(block_size),
        "--num-blocks", str(num_blocks),
        "--gpu-id", str(gpu_id),
        "--buffer-node", str(buffer_node),
        "--memory-mode", memory_mode,
        "--lanes", str(lanes),
        "--cpu-ids", ",".join(map(str, cpu_ids)),
    ]
    if filename_prefix:
        cmd.extend(["--filename-prefix", filename_prefix])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=timeout, check=False)
    duration = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    latencies, gpu_stall, ssd_write = _parse_worker_output(proc.stdout)
    return latencies, gpu_stall, ssd_write, duration


def _run_multi_gpu_processes(
    *,
    mode: str,
    block_size: int,
    num_blocks: int,
    gpu_ids: List[int],
    cpu_ids: List[int],
    buffer_node: int,
    memory_mode: str,
    filename_prefix: str = "",
    timeout: int = 600,
) -> tuple[List[float], float, float, float]:
    script = os.path.join(os.path.dirname(__file__), "_hierarchy_worker.py")
    procs = []
    t0 = time.perf_counter()
    for idx, gpu_id in enumerate(gpu_ids):
        cpu_id = cpu_ids[idx % len(cpu_ids)]
        cmd = [
            "numactl",
            f"--physcpubind={cpu_id}",
            f"--membind={buffer_node}",
            sys.executable, script,
            "--mode", mode,
            "--block-size", str(block_size),
            "--num-blocks", str(num_blocks),
            "--gpu-id", str(gpu_id),
            "--buffer-node", str(buffer_node),
            "--memory-mode", memory_mode,
        ]
        if filename_prefix:
            cmd.extend([
                "--filename", f"{filename_prefix}_gpu{gpu_id}.dat",
                "--offset", "0",
            ])
        procs.append(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    latencies = []
    gpu_stall = 0.0
    ssd_write = 0.0
    for idx, proc in enumerate(procs):
        out, err = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"rank {idx} failed: {err}")
        worker_lats, worker_gpu, worker_ssd = _parse_worker_output(out)
        latencies.extend(worker_lats)
        gpu_stall += worker_gpu
        ssd_write += worker_ssd

    return latencies, gpu_stall, ssd_write, time.perf_counter() - t0


def _experiment_label(shape: str, mode: str) -> str:
    if shape == "single_process":
        prefix = "R1_single_process"
    else:
        prefix = "R2_multi_gpu"
    return {
        "hbm_to_dram": f"{prefix}_hbm_eviction",
        "hbm_to_dram_to_ssd": f"{prefix}_dram_spill",
    }[mode]


def _selected_gpus(
    topo: NUMATopology,
    gpu_nodes: List[int] | None,
    gpus_per_node: int,
) -> List[tuple[int, List[int]]]:
    selected = []
    for gpu_node, gpu_ids in sorted(topo.node_gpus.items()):
        if gpu_nodes is not None and gpu_node not in gpu_nodes:
            continue
        if not gpu_ids:
            continue
        selected.append((gpu_node, gpu_ids[:gpus_per_node]))
    return selected


def run_eviction_concurrency(
    topo: NUMATopology,
    *,
    shapes: List[str],
    modes: List[str],
    block_sizes: List[int],
    num_blocks: int,
    concurrency_values: List[int],
    memory_modes: List[str],
    output_dir: str,
    test_dir: str,
    cpu_nodes: List[int] | None = None,
    buffer_nodes: List[int] | None = None,
    gpu_nodes: List[int] | None = None,
) -> List[Dict[str, Any]]:
    rows = []
    failures = []
    os.makedirs(test_dir, exist_ok=True)

    for shape in shapes:
        for mode in modes:
            for bs in block_sizes:
                for memory_mode in memory_modes:
                    for concurrency in concurrency_values:
                        gpu_sets = _selected_gpus(topo, gpu_nodes, concurrency)
                        for gpu_node, gpu_ids in gpu_sets:
                            if shape == "multi_gpu" and len(gpu_ids) < concurrency:
                                continue
                            if shape == "single_process":
                                gpu_ids = gpu_ids[:1]
                            for buffer_node in range(topo.num_nodes):
                                if (buffer_nodes is not None
                                        and buffer_node not in buffer_nodes):
                                    continue
                                for cpu_node in range(topo.num_nodes):
                                    if (cpu_nodes is not None
                                            and cpu_node not in cpu_nodes):
                                        continue
                                    cpus = topo.node_cpus.get(cpu_node, [])
                                    if not cpus:
                                        continue

                                    filename_prefix = ""
                                    if mode == "hbm_to_dram_to_ssd":
                                        nvmes = topo.node_nvme.get(1) or []
                                        if not nvmes:
                                            continue
                                        filename_prefix = os.path.join(
                                            test_dir,
                                            f"kv_evict_{shape}_gpu{gpu_node}_"
                                            f"buf{buffer_node}_cpu{cpu_node}_"
                                            f"{_human_size(bs)}_{memory_mode}_"
                                            f"c{concurrency}")

                                    config = {
                                        "experiment": _experiment_label(
                                            shape, mode),
                                        "shape": shape,
                                        "mode": mode,
                                        "memory_mode": memory_mode,
                                        "cpu_numa_node": cpu_node,
                                        "buffer_numa_node": buffer_node,
                                        "gpu_numa_node": gpu_node,
                                        "gpu_ids": ";".join(map(str, gpu_ids)),
                                        "is_gpu_buffer_local":
                                            gpu_node == buffer_node,
                                        "block_size": bs,
                                    }

                                    try:
                                        if shape == "single_process":
                                            result = _run_single_process_lanes(
                                                mode=mode,
                                                block_size=bs,
                                                num_blocks=num_blocks,
                                                lanes=concurrency,
                                                gpu_id=gpu_ids[0],
                                                cpu_ids=cpus,
                                                buffer_node=buffer_node,
                                                memory_mode=memory_mode,
                                                filename_prefix=filename_prefix,
                                            )
                                        else:
                                            result = _run_multi_gpu_processes(
                                                mode=mode,
                                                block_size=bs,
                                                num_blocks=num_blocks,
                                                gpu_ids=gpu_ids,
                                                cpu_ids=cpus,
                                                buffer_node=buffer_node,
                                                memory_mode=memory_mode,
                                                filename_prefix=filename_prefix,
                                            )
                                        latencies, gpu_stall, ssd_write, duration = (
                                            result)
                                    except Exception as exc:
                                        print(f"  [SKIP] {config}: {exc}")
                                        failure = dict(config)
                                        failure.update({
                                            "block_size_bytes": bs,
                                            "num_blocks": num_blocks,
                                            "concurrency": concurrency,
                                            "error": str(exc),
                                        })
                                        failures.append(failure)
                                        continue

                                    total_bytes = bs * num_blocks * concurrency
                                    row = EvictionResult(
                                        config=config,
                                        block_size_bytes=bs,
                                        num_blocks=num_blocks,
                                        concurrency=concurrency,
                                        total_bytes=total_bytes,
                                        duration_sec=duration,
                                        throughput_mbps=(
                                            total_bytes / duration
                                            / (1024 * 1024)
                                            if duration > 0 else 0.0),
                                        latencies_us=latencies,
                                        gpu_stall_total_us=gpu_stall,
                                        ssd_write_total_us=ssd_write,
                                    ).stats()
                                    rows.append(row)
                                    print(
                                        f"  {config['experiment']} "
                                        f"cpu{cpu_node} buf{buffer_node} "
                                        f"gpu{gpu_node} {memory_mode} "
                                        f"c{concurrency} {_human_size(bs)}: "
                                        f"P99={row['p99_us']:.0f}us "
                                        f"GPUstall={gpu_stall:.0f}us")

    _write_csv(rows, output_dir, "eviction_concurrency.csv")
    _write_csv(failures, output_dir, "failures.csv")
    if failures:
        raise RuntimeError(
            f"{len(failures)} eviction concurrency configurations failed; "
            f"see {os.path.join(output_dir, 'failures.csv')}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KV eviction concurrency microbenchmarks")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--shape", default="all",
                        help="all,single_process,multi_gpu")
    parser.add_argument("--mode", default="hbm_to_dram,hbm_to_dram_to_ssd")
    parser.add_argument("--bs", default="4m,16m")
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--concurrency", default="1,4",
                        help="Comma-separated lanes or GPUs per node")
    parser.add_argument("--memory-mode", default="pinned")
    parser.add_argument("--cpu-nodes", default="")
    parser.add_argument("--buffer-nodes", default="")
    parser.add_argument("--gpu-nodes", default="")
    parser.add_argument("--test-dir",
                        default="/tmp/numa_kv_eviction_concurrency")
    parser.add_argument("--output", "-o", default="")
    args = parser.parse_args()

    topo = probe_topology()
    if args.probe:
        from benchmark import format_topology
        print(format_topology(topo))
        return

    shapes = ["single_process", "multi_gpu"]
    if args.shape != "all":
        shapes = [s.strip() for s in args.shape.split(",") if s.strip()]
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    block_sizes = _parse_block_sizes(args.bs)
    concurrency_values = [
        int(c.strip()) for c in args.concurrency.split(",") if c.strip()]
    memory_modes = [
        m.strip() for m in args.memory_mode.split(",") if m.strip()]

    output_dir = args.output or os.path.join(
        os.path.dirname(__file__),
        f"results_eviction_concurrency_{time.strftime('%Y%m%d_%H%M%S')}")
    run_eviction_concurrency(
        topo,
        shapes=shapes,
        modes=modes,
        block_sizes=block_sizes,
        num_blocks=args.num_blocks,
        concurrency_values=concurrency_values,
        memory_modes=memory_modes,
        output_dir=output_dir,
        test_dir=args.test_dir,
        cpu_nodes=_parse_int_list(args.cpu_nodes),
        buffer_nodes=_parse_int_list(args.buffer_nodes),
        gpu_nodes=_parse_int_list(args.gpu_nodes),
    )


if __name__ == "__main__":
    main()
