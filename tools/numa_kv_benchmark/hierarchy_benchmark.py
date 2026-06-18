#!/usr/bin/env python3
"""HBM/DRAM/SSD hierarchy microbenchmarks for KV cache placement.

This runner covers follow-up tests that are not part of benchmark.py:

  H1: DRAM hit read       host DRAM -> GPU HBM
  H2: HBM eviction        GPU HBM -> host DRAM
  H3: DRAM spill          GPU HBM -> host DRAM -> SSD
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
class CopyResult:
    config: Dict[str, Any]
    block_size_bytes: int
    num_blocks: int
    num_streams: int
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
            "num_streams": self.num_streams,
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


def _parse_int_list(spec: str) -> List[int] | None:
    if spec == "":
        return None
    values = []
    for raw in spec.split(","):
        raw = raw.strip()
        if raw:
            values.append(int(raw))
    return values


def _run_workers_concurrent(
    *,
    mode: str,
    block_size: int,
    num_blocks: int,
    num_streams: int,
    gpu_id: int,
    cpu_ids: List[int],
    buffer_node: int,
    memory_mode: str,
    filename_prefix: str = "",
    timeout: int = 600,
) -> tuple[List[float], float, float, float]:
    script = os.path.join(os.path.dirname(__file__), "_hierarchy_worker.py")
    procs = []
    t0 = time.perf_counter()
    for stream_idx in range(num_streams):
        cpu = cpu_ids[stream_idx % len(cpu_ids)]
        cmd = [
            "numactl",
            f"--physcpubind={cpu}",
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
                "--filename", f"{filename_prefix}_s{stream_idx}.dat",
                "--offset", "0",
            ])
        procs.append(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    all_latencies = []
    total_gpu_stall = 0.0
    total_ssd_write = 0.0
    for idx, proc in enumerate(procs):
        out, err = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"stream {idx} failed: {err}")
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("GPU_STALL:"):
                total_gpu_stall += float(line.split(":", 1)[1])
            elif line.startswith("SSD_WRITE:"):
                total_ssd_write += float(line.split(":", 1)[1])
            else:
                all_latencies.append(float(line))

    return all_latencies, total_gpu_stall, total_ssd_write, time.perf_counter() - t0


def _mode_label(mode: str) -> str:
    return {
        "dram_to_hbm": "H1_dram_hit_read",
        "hbm_to_dram": "H2_hbm_eviction",
        "hbm_to_dram_to_ssd": "H3_dram_spill",
    }[mode]


def run_hierarchy_experiment(
    topo: NUMATopology,
    *,
    modes: List[str],
    block_sizes: List[int],
    num_blocks: int,
    memory_modes: List[str],
    streams: List[int],
    output_dir: str,
    test_dir: str,
    cpu_nodes: List[int] | None = None,
    buffer_nodes: List[int] | None = None,
    gpu_nodes: List[int] | None = None,
) -> List[Dict[str, Any]]:
    rows = []
    failures = []
    os.makedirs(test_dir, exist_ok=True)

    for mode in modes:
        for bs in block_sizes:
            for memory_mode in memory_modes:
                for nstreams in streams:
                    for gpu_node, gpu_ids in sorted(topo.node_gpus.items()):
                        if gpu_nodes is not None and gpu_node not in gpu_nodes:
                            continue
                        if not gpu_ids:
                            continue
                        gpu_id = gpu_ids[0]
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
                                        f"kv_spill_gpu{gpu_node}_buf{buffer_node}_"
                                        f"cpu{cpu_node}_{_human_size(bs)}_"
                                        f"{memory_mode}_n{nstreams}")

                                config = {
                                    "experiment": _mode_label(mode),
                                    "mode": mode,
                                    "memory_mode": memory_mode,
                                    "cpu_numa_node": cpu_node,
                                    "buffer_numa_node": buffer_node,
                                    "gpu_numa_node": gpu_node,
                                    "gpu_id": gpu_id,
                                    "is_gpu_buffer_local": gpu_node == buffer_node,
                                    "block_size": bs,
                                }

                                try:
                                    latencies, gpu_stall, ssd_write, duration = (
                                        _run_workers_concurrent(
                                            mode=mode,
                                            block_size=bs,
                                            num_blocks=num_blocks,
                                            num_streams=nstreams,
                                            gpu_id=gpu_id,
                                            cpu_ids=cpus,
                                            buffer_node=buffer_node,
                                            memory_mode=memory_mode,
                                            filename_prefix=filename_prefix,
                                        ))
                                except Exception as exc:
                                    print(f"  [SKIP] {config}: {exc}")
                                    failure = dict(config)
                                    failure.update({
                                        "block_size_bytes": bs,
                                        "num_blocks": num_blocks,
                                        "num_streams": nstreams,
                                        "error": str(exc),
                                    })
                                    failures.append(failure)
                                    continue

                                total_bytes = bs * num_blocks * nstreams
                                result = CopyResult(
                                    config=config,
                                    block_size_bytes=bs,
                                    num_blocks=num_blocks,
                                    num_streams=nstreams,
                                    total_bytes=total_bytes,
                                    duration_sec=duration,
                                    throughput_mbps=(
                                        total_bytes / duration / (1024 * 1024)
                                        if duration > 0 else 0.0),
                                    latencies_us=latencies,
                                    gpu_stall_total_us=gpu_stall,
                                    ssd_write_total_us=ssd_write,
                                ).stats()
                                rows.append(result)
                                print(
                                    f"  {config['experiment']} cpu{cpu_node} "
                                    f"buf{buffer_node} gpu{gpu_node} "
                                    f"{memory_mode} n{nstreams} {_human_size(bs)}: "
                                    f"P99={result['p99_us']:.0f}us "
                                    f"GPUstall={gpu_stall:.0f}us")

    _write_csv(rows, output_dir, "hierarchy.csv")
    _write_csv(failures, output_dir, "failures.csv")
    if failures:
        raise RuntimeError(
            f"{len(failures)} hierarchy configurations failed; see "
            f"{os.path.join(output_dir, 'failures.csv')}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HBM/DRAM/SSD KV hierarchy microbenchmarks")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--mode", default="all",
                        help="Comma-separated modes or all: dram_to_hbm,"
                             "hbm_to_dram,hbm_to_dram_to_ssd")
    parser.add_argument("--bs", default="4m,8m,16m,32m")
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument("--streams", default="1",
                        help="Comma-separated concurrent worker counts")
    parser.add_argument("--memory-mode", default="pageable,pinned",
                        help="Comma-separated memory modes")
    parser.add_argument("--test-dir",
                        default="/tmp/numa_kv_hierarchy_bench")
    parser.add_argument("--cpu-nodes", default="",
                        help="Optional comma-separated CPU NUMA nodes")
    parser.add_argument("--buffer-nodes", default="",
                        help="Optional comma-separated buffer NUMA nodes")
    parser.add_argument("--gpu-nodes", default="",
                        help="Optional comma-separated GPU NUMA nodes")
    parser.add_argument("--output", "-o", required=False, default="")
    args = parser.parse_args()

    topo = probe_topology()
    if args.probe:
        from benchmark import format_topology
        print(format_topology(topo))
        return

    modes = ["dram_to_hbm", "hbm_to_dram", "hbm_to_dram_to_ssd"]
    if args.mode != "all":
        modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    memory_modes = [m.strip() for m in args.memory_mode.split(",") if m.strip()]
    block_sizes = _parse_block_sizes(args.bs)
    streams = [int(s.strip()) for s in args.streams.split(",") if s.strip()]
    cpu_nodes = _parse_int_list(args.cpu_nodes)
    buffer_nodes = _parse_int_list(args.buffer_nodes)
    gpu_nodes = _parse_int_list(args.gpu_nodes)

    output_dir = args.output or os.path.join(
        os.path.dirname(__file__),
        f"results_hierarchy_{time.strftime('%Y%m%d_%H%M%S')}")
    run_hierarchy_experiment(
        topo,
        modes=modes,
        block_sizes=block_sizes,
        num_blocks=args.num_blocks,
        memory_modes=memory_modes,
        streams=streams,
        output_dir=output_dir,
        test_dir=args.test_dir,
        cpu_nodes=cpu_nodes,
        buffer_nodes=buffer_nodes,
        gpu_nodes=gpu_nodes,
    )


if __name__ == "__main__":
    main()
