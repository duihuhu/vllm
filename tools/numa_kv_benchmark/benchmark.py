#!/usr/bin/env python3
"""
NUMA-aware KV Cache SSD Offload Microbenchmark
===============================================

Measures the performance impact of NUMA topology on SSD-backed KV cache
restore for LLM serving. Simulates the real KV offload restore path:
  SSD -> CPU staging buffer -> (optional) GPU

Experiments:
  A: Raw SSD read (fio-based) — local vs remote NUMA, single/multi stream
  B: CPU-mediated KV restore — thread affinity + buffer placement control
  C: Concurrent multi-stream stress — P50/P99 under load
  D: End-to-end GPU transfer — SSD -> CPU -> GPU pipeline

Prerequisites (Linux server with >= 2 NUMA nodes):
  - numactl, fio installed
  - Python 3.10+ with numpy
  - Optional: PyTorch with CUDA for GPU experiments

Usage:
  python benchmark.py --probe                    # Detect topology
  python benchmark.py --all --output results/    # Run all experiments
  python benchmark.py --exp A --bs 256k,1m,4m    # Single experiment
"""

from __future__ import annotations

import argparse
import collections
import csv
import ctypes
import json
import mmap
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants: realistic KV block sizes for common model scales
# ---------------------------------------------------------------------------
# Llama-8B:  32 layers × 8 KV heads × 128 dim × fp16 × 2(K+V) × 16 tokens ≈ 2 MB
# Llama-70B: 80 layers × 8 KV heads × 128 dim × fp16 × 2(K+V) × 16 tokens ≈ 5 MB
# DSv3:      61 layers × 8 KV heads × 128 dim × fp16 × 2(K+V) × 16 tokens ≈ 4 MB
KV_BLOCK_SIZES = {
    "128k":   128 * 1024,
    "256k":   256 * 1024,
    "512k":   512 * 1024,
    "1m":     1 * 1024 * 1024,
    "2m":     2 * 1024 * 1024,
    "4m":     4 * 1024 * 1024,
    "8m":     8 * 1024 * 1024,
    "16m":   16 * 1024 * 1024,
    "32m":   32 * 1024 * 1024,
    "64m":   64 * 1024 * 1024,
}


# ---------------------------------------------------------------------------
# NUMA / topology helpers
# ---------------------------------------------------------------------------

def _load_libnuma():
    for name in ("libnuma.so.1", "libnuma.so"):
        try:
            lib = ctypes.CDLL(name)
            if lib.numa_available() >= 0:
                return lib
        except OSError:
            continue
    return None


@dataclass
class NUMATopology:
    num_nodes: int
    node_cpus: Dict[int, List[int]]     # node_id -> [cpu_ids]
    node_nvme: Dict[int, List[str]]     # node_id -> ["/dev/nvme0n1", ...]
    node_gpus: Dict[int, List[int]]     # node_id -> [gpu_index, ...]


def probe_topology() -> NUMATopology:
    """Auto-detect NUMA node topology: CPUs, NVMe SSDs, GPUs per node."""
    nodes: Dict[int, List[int]] = {}
    node_nvme: Dict[int, List[str]] = collections.defaultdict(list)
    node_gpus: Dict[int, List[int]] = collections.defaultdict(list)

    # CPUs per NUMA node
    node_dir = "/sys/devices/system/node"
    if os.path.isdir(node_dir):
        for entry in sorted(os.listdir(node_dir)):
            if not entry.startswith("node"):
                continue
            node_id = int(entry[4:])
            cpulist_path = os.path.join(node_dir, entry, "cpulist")
            try:
                with open(cpulist_path) as f:
                    raw = f.read().strip()
                cpus = _parse_cpulist(raw)
                nodes[node_id] = cpus
            except (OSError, ValueError):
                nodes[node_id] = []

    # NVMe SSDs per NUMA node
    for dev in sorted(Path("/dev").glob("nvme[0-9]*n[0-9]*")):
        # ..but only the namespace device (not the controller char dev)
        if not dev.name.endswith("n1"):
            continue  # only take first namespace per controller
        devpath = str(dev)
        numa_node = _device_numa_node(devpath)
        if numa_node is not None:
            node_nvme[numa_node].append(devpath)

    # GPUs per NUMA node (via nvidia-smi or sysfs)
    node_gpus = _probe_gpu_numa()

    topo = NUMATopology(
        num_nodes=len(nodes),
        node_cpus=nodes,
        node_nvme=dict(node_nvme),
        node_gpus=dict(node_gpus),
    )
    return topo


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


def _device_numa_node(devpath: str) -> Optional[int]:
    """Read NUMA node from sysfs for a block device."""
    # /sys/block/nvme0n1/device/numa_node  (older kernels)
    # /sys/dev/block/<major:minor>/device/numa_node
    st = os.stat(devpath)
    major, minor = os.major(st.st_rdev), os.minor(st.st_rdev)
    numa_path = f"/sys/dev/block/{major}:{minor}/device/numa_node"
    for path in (numa_path,):
        try:
            with open(path) as f:
                val = int(f.read().strip())
                if val >= 0:
                    return val
        except (OSError, ValueError):
            continue
    return None


def _probe_gpu_numa() -> Dict[int, List[int]]:
    """Detect GPU-to-NUMA mapping via nvidia-smi PCIe topology or sysfs."""
    node_gpus: Dict[int, List[int]] = collections.defaultdict(list)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            gpu_idx = int(parts[0])
            for pci_path in _pci_numa_candidates(parts[1]):
                try:
                    with open(pci_path) as f:
                        node = int(f.read().strip())
                    if node >= 0:
                        node_gpus[node].append(gpu_idx)
                        break
                except (OSError, ValueError):
                    continue
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    if node_gpus:
        return dict(node_gpus)

    try:
        topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for line in topo.splitlines():
        clean = ansi.sub("", line).strip()
        if not clean.startswith("GPU"):
            continue
        parts = clean.split()
        if len(parts) < 4:
            continue
        try:
            gpu_idx = int(parts[0][3:])
            node = int(parts[-2])
        except ValueError:
            continue
        if node >= 0:
            node_gpus[node].append(gpu_idx)
    return dict(node_gpus)


def _pci_numa_candidates(raw_bus_id: str) -> List[str]:
    bus_id = raw_bus_id.strip().lower()
    parts = bus_id.split(":")
    if len(parts) == 3 and len(parts[0]) == 8:
        bus_id = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
    elif len(parts) == 2:
        bus_id = f"0000:{bus_id}"
    return [f"/sys/bus/pci/devices/{bus_id}/numa_node"]


def format_topology(topo: NUMATopology) -> str:
    lines = [f"NUMA nodes: {topo.num_nodes}"]
    for nid in sorted(topo.node_cpus):
        cpus = topo.node_cpus.get(nid, [])
        lines.append(f"  Node {nid}: CPUs {cpus[:8]}... ({len(cpus)} total)")
        nvmes = topo.node_nvme.get(nid, [])
        for nvme in nvmes:
            lines.append(f"           NVMe: {nvme}")
        gpus = topo.node_gpus.get(nid, [])
        for g in gpus:
            lines.append(f"           GPU {g}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class IOResult:
    """Single-run result for one configuration."""
    config: Dict[str, Any]
    block_size_bytes: int
    num_blocks: int
    num_streams: int
    total_bytes: int
    duration_sec: float
    throughput_mbps: float
    latencies_us: List[float] = field(default_factory=list)
    p50_us: float = 0.0
    p90_us: float = 0.0
    p99_us: float = 0.0
    p999_us: float = 0.0
    cpu_user_ms: float = 0.0
    cpu_sys_ms: float = 0.0

    def compute_stats(self) -> "IOResult":
        if self.latencies_us:
            arr = sorted(self.latencies_us)
            self.p50_us = arr[len(arr) // 2]
            self.p90_us = arr[int(len(arr) * 0.9)]
            self.p99_us = arr[int(len(arr) * 0.99)]
            self.p999_us = arr[int(len(arr) * 0.999)]
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n}{unit}"
        n //= 1024
    return f"{n}TB"


def _run_fio(
    *,
    filename: str,
    bs: int,
    num_blocks: int,
    iodepth: int,
    num_jobs: int,
    direct: bool = True,
    cpus_allowed: Optional[str] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Run fio and parse JSON output."""
    cmd = [
        "fio",
        "--name=kv_bench",
        f"--filename={filename}",
        f"--bs={bs}",
        f"--size={bs * num_blocks}",
        f"--iodepth={iodepth}",
        f"--numjobs={num_jobs}",
        "--rw=randread",
        "--direct=1" if direct else "--direct=0",
        "--ioengine=libaio",
        "--group_reporting",
        "--output-format=json",
        f"--time_based=0",
        f"--runtime={timeout}",
    ]
    if cpus_allowed:
        cmd.append(f"--cpus_allowed={cpus_allowed}")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
    if proc.returncode != 0:
        raise RuntimeError(f"fio failed: {proc.stderr}")
    return json.loads(proc.stdout)


def _fio_percentile_us(lat_ns: Dict[str, Any], percentile: float) -> float:
    """Extract a completion-latency percentile from fio JSON clat_ns block.

    fio writes keys like ``"99.900000"`` (6 decimal places).  We try an
    exact-format match first, then a str() fallback.
    """
    percentiles = lat_ns.get("percentile", {})
    if not percentiles:
        return 0.0
    # Exact key formats that fio emits
    candidates = (f"{percentile:.6f}", f"{percentile:.4f}", f"{percentile:.2f}")
    for cand in candidates:
        if cand in percentiles:
            return percentiles[cand] / 1000.0
    # Fallback: prefix match (avoid over-broad "99" matching P999 for P99)
    str_p = str(percentile)
    for key, value in percentiles.items():
        if key.startswith(str_p) and len(key.split(".")[0]) == len(str_p.split(".")[0]):
            return value / 1000.0
    return 0.0


def _allocate_numa_buffer(size: int, node: int) -> np.ndarray:
    """Allocate a page-aligned buffer on a specific NUMA node via mmap + mbind."""
    pagesize = mmap.PAGESIZE
    alloc_size = ((size + pagesize - 1) // pagesize) * pagesize

    lib = _load_libnuma()
    if lib is not None:
        # Use numa_alloc_onnode
        lib.numa_alloc_onnode.restype = ctypes.c_void_p
        lib.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
        ptr = lib.numa_alloc_onnode(alloc_size, node)
        if ptr:
            buf = np.ctypeslib.as_array(
                ctypes.cast(ptr, ctypes.POINTER(ctypes.c_byte)),
                shape=(alloc_size,))
            return buf[:size]
    # Fallback: regular allocation
    buf = np.zeros(size, dtype=np.byte)
    return buf


def _free_numa_buffer(buf: np.ndarray):
    lib = _load_libnuma()
    if lib is not None:
        ptr = buf.ctypes.data
        lib.numa_free(ctypes.c_void_p(ptr), buf.nbytes)


def _prepare_test_file(path: str, size_bytes: int) -> None:
    """Create a test file with random data, bypassing page cache via fio."""
    if os.path.exists(path) and os.path.getsize(path) >= size_bytes:
        return
    subprocess.run([
        "fio",
        f"--name=prepare",
        f"--filename={path}",
        f"--size={size_bytes}",
        "--rw=write",
        "--direct=1",
        "--ioengine=libaio",
        "--bs=1m",
        "--iodepth=16",
        "--group_reporting",
        "--output-format=json",
    ], check=True, capture_output=True, text=True)


def _drop_caches():
    """Drop page cache (requires sudo). Called only if available."""
    try:
        subprocess.run(
            ["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
            capture_output=True, timeout=10)
    except Exception:
        pass  # best-effort


# ---------------------------------------------------------------------------
# Experiment A: Raw SSD IO (fio-based)
# ---------------------------------------------------------------------------

def experiment_raw_io(
    devices: Dict[int, List[str]],  # node -> [device paths]
    block_sizes: List[int],
    num_blocks: int = 256,
    iodepths: List[int] = None,
    output_dir: Optional[str] = None,
) -> List[IOResult]:
    """Raw SSD random read: local vs remote NUMA, single/multi stream.

    Uses fio with direct=1 to bypass page cache.
    """
    if iodepths is None:
        iodepths = [1, 4, 16]

    results = []
    topo = probe_topology()
    for node, devs in devices.items():
        if not devs:
            continue
        dev = devs[0]  # use first device on this node
        for cpu_node, cpu_list in topo.node_cpus.items():
            cpus = cpu_list[:4]
            cpus_str = ",".join(str(c) for c in cpus) if cpus else None

            for bs in block_sizes:
                for iodepth in iodepths:
                    for num_jobs in [1, 4]:
                        _drop_caches()
                        config = {
                            "experiment": "A_raw_io",
                            "device": dev,
                            "ssd_numa_node": node,
                            "cpu_numa_node": cpu_node,
                            "is_local_numa": node == cpu_node,
                            "block_size": bs,
                            "iodepth": iodepth,
                            "num_jobs": num_jobs,
                            "cpus": cpus_str,
                        }
                        try:
                            fio_result = _run_fio(
                                filename=dev,
                                bs=bs,
                                num_blocks=num_blocks,
                                iodepth=iodepth,
                                num_jobs=num_jobs,
                                cpus_allowed=cpus_str,
                            )
                            job = fio_result["jobs"][0]
                            read_stats = job["read"]
                            # Try clat_ns first (nanosecond), then clat (microsecond),
                            # then lat_ns as fallbacks for different fio versions.
                            lat_ns = (read_stats.get("clat_ns")
                                      or read_stats.get("lat_ns")
                                      or read_stats.get("clat")
                                      or {})
                            if lat_ns and "percentile" in lat_ns:
                                lat_us = [
                                    _fio_percentile_us(lat_ns, p)
                                    for p in [50, 90, 99, 99.9]
                                ]
                            else:
                                # Fallback: estimate from bw/iops if percentiles unavailable
                                iops = read_stats.get("iops", 0)
                                avg_lat_us = (1_000_000 / iops) if iops > 0 else 0
                                lat_us = [avg_lat_us] * 4
                                print(f"    [WARN] fio percentile keys not found; "
                                      f"using avg latency estimate ({avg_lat_us:.0f}us)")

                            result = IOResult(
                                config=config,
                                block_size_bytes=bs,
                                num_blocks=num_blocks,
                                num_streams=num_jobs * iodepth,
                                total_bytes=read_stats["io_bytes"],
                                duration_sec=job["elapsed"] / 1000.0,
                                throughput_mbps=read_stats["bw_bytes"] / (1024 * 1024),
                                latencies_us=[],  # fio provides percentiles directly
                                p50_us=lat_us[0] if len(lat_us) > 0 else 0,
                                p90_us=lat_us[1] if len(lat_us) > 1 else 0,
                                p99_us=lat_us[2] if len(lat_us) > 2 else 0,
                                p999_us=lat_us[3] if len(lat_us) > 3 else 0,
                            )
                            results.append(result)
                        except Exception as e:
                            print(f"  [SKIP] {config}: {e}")

    _write_results(results, output_dir, "raw_io.csv")
    return results


# ---------------------------------------------------------------------------
# Experiment B: CPU-mediated KV restore (realistic path)
# ---------------------------------------------------------------------------

def experiment_cpu_restore(
    topo: NUMATopology,
    test_dir: str,
    block_sizes: List[int],
    num_blocks: int = 128,
    output_dir: Optional[str] = None,
    touch_buffer: str = "sum",
) -> List[IOResult]:
    """CPU-mediated KV block restore with controlled NUMA placement.

    Simulates the real KV offload path:
      1. Open file on target SSD (O_DIRECT)
      2. Allocate buffer on specified NUMA node
      3. Bind thread to specified NUMA node
      4. Issue pread() calls and measure completion latency
    """
    results = []
    os.makedirs(test_dir, exist_ok=True)

    # Build config matrix: (ssd_node, cpu_node, buf_node)
    configs = []
    for ssd_node in range(topo.num_nodes):
        if not topo.node_nvme.get(ssd_node):
            continue
        for cpu_node in range(topo.num_nodes):
            for buf_node in range(topo.num_nodes):
                configs.append((ssd_node, cpu_node, buf_node))

    for ssd_node, cpu_node, buf_node in configs:
        devs = topo.node_nvme[ssd_node]
        test_file = os.path.join(test_dir, f"kv_test_ssd{ssd_node}.dat")
        file_size_hint = max(block_sizes) * num_blocks * 2
        if not os.path.exists(test_file):
            _prepare_test_file(test_file, file_size_hint)

        for bs in block_sizes:
            _drop_caches()
            cpus = topo.node_cpus.get(cpu_node, [])[:2]
            if not cpus:
                cpus = [0]

            config = {
                "experiment": "B_cpu_restore",
                "test_file": test_file,
                "ssd_numa_node": ssd_node,
                "cpu_numa_node": cpu_node,
                "buffer_numa_node": buf_node,
                "block_size": bs,
                "num_blocks": num_blocks,
            }
            label = (f"ssd{ssd_node}_cpu{cpu_node}_buf{buf_node}_bs{_human_size(bs)}")

            try:
                latencies = _run_cpu_restore(
                    filename=test_file,
                    block_size=bs,
                    num_blocks=num_blocks,
                    buffer_numa_node=buf_node,
                    cpu_ids=cpus,
                    touch_buffer=touch_buffer,
                )
                duration = sum(latencies) / 1_000_000 if latencies else 0
                total_bytes = bs * num_blocks
                tp = total_bytes / duration / (1024 * 1024) if duration > 0 else 0

                result = IOResult(
                    config=config,
                    block_size_bytes=bs,
                    num_blocks=num_blocks,
                    num_streams=1,
                    total_bytes=total_bytes,
                    duration_sec=duration,
                    throughput_mbps=tp,
                    latencies_us=latencies,
                ).compute_stats()
                results.append(result)
                print(f"  {label}: P50={result.p50_us:.0f}us P99={result.p99_us:.0f}us "
                      f"TP={tp:.0f}MB/s")
            except Exception as e:
                print(f"  [SKIP] {label}: {e}")

    _write_results(results, output_dir, "cpu_restore.csv")
    return results


def _run_cpu_restore(
    filename: str,
    block_size: int,
    num_blocks: int,
    buffer_numa_node: int,
    cpu_ids: List[int],
    touch_buffer: str = "sum",
) -> List[float]:
    """Execute CPU-mediated KV restore in a subprocess with numactl.

    Returns per-block latency in microseconds.
    """
    script = os.path.join(os.path.dirname(__file__), "_restore_worker.py")
    cmd = [
        "numactl",
        f"--physcpubind={','.join(str(c) for c in cpu_ids)}",
        f"--membind={buffer_numa_node}",
        sys.executable, script,
        "--filename", filename,
        "--block-size", str(block_size),
        "--num-blocks", str(num_blocks),
        "--buffer-node", str(buffer_numa_node),
        "--touch-buffer", touch_buffer,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed: {proc.stderr}")

    latencies = []
    for line in proc.stdout.strip().splitlines():
        try:
            latencies.append(float(line.strip()))
        except ValueError:
            pass
    return latencies


# ---------------------------------------------------------------------------
# Experiment C: Concurrent multi-stream stress
# ---------------------------------------------------------------------------

def experiment_concurrent(
    topo: NUMATopology,
    test_dir: str,
    block_size: int,
    num_blocks: int = 256,
    concurrency_levels: List[int] = None,
    output_dir: Optional[str] = None,
    touch_buffer: str = "sum",
    dual_nvme: bool = False,
) -> List[IOResult]:
    """Multi-stream concurrent restore: measures P99 under load.

    Key experiment for showing NUMA contention effects.
    """
    if concurrency_levels is None:
        concurrency_levels = [1, 2, 4, 8, 16]

    results = []
    os.makedirs(test_dir, exist_ok=True)

    # Two scenarios: all-local vs all-remote
    for ssd_node in range(topo.num_nodes):
        if not topo.node_nvme.get(ssd_node):
            continue
        devs = topo.node_nvme[ssd_node]
        test_file = os.path.join(test_dir, f"kv_concurrent_ssd{ssd_node}.dat")
        file_size_hint = block_size * num_blocks * max(concurrency_levels) * 2
        _prepare_test_file(test_file, file_size_hint)

        # Dual-NVMe: prepare second test file if available
        test_file2 = ""
        if dual_nvme and len(devs) >= 2:
            test_file2 = os.path.join(test_dir,
                                      f"kv_concurrent_ssd{ssd_node}_dev2.dat")
            _prepare_test_file(test_file2, file_size_hint)

        for cpu_node in range(topo.num_nodes):
            for nstreams in concurrency_levels:
                cpus = topo.node_cpus.get(cpu_node, [])
                if len(cpus) < nstreams:
                    # Not enough CPUs on this node: round-robin to preserve
                    # NUMA binding rather than silently crossing nodes.
                    n_avail = len(cpus)
                    if n_avail == 0:
                        print(f"  WARNING: node {cpu_node} has no CPUs; "
                              f"cannot bind to target NUMA node")
                        continue
                    print(f"  WARNING: only {n_avail} CPUs on node {cpu_node}, "
                          f"need {nstreams}; using round-robin (cores shared)")
                    cpus = cpus * ((nstreams // n_avail) + 1)
                cpus = cpus[:nstreams]

                _drop_caches()
                label = f"ssd{ssd_node}_cpu{cpu_node}_conc{nstreams}"
                if test_file2:
                    label += "_dualnvme"

                try:
                    # Split half the streams to second NVMe if available
                    nstreams2 = nstreams // 2 if test_file2 else 0
                    latencies, wall_duration = _run_concurrent_restore(
                        filename=test_file,
                        block_size=block_size,
                        num_blocks=num_blocks,
                        nstreams=nstreams,
                        cpu_ids=cpus,
                        buffer_numa_node=cpu_node,
                        touch_buffer=touch_buffer,
                        filename2=test_file2,
                        nstreams2=nstreams2,
                    )

                    duration = wall_duration
                    total_bytes = block_size * num_blocks * nstreams
                    tp = total_bytes / duration / (1024 * 1024) if duration > 0 else 0

                    all_lats = sorted([l for ll in latencies for l in ll])
                    config = {
                        "experiment": "C_concurrent",
                        "test_file": test_file,
                        "ssd_numa_node": ssd_node,
                        "cpu_numa_node": cpu_node,
                        "buffer_numa_node": cpu_node,
                        "block_size": block_size,
                        "num_blocks": num_blocks,
                        "num_streams": nstreams,
                        "is_local_numa": ssd_node == cpu_node,
                    }
                    result = IOResult(
                        config=config,
                        block_size_bytes=block_size,
                        num_blocks=num_blocks,
                        num_streams=nstreams,
                        total_bytes=total_bytes,
                        duration_sec=duration,
                        throughput_mbps=tp,
                        latencies_us=all_lats,
                    ).compute_stats()
                    results.append(result)
                    print(f"  {label}: P50={result.p50_us:.0f}us P99={result.p99_us:.0f}us "
                          f"TP={tp:.0f}MB/s local={ssd_node == cpu_node}")
                except Exception as e:
                    print(f"  [SKIP] {label}: {e}")

    _write_results(results, output_dir, "concurrent.csv")
    return results


def _run_concurrent_restore(
    filename: str,
    block_size: int,
    num_blocks: int,
    nstreams: int,
    cpu_ids: List[int],
    buffer_numa_node: int,
    touch_buffer: str = "sum",
    filename2: str = "",
    nstreams2: int = 0,
) -> Tuple[List[List[float]], float]:
    """Run N concurrent restore streams, each in its own process.

    If filename2 is given, splits nstreams2 workers onto a second NVMe device
    on the same NUMA node, doubling PCIe/NVMe-side pressure.
    """
    script = os.path.join(os.path.dirname(__file__), "_restore_worker.py")

    procs = []
    t0 = time.perf_counter()
    for i in range(nstreams):
        cpu = cpu_ids[i % len(cpu_ids)] if cpu_ids else i
        fn = filename2 if filename2 and i >= nstreams - nstreams2 else filename
        cmd = [
            "numactl",
            f"--physcpubind={cpu}",
            f"--membind={buffer_numa_node}",
            sys.executable, script,
            "--filename", fn,
            "--block-size", str(block_size),
            "--num-blocks", str(num_blocks),
            "--buffer-node", str(buffer_numa_node),
            "--offset", str(i * block_size * num_blocks),
            "--touch-buffer", touch_buffer,
        ]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True))

    results = []
    for i, p in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            print(f"    stream {i} failed: {err[:200]}")
            results.append([])
        else:
            lats = [float(l.strip()) for l in out.strip().splitlines() if l.strip()]
            results.append(lats)
    return results, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Experiment D: End-to-end GPU transfer
# ---------------------------------------------------------------------------

def experiment_gpu_restore(
    topo: NUMATopology,
    test_dir: str,
    block_sizes: List[int],
    num_blocks: int = 256,
    output_dir: Optional[str] = None,
    touch_buffer: str = "sum",
    memory_mode: str = "pageable",
) -> List[IOResult]:
    """End-to-end SSD -> CPU -> GPU restore with CUDA event timing.

    Measures GPU-side stall time via CUDA events bracketing the cudaMemcpy.
    """
    try:
        import torch
    except ImportError:
        print("  PyTorch not available; skipping GPU experiment")
        return []

    if not torch.cuda.is_available():
        print("  CUDA not available; skipping GPU experiment")
        return []

    results = []
    os.makedirs(test_dir, exist_ok=True)

    for ssd_node in range(topo.num_nodes):
        if not topo.node_nvme.get(ssd_node):
            continue
        test_file = os.path.join(test_dir, f"kv_gpu_ssd{ssd_node}.dat")
        file_size_hint = max(block_sizes) * num_blocks * 2
        _prepare_test_file(test_file, file_size_hint)

        for gpu_node, gpu_indices in topo.node_gpus.items():
            if not gpu_indices:
                continue
            gpu_id = gpu_indices[0]

            for bs in block_sizes:
                for cpu_node in range(topo.num_nodes):
                    cpus = topo.node_cpus.get(cpu_node, [])[:2]
                    if not cpus:
                        continue
                    for buf_node in range(topo.num_nodes):
                        is_local = (ssd_node == cpu_node == gpu_node == buf_node)

                        _drop_caches()
                        config = {
                            "experiment": "D_gpu_restore",
                            "test_file": test_file,
                            "ssd_numa_node": ssd_node,
                            "cpu_numa_node": cpu_node,
                            "buffer_numa_node": buf_node,
                            "gpu_numa_node": gpu_node,
                            "gpu_id": gpu_id,
                            "block_size": bs,
                            "num_blocks": num_blocks,
                            "is_all_local": is_local,
                            "memory_mode": memory_mode,
                        }
                        label = (f"ssd{ssd_node}_cpu{cpu_node}_buf{buf_node}_"
                                 f"gpu{gpu_node}_bs{_human_size(bs)}")

                        try:
                            latencies, gpu_stall_us = _run_gpu_restore(
                                filename=test_file,
                                block_size=bs,
                                num_blocks=num_blocks,
                                gpu_id=gpu_id,
                                cpu_ids=cpus,
                                buffer_numa_node=buf_node,
                                touch_buffer=touch_buffer,
                                memory_mode=memory_mode,
                            )
                            duration = sum(latencies) / 1_000_000 if latencies else 0
                            total_bytes = bs * num_blocks
                            tp = total_bytes / duration / (1024 * 1024) if duration > 0 else 0

                            result = IOResult(
                                config=config,
                                block_size_bytes=bs,
                                num_blocks=num_blocks,
                                num_streams=1,
                                total_bytes=total_bytes,
                                duration_sec=duration,
                                throughput_mbps=tp,
                                latencies_us=latencies,
                            ).compute_stats()
                            result.config["gpu_stall_total_us"] = gpu_stall_us
                            results.append(result)
                            print(f"  {label}: P50={result.p50_us:.0f}us "
                                  f"P99={result.p99_us:.0f}us "
                                  f"GPU_stall={gpu_stall_us:.0f}us local={is_local}")
                        except Exception as e:
                            print(f"  [SKIP] {label}: {e}")

    _write_results(results, output_dir, "gpu_restore.csv")
    return results


def _run_gpu_restore(
    filename: str,
    block_size: int,
    num_blocks: int,
    gpu_id: int,
    cpu_ids: List[int],
    buffer_numa_node: int,
    touch_buffer: str = "sum",
    memory_mode: str = "pageable",
) -> Tuple[List[float], float]:
    """Run SSD->CPU->GPU restore via subprocess."""
    script = os.path.join(os.path.dirname(__file__), "_gpu_restore_worker.py")
    cmd = [
        "numactl",
        f"--physcpubind={','.join(str(c) for c in cpu_ids)}",
        f"--membind={buffer_numa_node}",
        sys.executable, script,
        "--filename", filename,
        "--block-size", str(block_size),
        "--num-blocks", str(num_blocks),
        "--gpu-id", str(gpu_id),
        "--buffer-node", str(buffer_numa_node),
        "--touch-buffer", touch_buffer,
        "--memory-mode", memory_mode,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"GPU worker failed: {proc.stderr}")

    latencies = []
    gpu_stall = 0.0
    for line in proc.stdout.strip().splitlines():
        line = line.strip()
        if line.startswith("GPU_STALL:"):
            gpu_stall = float(line.split(":")[1])
        else:
            try:
                latencies.append(float(line))
            except ValueError:
                pass
    return latencies, gpu_stall


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_results(results: List[IOResult], output_dir: Optional[str],
                   filename: str):
    if not output_dir or not results:
        return
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    # Flatten config dict for CSV
    all_keys = set()
    for r in results:
        all_keys.update(r.config.keys())
    fieldnames = (sorted(all_keys) +
                  ["block_size_bytes", "num_blocks", "num_streams",
                   "total_bytes", "duration_sec", "throughput_mbps",
                   "p50_us", "p90_us", "p99_us", "p999_us"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in results:
            row = {**r.config}
            row.update({
                "block_size_bytes": r.block_size_bytes,
                "num_blocks": r.num_blocks,
                "num_streams": r.num_streams,
                "total_bytes": r.total_bytes,
                "duration_sec": r.duration_sec,
                "throughput_mbps": r.throughput_mbps,
                "p50_us": r.p50_us,
                "p90_us": r.p90_us,
                "p99_us": r.p99_us,
                "p999_us": r.p999_us,
            })
            w.writerow(row)
    print(f"  -> Wrote {len(results)} results to {path}")


def print_summary(results: List[IOResult]):
    """Print a human-readable summary of results."""
    if not results:
        print("No results.")
        return

    # Group by experiment
    by_exp = collections.defaultdict(list)
    for r in results:
        exp = r.config.get("experiment", "unknown")
        by_exp[exp].append(r)

    for exp, items in by_exp.items():
        print(f"\n{'='*60}")
        print(f"  Experiment {exp} ({len(items)} data points)")
        print(f"{'='*60}")

        if exp == "B_cpu_restore":
            # Show comparison table
            print(f"  {'SSD':>4} {'CPU':>4} {'BUF':>4} {'BlockSz':>8} "
                  f"{'P50(us)':>10} {'P99(us)':>10} {'BW(MB/s)':>10}")
            print(f"  {'-'*56}")
            for r in sorted(items, key=lambda x: (
                    x.config.get("ssd_numa_node", 0),
                    x.config.get("cpu_numa_node", 0),
                    x.config.get("buffer_numa_node", 0),
                    x.block_size_bytes)):
                print(f"  {r.config.get('ssd_numa_node', '?'):>4} "
                      f"{r.config.get('cpu_numa_node', '?'):>4} "
                      f"{r.config.get('buffer_numa_node', '?'):>4} "
                      f"{_human_size(r.block_size_bytes):>8} "
                      f"{r.p50_us:>10.0f} {r.p99_us:>10.0f} "
                      f"{r.throughput_mbps:>10.0f}")

        elif exp == "C_concurrent":
            print(f"  {'Local':>6} {'Streams':>8} {'BlockSz':>8} "
                  f"{'P50(us)':>10} {'P99(us)':>10} {'BW(MB/s)':>10}")
            print(f"  {'-'*52}")
            for r in sorted(items, key=lambda x: (
                    not x.config.get("is_local_numa", False),
                    x.config.get("num_streams", 0))):
                print(f"  {str(r.config.get('is_local_numa', '?')):>6} "
                      f"{r.config.get('num_streams', 0):>8} "
                      f"{_human_size(r.block_size_bytes):>8} "
                      f"{r.p50_us:>10.0f} {r.p99_us:>10.0f} "
                      f"{r.throughput_mbps:>10.0f}")

        elif exp == "D_gpu_restore":
            print(f"  {'Local':>6} {'SSD':>4} {'GPU':>4} {'BlockSz':>8} "
                  f"{'P99(us)':>10} {'GPUstall(us)':>14}")
            print(f"  {'-'*50}")
            for r in sorted(items, key=lambda x: (
                    not x.config.get("is_all_local", False),
                    x.block_size_bytes)):
                stall = r.config.get("gpu_stall_total_us", 0)
                print(f"  {str(r.config.get('is_all_local', '?')):>6} "
                      f"{r.config.get('ssd_numa_node', '?'):>4} "
                      f"{r.config.get('gpu_numa_node', '?'):>4} "
                      f"{_human_size(r.block_size_bytes):>8} "
                      f"{r.p99_us:>10.0f} {stall:>14.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_block_sizes(spec: str) -> List[int]:
    sizes = []
    for s in spec.split(","):
        s = s.strip()
        if s in KV_BLOCK_SIZES:
            sizes.append(KV_BLOCK_SIZES[s])
        else:
            sizes.append(int(s))
    return sizes


def main():
    parser = argparse.ArgumentParser(
        description="NUMA-aware KV Cache SSD Offload Microbenchmark")
    parser.add_argument("--probe", action="store_true",
                        help="Detect and print NUMA topology, then exit")
    parser.add_argument("--all", action="store_true",
                        help="Run all experiments")
    parser.add_argument("--exp", type=str, default="",
                        help="Run specific experiment(s): A,B,C,D (comma-separated)")
    parser.add_argument("--bs", type=str, default="256k,1m,4m",
                        help="Block sizes: 128k,256k,512k,1m,2m,4m or bytes")
    parser.add_argument("--concurrency", type=str, default="1,4,8,16",
                        help="Concurrency levels for experiment C")
    parser.add_argument("--num-blocks", type=int, default=128,
                        help="Number of blocks per run")
    parser.add_argument("--test-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                            "test_data"),
                        help="Directory for test files (must be on target NVMe SSD)")
    parser.add_argument("--output", "-o", type=str, default="",
                        help="Output directory for CSV results")
    parser.add_argument("--device-override", type=str, default="",
                        help="Override device paths (comma-sep, e.g. /dev/nvme0n1,/dev/nvme1n1)")
    parser.add_argument("--touch-buffer", type=str, default="sum",
                        choices=["none", "sum", "memmove", "page_sum"],
                        help="Post-read CPU buffer touch mode (default: sum)")
    parser.add_argument("--dual-nvme", action="store_true",
                        help="Split Exp C streams across two NVMe devices on same node")
    parser.add_argument("--memory-mode", type=str, default="pageable",
                        choices=["pageable", "pinned"],
                        help="GPU host memory mode: pageable (production) or pinned")
    args = parser.parse_args()

    topo = probe_topology()

    if args.probe:
        print(format_topology(topo))
        return

    if args.device_override:
        for i, dev in enumerate(args.device_override.split(",")):
            node = _device_numa_node(dev.strip())
            if node is not None:
                topo.node_nvme[node] = [dev.strip()]

    if topo.num_nodes < 2:
        print("WARNING: Fewer than 2 NUMA nodes detected. "
              "NUMA effects will not be measurable.")
        print("Continuing anyway for single-node baseline...")

    block_sizes = parse_block_sizes(args.bs)
    concurrency = [int(x) for x in args.concurrency.split(",")]
    output_dir = args.output if args.output else None

    exps = set(args.exp.upper().split(",")) if args.exp else set()
    if args.all:
        exps = {"A", "B", "C", "D"}

    if not exps:
        parser.print_help()
        return

    all_results = []

    # Experiment A: Raw IO
    if "A" in exps:
        print("\n" + "="*60)
        print("Experiment A: Raw SSD IO (fio, O_DIRECT)")
        print("="*60)
        r = experiment_raw_io(
            devices=topo.node_nvme,
            block_sizes=block_sizes,
            num_blocks=args.num_blocks,
            output_dir=output_dir,
        )
        all_results.extend(r)

    # Experiment B: CPU-mediated restore
    if "B" in exps:
        print("\n" + "="*60)
        print("Experiment B: CPU-mediated KV Restore")
        print("="*60)
        r = experiment_cpu_restore(
            topo=topo,
            test_dir=args.test_dir,
            block_sizes=block_sizes,
            num_blocks=args.num_blocks,
            output_dir=output_dir,
            touch_buffer=args.touch_buffer,
        )
        all_results.extend(r)

    # Experiment C: Concurrent stress
    if "C" in exps:
        print("\n" + "="*60)
        print("Experiment C: Concurrent Multi-stream Stress")
        print("="*60)
        for bs in block_sizes:
            r = experiment_concurrent(
                topo=topo,
                test_dir=args.test_dir,
                block_size=bs,
                num_blocks=args.num_blocks,
                concurrency_levels=concurrency,
                output_dir=output_dir,
                touch_buffer=args.touch_buffer,
                dual_nvme=args.dual_nvme,
            )
            all_results.extend(r)

    # Experiment D: GPU transfer
    if "D" in exps:
        print("\n" + "="*60)
        print(f"Experiment D: End-to-end GPU Transfer ({args.memory_mode} memory)")
        print("="*60)
        r = experiment_gpu_restore(
            topo=topo,
            test_dir=args.test_dir,
            block_sizes=block_sizes,
            num_blocks=args.num_blocks,
            output_dir=output_dir,
            touch_buffer=args.touch_buffer,
            memory_mode=args.memory_mode,
        )
        all_results.extend(r)

    # Summary
    print_summary(all_results)

    if output_dir:
        _write_results(all_results, output_dir, "all_results.csv")


if __name__ == "__main__":
    main()
