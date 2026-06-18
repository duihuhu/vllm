#!/usr/bin/env python3
"""Single-process multi-stream worker for KV eviction microbenchmarks.

Modes:
  hbm_to_dram: GPU HBM -> host DRAM
  hbm_to_dram_to_ssd: GPU HBM -> host DRAM -> O_DIRECT pwritev
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List


def _load_cudart():
    for name in ("libcudart.so.12", "libcudart.so.1", "libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("Cannot find libcudart")


def _touch(ptr: int, size: int, value: int = 0x42) -> None:
    for off in range(0, size, 4096):
        ctypes.c_uint8.from_address(ptr + off).value = value


def _alloc_host_buffer(size: int, node: int, memory_mode: str):
    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((size + pagesize - 1) // pagesize) * pagesize

    libnuma = ctypes.CDLL("libnuma.so.1")
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    ptr = libnuma.numa_alloc_onnode(alloc_size, node)
    if not ptr:
        raise MemoryError("numa_alloc_onnode returned NULL")

    cudart = None
    if memory_mode == "pinned":
        cudart = _load_cudart()
        cudart.cudaHostRegister.restype = ctypes.c_int
        cudart.cudaHostRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        ret = cudart.cudaHostRegister(ptr, alloc_size, 0)
        if ret != 0:
            raise RuntimeError(f"cudaHostRegister returned {ret}")

    return libnuma, cudart, ptr, alloc_size


def _free_host_buffer(libnuma, cudart, ptr: int, alloc_size: int) -> None:
    if cudart is not None:
        cudart.cudaHostUnregister(ptr)
    libnuma.numa_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libnuma.numa_free(ctypes.c_void_p(ptr), alloc_size)


def _open_direct_output(path: str, size_bytes: int) -> int:
    flags = os.O_CREAT | os.O_RDWR | os.O_DIRECT
    fd = os.open(path, flags, 0o644)
    os.posix_fallocate(fd, 0, size_bytes)
    return fd


def _check_direct_io_alignment(block_size: int) -> None:
    pagesize = os.sysconf("SC_PAGESIZE")
    if block_size % pagesize != 0:
        raise ValueError(
            f"O_DIRECT block size must be {pagesize}-byte aligned: "
            f"{block_size}")


@dataclass
class LaneContext:
    lane_id: int
    libnuma: object
    cudart: object | None
    host_ptr: int
    alloc_size: int
    host_tensor: object
    gpu_tensor: object
    io_buf: object
    stream: object
    fd: int | None


@dataclass
class LaneResult:
    latencies_us: List[float]
    gpu_stall_us: float
    ssd_write_us: float


def _parse_cpu_ids(spec: str) -> List[int]:
    if not spec:
        return []
    return [int(raw) for raw in spec.split(",") if raw.strip()]


def _run_lane(ctx: LaneContext, args) -> LaneResult:
    import torch

    cpu_ids = _parse_cpu_ids(args.cpu_ids)
    if cpu_ids and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu_ids[ctx.lane_id % len(cpu_ids)]})

    torch.cuda.set_device(args.gpu_id)
    latencies = []
    gpu_stall_total = 0.0
    ssd_write_total = 0.0

    with torch.cuda.stream(ctx.stream):
        ctx.host_tensor.copy_(ctx.gpu_tensor, non_blocking=True)
    ctx.stream.synchronize()

    if ctx.fd is not None:
        nwrite = os.pwritev(ctx.fd, [ctx.io_buf], 0)
        if nwrite != args.block_size:
            raise OSError(
                f"lane {ctx.lane_id} short warmup pwritev: "
                f"{nwrite} != {args.block_size}")

    for i in range(args.num_blocks):
        file_off = i * args.block_size
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        t0 = time.perf_counter()
        with torch.cuda.stream(ctx.stream):
            start_ev.record()
            ctx.host_tensor.copy_(ctx.gpu_tensor, non_blocking=True)
            end_ev.record()
        ctx.stream.synchronize()

        gpu_stall_us = start_ev.elapsed_time(end_ev) * 1000
        gpu_stall_total += gpu_stall_us

        if ctx.fd is not None:
            tw0 = time.perf_counter()
            nwrite = os.pwritev(ctx.fd, [ctx.io_buf], file_off)
            if nwrite != args.block_size:
                raise OSError(
                    f"lane {ctx.lane_id} short pwritev: "
                    f"{nwrite} != {args.block_size}")
            ssd_write_total += (time.perf_counter() - tw0) * 1_000_000

        latencies.append((time.perf_counter() - t0) * 1_000_000)

    if ctx.fd is not None:
        os.fsync(ctx.fd)
        os.close(ctx.fd)

    return LaneResult(
        latencies_us=latencies,
        gpu_stall_us=gpu_stall_total,
        ssd_write_us=ssd_write_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["hbm_to_dram", "hbm_to_dram_to_ssd"])
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--buffer-node", type=int, required=True)
    parser.add_argument("--memory-mode", default="pinned",
                        choices=["pageable", "pinned"])
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--cpu-ids", default="",
                        help="Comma-separated CPUs used round-robin by lanes")
    parser.add_argument("--filename-prefix", default="")
    args = parser.parse_args()

    if args.mode == "hbm_to_dram_to_ssd":
        if not args.filename_prefix:
            raise ValueError("--filename-prefix is required for spill mode")
        _check_direct_io_alignment(args.block_size)

    import torch

    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f"cuda:{args.gpu_id}")
    total_size = args.block_size * args.num_blocks

    contexts = []
    for lane_id in range(args.lanes):
        libnuma, cudart, host_ptr, alloc_size = _alloc_host_buffer(
            args.block_size, args.buffer_node, args.memory_mode)
        host_buf = (ctypes.c_byte * alloc_size).from_address(host_ptr)
        io_buf = (ctypes.c_byte * args.block_size).from_address(host_ptr)
        _touch(host_ptr, args.block_size, value=0x42 + lane_id % 17)

        host_tensor = torch.frombuffer(
            host_buf, dtype=torch.uint8, count=args.block_size)
        gpu_tensor = torch.empty(
            args.block_size, dtype=torch.uint8, device=device)
        gpu_tensor.fill_(0x5A + lane_id % 17)

        fd = None
        if args.mode == "hbm_to_dram_to_ssd":
            filename = f"{args.filename_prefix}_lane{lane_id}.dat"
            fd = _open_direct_output(filename, total_size)

        contexts.append(LaneContext(
            lane_id=lane_id,
            libnuma=libnuma,
            cudart=cudart,
            host_ptr=host_ptr,
            alloc_size=alloc_size,
            host_tensor=host_tensor,
            gpu_tensor=gpu_tensor,
            io_buf=io_buf,
            stream=torch.cuda.Stream(device=device),
            fd=fd,
        ))

    torch.cuda.synchronize()

    try:
        with ThreadPoolExecutor(max_workers=args.lanes) as executor:
            results = list(executor.map(
                lambda ctx: _run_lane(ctx, args), contexts))
    finally:
        for ctx in contexts:
            _free_host_buffer(
                ctx.libnuma, ctx.cudart, ctx.host_ptr, ctx.alloc_size)

    for result in results:
        for lat in result.latencies_us:
            print(f"{lat:.2f}")
    print(f"GPU_STALL:{sum(r.gpu_stall_us for r in results):.2f}")
    print(f"SSD_WRITE:{sum(r.ssd_write_us for r in results):.2f}")


if __name__ == "__main__":
    main()
