#!/usr/bin/env python3
"""Worker for HBM/DRAM/SSD hierarchy microbenchmarks.

Modes:
  dram_to_hbm: host DRAM buffer -> GPU HBM (DRAM hit read)
  hbm_to_dram: GPU HBM -> host DRAM buffer (HBM eviction)
  hbm_to_dram_to_ssd: GPU HBM -> host DRAM buffer -> O_DIRECT pwritev
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time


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


def _check_direct_io_alignment(block_size: int, offset: int) -> None:
    pagesize = os.sysconf("SC_PAGESIZE")
    if block_size % pagesize != 0:
        raise ValueError(
            f"O_DIRECT block size must be {pagesize}-byte aligned: "
            f"{block_size}")
    if offset % pagesize != 0:
        raise ValueError(
            f"O_DIRECT offset must be {pagesize}-byte aligned: {offset}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["dram_to_hbm", "hbm_to_dram",
                                 "hbm_to_dram_to_ssd"])
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--buffer-node", type=int, required=True)
    parser.add_argument("--memory-mode", default="pinned",
                        choices=["pageable", "pinned"])
    parser.add_argument("--filename", default="")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f"cuda:{args.gpu_id}")
    stream = torch.cuda.Stream(device=device)

    block_size = args.block_size
    total_size = block_size * args.num_blocks
    if args.mode == "hbm_to_dram_to_ssd" and not args.filename:
        raise ValueError("--filename is required for hbm_to_dram_to_ssd")
    if args.mode == "hbm_to_dram_to_ssd":
        _check_direct_io_alignment(block_size, args.offset)

    libnuma, cudart, host_ptr, alloc_size = _alloc_host_buffer(
        block_size, args.buffer_node, args.memory_mode)
    host_buf = (ctypes.c_byte * alloc_size).from_address(host_ptr)
    io_buf = (ctypes.c_byte * block_size).from_address(host_ptr)
    _touch(host_ptr, block_size)

    host_tensor = torch.frombuffer(host_buf, dtype=torch.uint8, count=block_size)
    gpu_tensor = torch.empty(block_size, dtype=torch.uint8, device=device)
    gpu_tensor.fill_(0x5A)
    torch.cuda.synchronize()

    fd = None
    if args.mode == "hbm_to_dram_to_ssd":
        fd = _open_direct_output(args.filename, args.offset + total_size)

    # Warmup one measured-path operation.
    with torch.cuda.stream(stream):
        if args.mode == "dram_to_hbm":
            gpu_tensor.copy_(host_tensor, non_blocking=True)
        else:
            host_tensor.copy_(gpu_tensor, non_blocking=True)
    torch.cuda.synchronize()
    if fd is not None:
        nwrite = os.pwritev(fd, [io_buf], args.offset)
        if nwrite != block_size:
            raise OSError(f"short warmup pwritev: {nwrite} != {block_size}")

    latencies = []
    total_gpu_stall_us = 0.0
    total_ssd_write_us = 0.0

    for i in range(args.num_blocks):
        file_off = args.offset + i * block_size
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            start_ev.record()
            if args.mode == "dram_to_hbm":
                gpu_tensor.copy_(host_tensor, non_blocking=True)
            else:
                host_tensor.copy_(gpu_tensor, non_blocking=True)
            end_ev.record()
        torch.cuda.synchronize()

        gpu_stall_us = start_ev.elapsed_time(end_ev) * 1000
        total_gpu_stall_us += gpu_stall_us

        if fd is not None:
            tw0 = time.perf_counter()
            nwrite = os.pwritev(fd, [io_buf], file_off)
            if nwrite != block_size:
                raise OSError(f"short pwritev: {nwrite} != {block_size}")
            total_ssd_write_us += (time.perf_counter() - tw0) * 1_000_000

        latencies.append((time.perf_counter() - t0) * 1_000_000)

    if fd is not None:
        os.fsync(fd)
        os.close(fd)

    _free_host_buffer(libnuma, cudart, host_ptr, alloc_size)

    for lat in latencies:
        print(f"{lat:.2f}")
    print(f"GPU_STALL:{total_gpu_stall_us:.2f}")
    print(f"SSD_WRITE:{total_ssd_write_us:.2f}")


if __name__ == "__main__":
    main()
