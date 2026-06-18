#!/usr/bin/env python3
"""
Restore storm worker for Experiment E.

Production-realistic KV restore: pageable pool -> staging -> GPU.
Called via numactl for NUMA binding of the CPU thread.
"""
import argparse
import ctypes
import os
import time

import torch


def _load_cudart():
    for name in ("libcudart.so.12", "libcudart.so.1", "libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("Cannot find libcudart")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--pageable-node", type=int, default=0)
    parser.add_argument("--staging-node", type=int, default=0)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--touch-mode", type=str, default="sum")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Run for this many seconds; 0 uses num-blocks")
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f"cuda:{args.gpu_id}")
    stream = torch.cuda.Stream(device=device)

    block_size = args.block_size
    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((block_size + pagesize - 1) // pagesize) * pagesize

    # ── Allocate pageable KV buffer on target node (NOT pinned) ──
    libnuma = ctypes.CDLL("libnuma.so.1")
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    pageable_ptr = libnuma.numa_alloc_onnode(alloc_size, args.pageable_node)
    if not pageable_ptr:
        raise MemoryError("pageable buffer alloc failed")
    pageable_buf = (ctypes.c_byte * alloc_size).from_address(pageable_ptr)

    # ── Allocate + pin staging buffer ──
    staging_ptr = libnuma.numa_alloc_onnode(alloc_size, args.staging_node)
    if not staging_ptr:
        raise MemoryError("staging buffer alloc failed")

    libcudart = _load_cudart()
    libcudart.cudaHostRegister.restype = ctypes.c_int
    libcudart.cudaHostRegister.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    ret = libcudart.cudaHostRegister(staging_ptr, alloc_size, 0)
    if ret != 0:
        raise RuntimeError(f"cudaHostRegister failed with code {ret}")

    staging_buf = (ctypes.c_byte * alloc_size).from_address(staging_ptr)
    staging_tensor = torch.frombuffer(
        staging_buf, dtype=torch.uint8, count=block_size)
    gpu_buf = torch.zeros(block_size, dtype=torch.uint8, device=device)

    fd = os.open(args.filename, os.O_RDONLY | os.O_DIRECT)
    file_size = os.lseek(fd, 0, os.SEEK_END)

    # Warm up CUDA and storage path before the measured storm.
    warmup_off = args.offset % max(file_size - block_size, 1)
    os.preadv(fd, [pageable_buf], warmup_off)
    ctypes.memmove(staging_ptr, pageable_ptr, block_size)
    with torch.cuda.stream(stream):
        gpu_buf.copy_(staging_tensor, non_blocking=True)
    stream.synchronize()

    latencies = []
    i = 0
    deadline = time.perf_counter() + args.duration if args.duration > 0 else None
    while True:
        if deadline is None:
            if i >= args.num_blocks:
                break
        elif time.perf_counter() >= deadline:
            break

        off = (args.offset + i * block_size) % max(file_size - block_size, 1)

        t0 = time.perf_counter()

        # 1. SSD -> pageable KV buffer
        os.preadv(fd, [pageable_buf], off)

        # 2. CPU memcpy: pageable -> pinned staging
        ctypes.memmove(staging_ptr, pageable_ptr, block_size)

        # 3. GPU DMA: staging -> GPU, synchronized so latency means H2D complete.
        with torch.cuda.stream(stream):
            gpu_buf.copy_(staging_tensor, non_blocking=True)
        stream.synchronize()

        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1_000_000)
        i += 1

    os.close(fd)

    try:
        libcudart.cudaHostUnregister(staging_ptr)
    except Exception:
        pass

    for lat in latencies:
        print(f"{lat:.2f}")


if __name__ == "__main__":
    main()
