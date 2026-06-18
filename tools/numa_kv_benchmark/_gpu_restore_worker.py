#!/usr/bin/env python3
"""
GPU restore worker — executes SSD -> CPU -> GPU transfer with CUDA event timing.

Outputs per-block latency to stdout, and GPU stall time as "GPU_STALL:<us>".

Called by benchmark.py via numactl for NUMA binding control.

Memory modes:
  - pageable (default): numa_alloc_onnode only. GPU DMA goes through CUDA's
    internal staging buffer. This is the PRODUCTION-REALISTIC path.
  - pinned: numa_alloc_onnode + cudaHostRegister. GPU DMA reads directly
    from the NUMA-placed buffer.
"""

import argparse
import ctypes
import os
import sys
import time


def _load_cudart():
    for name in ("libcudart.so.12", "libcudart.so.1", "libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("Cannot find libcudart")


def _touch(ptr: int, block_size: int, mode: str) -> None:
    """Force CPU to walk the buffer, simulating KV processing."""
    stride = 4096
    total = 0
    if mode == "sum":
        for off in range(0, block_size, stride):
            total ^= ctypes.c_uint8.from_address(ptr + off).value
    elif mode == "memmove":
        ctypes.memmove(ptr, ptr, block_size)
    elif mode == "page_sum":
        for off in range(0, block_size, stride):
            total ^= ctypes.c_uint8.from_address(ptr + off).value
            if off + 64 < block_size:
                total ^= ctypes.c_uint8.from_address(ptr + off + 64).value
    if total == -1:
        print("", end="")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--buffer-node", type=int, default=0)
    parser.add_argument("--touch-buffer", type=str, default="sum",
                        choices=["none", "sum", "memmove", "page_sum"],
                        help="Post-read CPU buffer touch mode (default: sum)")
    parser.add_argument("--memory-mode", type=str, default="pageable",
                        choices=["pageable", "pinned"],
                        help="Host memory mode: pageable (production) or pinned")
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f"cuda:{args.gpu_id}")
    stream = torch.cuda.Stream(device=device)

    block_size = args.block_size
    num_blocks = args.num_blocks

    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((block_size + pagesize - 1) // pagesize) * pagesize

    # Allocate on target NUMA node
    libnuma = ctypes.CDLL("libnuma.so.1")
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    cpu_ptr = libnuma.numa_alloc_onnode(alloc_size, args.buffer_node)
    if not cpu_ptr:
        raise MemoryError("numa_alloc_onnode returned NULL")

    libcudart = None
    if args.memory_mode == "pinned":
        try:
            libcudart = _load_cudart()
            libcudart.cudaHostRegister.restype = ctypes.c_int
            libcudart.cudaHostRegister.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            ret = libcudart.cudaHostRegister(cpu_ptr, alloc_size, 0)
            if ret != 0:
                raise RuntimeError(f"cudaHostRegister returned {ret}")
        except Exception as e:
            raise RuntimeError(f"cudaHostRegister failed: {e}") from e
    # pageable mode: skip cudaHostRegister entirely

    cpu_buf = (ctypes.c_byte * alloc_size).from_address(cpu_ptr)
    gpu_buf = torch.zeros(block_size, dtype=torch.uint8, device=device)
    host_tensor = torch.frombuffer(cpu_buf, dtype=torch.uint8, count=block_size)

    fd = os.open(args.filename, os.O_RDONLY | os.O_DIRECT)
    file_size = os.lseek(fd, 0, os.SEEK_END)

    # Warmup: single unmeasured pread+copy to prime FTL / CUDA driver state
    _ = os.preadv(fd, [cpu_buf], block_size * 0)
    if args.touch_buffer != "none":
        _touch(cpu_ptr, block_size, args.touch_buffer)
    with torch.cuda.stream(stream):
        gpu_buf.copy_(host_tensor, non_blocking=True)
    torch.cuda.synchronize()

    latencies = []
    total_gpu_stall_us = 0.0

    for i in range(num_blocks):
        offset = (i * block_size) % max(file_size - block_size, 1)

        t0 = time.perf_counter()
        nread = os.preadv(fd, [cpu_buf], offset)

        if args.touch_buffer != "none":
            _touch(cpu_ptr, block_size, args.touch_buffer)

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        with torch.cuda.stream(stream):
            start_ev.record()
            gpu_buf.copy_(host_tensor, non_blocking=True)
            end_ev.record()

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        gpu_stall_us = start_ev.elapsed_time(end_ev) * 1000
        total_gpu_stall_us += gpu_stall_us
        lat_us = (t1 - t0) * 1_000_000
        latencies.append(lat_us)

    os.close(fd)

    if libcudart is not None:
        try:
            libcudart.cudaHostUnregister(cpu_ptr)
        except Exception:
            pass

    for lat in latencies:
        print(f"{lat:.2f}")
    print(f"GPU_STALL:{total_gpu_stall_us:.2f}")


if __name__ == "__main__":
    main()
