#!/usr/bin/env python3
"""Pure DMA multi-GPU UPI contention test. No SSD — measures DMA stall only."""
import ctypes
import os
import sys
import torch

BS = 16 * 1024 * 1024
NB = 64


def run(gpu_id: int, buffer_node: int):
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    stream = torch.cuda.Stream(device=device)

    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((BS + pagesize - 1) // pagesize) * pagesize

    libnuma = ctypes.CDLL("libnuma.so.1")
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    ptr = libnuma.numa_alloc_onnode(alloc_size, buffer_node)
    if not ptr:
        raise MemoryError("numa_alloc_onnode failed")

    libcudart = ctypes.CDLL("libcudart.so.12")
    libcudart.cudaHostRegister.restype = ctypes.c_int
    libcudart.cudaHostRegister.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    libcudart.cudaHostRegister(ptr, alloc_size, 0)

    cpu_buf = (ctypes.c_byte * alloc_size).from_address(ptr)
    gpu_buf = torch.zeros(BS, dtype=torch.uint8, device=device)
    host_tensor = torch.frombuffer(cpu_buf, dtype=torch.uint8, count=BS)

    # Touch buffer to ensure pages are populated on target node
    for off in range(0, BS, 4096):
        cpu_buf[off] = 0x42

    total_stall = 0.0
    for _ in range(NB):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            s.record()
            gpu_buf.copy_(host_tensor, non_blocking=True)
            e.record()
        torch.cuda.synchronize()
        total_stall += s.elapsed_time(e) * 1000  # ms -> us

    libcudart.cudaHostUnregister(ptr)
    print(f"GPU_STALL:{total_stall:.2f}")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
