#!/usr/bin/env python3
"""
KV restore worker — executes CPU-mediated SSD reads with O_DIRECT and
outputs per-block completion latencies (microseconds) to stdout.

Called by benchmark.py via numactl for NUMA binding control.
"""

import argparse
import ctypes
import os
import time


def allocate_on_node(size: int, node: int) -> memoryview:
    """Allocate page-aligned buffer on a specific NUMA node."""
    pagesize = os.sysconf("SC_PAGESIZE")
    alloc_size = ((size + pagesize - 1) // pagesize) * pagesize

    # Try libnuma
    try:
        lib = ctypes.CDLL("libnuma.so.1")
        lib.numa_alloc_onnode.restype = ctypes.c_void_p
        lib.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
        ptr = lib.numa_alloc_onnode(alloc_size, node)
        if ptr:
            buf = (ctypes.c_byte * alloc_size).from_address(ptr)
            return memoryview(buf)[:size]
    except Exception:
        pass

    # Fallback: regular mmap
    import mmap
    buf = mmap.mmap(-1, alloc_size)
    return memoryview(buf)[:size]


def touch_buffer(buf_ptr: int, block_size: int, mode: str) -> None:
    """Force CPU to walk the buffer, simulating KV decompression / metadata touch.

    When the buffer is on a remote NUMA node, this amplifies the cross-socket
    penalty that a bare pread (DMA-only) hides.
    """
    if mode == "none":
        return

    stride = 4096
    total = 0

    if mode == "sum":
        for off in range(0, block_size, stride):
            total ^= ctypes.c_uint8.from_address(buf_ptr + off).value
    elif mode == "memmove":
        ctypes.memmove(buf_ptr, buf_ptr, block_size)
    elif mode == "page_sum":
        for off in range(0, block_size, stride):
            total ^= ctypes.c_uint8.from_address(buf_ptr + off).value
            if off + 64 < block_size:
                total ^= ctypes.c_uint8.from_address(buf_ptr + off + 64).value
    else:
        for off in range(0, block_size, stride):
            total ^= ctypes.c_uint8.from_address(buf_ptr + off).value

    if total == -1:
        print("", end="")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--buffer-node", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0,
                        help="Offset in bytes into the file to start reading from")
    parser.add_argument("--touch-buffer", type=str, default="sum",
                        choices=["none", "sum", "memmove", "page_sum"],
                        help="Post-read CPU buffer touch mode (default: sum)")
    args = parser.parse_args()

    block_size = args.block_size
    num_blocks = args.num_blocks

    # Allocate aligned buffer on specified NUMA node
    buf = allocate_on_node(block_size, args.buffer_node)
    buf_ptr = ctypes.addressof(ctypes.c_byte.from_buffer(buf))

    # Open file with O_DIRECT to bypass page cache
    fd = os.open(args.filename, os.O_RDONLY | os.O_DIRECT)
    file_size = os.lseek(fd, 0, os.SEEK_END)

    # Warmup: single unmeasured pread to prime FTL / buffer-cache state
    _ = os.preadv(fd, [buf], args.offset)

    latencies = []
    for i in range(num_blocks):
        offset = args.offset + (i * block_size) % max(file_size - block_size, 1)

        t0 = time.perf_counter()
        nread = os.preadv(fd, [buf], offset)
        if nread != block_size:
            pass
        touch_buffer(buf_ptr, block_size, args.touch_buffer)
        t1 = time.perf_counter()

        lat_us = (t1 - t0) * 1_000_000
        latencies.append(lat_us)

    os.close(fd)

    # Output one latency per line
    for lat in latencies:
        print(f"{lat:.2f}")


if __name__ == "__main__":
    main()
