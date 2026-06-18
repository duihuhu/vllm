#!/usr/bin/env python3
"""
Quick plotting script for NUMA KV benchmark results.
Produces publication-quality PDF figures.

Usage:
    .venv/bin/python tools/numa_kv_benchmark/plot_results.py --input results_20250101_120000/
    .venv/bin/python tools/numa_kv_benchmark/plot_results.py --input results/ --prefix my_experiment
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            # Convert numeric fields
            for key in ("block_size_bytes", "num_blocks", "num_streams",
                        "total_bytes", "duration_sec", "throughput_mbps",
                        "p50_us", "p90_us", "p99_us", "p999_us",
                        "ssd_numa_node", "cpu_numa_node", "buffer_numa_node",
                        "gpu_numa_node", "gpu_id",
                        "iodepth", "num_jobs"):
                if key in row and row[key] not in (None, ""):
                    try:
                        row[key] = float(row[key])
                    except (ValueError, TypeError):
                        pass
            # Boolean fields
            for key in ("is_local_numa", "is_all_local"):
                if key in row:
                    row[key] = row[key].lower() in ("true", "1", "yes")
        rows.append(row)
    return rows


def plot_raw_io(results: list[dict], output_dir: str, prefix: str):
    """Figure: Raw SSD bandwidth vs block size, local vs remote NUMA."""
    if not HAS_MPL:
        return
    # Group by (num_jobs, iodepth, ssd_numa_node) for a single iodepth=1 view
    subset = [r for r in results if r.get("iodepth") == 1]
    if not subset:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    # For now, just show throughput vs block_size for each job count
    for nj in sorted(set(r["num_jobs"] for r in subset)):
        pts = sorted([r for r in subset if r["num_jobs"] == nj],
                     key=lambda x: x["block_size_bytes"])
        if not pts:
            continue
        xs = [p["block_size_bytes"] / (1024 * 1024) for p in pts]  # MB
        ys = [p["throughput_mbps"] for p in pts]
        ax.plot(xs, ys, "o-", label=f"jobs={nj}")

    ax.set_xlabel("Block Size (MB)")
    ax.set_ylabel("Throughput (MB/s)")
    ax.set_title("Raw SSD Random Read (O_DIRECT, iodepth=1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_raw_io.pdf"), dpi=150)
    plt.close(fig)


def plot_cpu_restore_heatmap(results: list[dict], output_dir: str, prefix: str):
    """Figure: P99 latency heatmap — (ssd_node, cpu_node) for fixed block size."""
    if not HAS_MPL:
        return

    # Find most common block size
    bs_counts = defaultdict(int)
    for r in results:
        bs_counts[r["block_size_bytes"]] += 1
    if not bs_counts:
        return
    best_bs = max(bs_counts, key=bs_counts.get)

    subset = [r for r in results if r["block_size_bytes"] == best_bs]

    # Build matrix: rows=cpu_node, cols=ssd_node (when buf_node == cpu_node)
    subset_buf_local = [r for r in subset
                        if r.get("cpu_numa_node") == r.get("buffer_numa_node")]
    nodes = sorted(set(r["ssd_numa_node"] for r in subset_buf_local) |
                   set(r["cpu_numa_node"] for r in subset_buf_local))
    n = len(nodes)
    if n < 2:
        return

    matrix_p99 = np.zeros((n, n))
    for r in subset_buf_local:
        row = nodes.index(int(r["cpu_numa_node"]))
        col = nodes.index(int(r["ssd_numa_node"]))
        matrix_p99[row, col] = r["p99_us"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix_p99, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"SSD-{nodes[i]}" for i in range(n)])
    ax.set_yticklabels([f"CPU-{nodes[i]}" for i in range(n)])
    ax.set_xlabel("SSD NUMA Node")
    ax.set_ylabel("CPU Thread NUMA Node")

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = matrix_p99[i, j]
            color = "white" if val > matrix_p99.max() * 0.7 else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=color, fontsize=10)

    ax.set_title(f"P99 KV Restore Latency (us) — {int(best_bs/1024)}KB blocks")
    fig.colorbar(im, ax=ax, label="P99 Latency (us)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_cpu_restore_heatmap.pdf"), dpi=150)
    plt.close(fig)


def plot_concurrent_stress(results: list[dict], output_dir: str, prefix: str):
    """Figure: P50/P99 latency vs concurrency, local vs remote NUMA."""
    if not HAS_MPL:
        return

    local = [r for r in results if r.get("is_local_numa") is True]
    remote = [r for r in results if r.get("is_local_numa") is False]

    if not local and not remote:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for label, subset, ax in [("P50", local, axes[0]), ("P99", remote, axes[1])]:
        pass  # reorganize below

    # Actually plot P50 and P99 side by side
    ax1, ax2 = axes[0], axes[1]

    for label, data, color in [("Local NUMA", local, "#2ecc71"),
                                ("Remote NUMA", remote, "#e74c3c")]:
        if not data:
            continue
        # Group by concurrency level
        by_conc = defaultdict(list)
        for r in data:
            by_conc[r["num_streams"]].append(r)

        concs = sorted(by_conc.keys())
        p50s = [np.mean([r["p50_us"] for r in by_conc[c]]) for c in concs]
        p99s = [np.mean([r["p99_us"] for r in by_conc[c]]) for c in concs]

        ax1.plot(concs, p50s, "o-", color=color, label=label)
        ax2.plot(concs, p99s, "s--", color=color, label=label)

    ax1.set_xlabel("Concurrent Streams")
    ax1.set_ylabel("P50 Latency (us)")
    ax1.set_title("P50 vs Concurrency")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Concurrent Streams")
    ax2.set_ylabel("P99 Latency (us)")
    ax2.set_title("P99 vs Concurrency")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("KV Restore Latency Under Concurrent Load")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_concurrent.pdf"), dpi=150)
    plt.close(fig)


def plot_gpu_restore(results: list[dict], output_dir: str, prefix: str):
    """Figure: GPU stall time, local vs remote NUMA configs."""
    if not HAS_MPL:
        return

    local = [r for r in results if r.get("is_all_local") is True]
    remote = [r for r in results if r.get("is_all_local") is False]

    if not local and not remote:
        return

    fig, ax = plt.subplots(figsize=(6, 4))

    x_labels = []
    local_stalls = []
    remote_stalls = []

    for bs in sorted(set(r["block_size_bytes"] for r in results)):
        loc = [r for r in local if r["block_size_bytes"] == bs]
        rem = [r for r in remote if r["block_size_bytes"] == bs]
        x_labels.append(f"{int(bs/1024)}KB")
        local_stalls.append(np.mean([r.get("gpu_stall_total_us", 0) for r in loc]) if loc else 0)
        remote_stalls.append(np.mean([r.get("gpu_stall_total_us", 0) for r in rem]) if rem else 0)

    x = range(len(x_labels))
    w = 0.35
    ax.bar([i - w/2 for i in x], local_stalls, w, label="All-local NUMA", color="#2ecc71")
    ax.bar([i + w/2 for i in x], remote_stalls, w, label="Cross-NUMA", color="#e74c3c")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("KV Block Size")
    ax.set_ylabel("Total GPU Stall Time (us)")
    ax.set_title("GPU Stall Time: Local vs Cross-NUMA KV Restore")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_gpu_stall.pdf"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True,
                        help="Directory with CSV results")
    parser.add_argument("--prefix", "-p", default="numa_kv",
                        help="Output filename prefix")
    parser.add_argument("--output", "-o", default="",
                        help="Output directory (default: same as --input)")
    args = parser.parse_args()

    if not HAS_MPL:
        print("matplotlib not installed. Install with: pip install matplotlib")
        return

    input_dir = args.input
    output_dir = args.output or input_dir
    prefix = args.prefix

    # Load all CSVs
    all_data = {}
    for fname in os.listdir(input_dir):
        if fname.endswith(".csv"):
            name = fname.replace(".csv", "")
            all_data[name] = load_csv(os.path.join(input_dir, fname))

    # Plot each experiment type
    if "raw_io" in all_data:
        plot_raw_io(all_data["raw_io"], output_dir, prefix)
        print(f"  -> {prefix}_raw_io.pdf")

    if "cpu_restore" in all_data:
        plot_cpu_restore_heatmap(all_data["cpu_restore"], output_dir, prefix)
        print(f"  -> {prefix}_cpu_restore_heatmap.pdf")

    if "concurrent" in all_data:
        plot_concurrent_stress(all_data["concurrent"], output_dir, prefix)
        print(f"  -> {prefix}_concurrent.pdf")

    if "gpu_restore" in all_data:
        plot_gpu_restore(all_data["gpu_restore"], output_dir, prefix)
        print(f"  -> {prefix}_gpu_stall.pdf")

    print("\nDone.")


if __name__ == "__main__":
    main()
