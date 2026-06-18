# NUMA-Aware KV Cache Restore Benchmark

This directory contains microbenchmarks and current result artifacts for
studying NUMA/PCIe topology effects in SSD-backed KV cache restore.

## Current Claim

The current data supports a narrow claim:

> SSD-backed KV cache restore is topology-sensitive in the full serving path.
> Raw SSD reads and CPU-only restore do not show meaningful NUMA penalties on
> this A800 server, but pageable GPU restore and concurrent inference reveal
> topology-dependent GPU stall and tail-latency degradation. KV placement and
> staging placement should be topology-aware rather than storage-capacity-only.

Do not claim that remote SSD reads alone or CPU-only concurrent restore are the
main bottleneck. Experiments A/B/C are negative controls for those stronger
claims.

## Testbed

The current artifacts were collected on a dual-socket A800 server:

```text
NUMA node 0: CPUs 0-63, GPUs 0-3, no NVMe
NUMA node 1: CPUs 64-127, GPUs 4-7, NVMe /dev/nvme0n1 and /dev/nvme1n1
```

This asymmetric topology can compare node1 SSD restore paths into node0/node1
CPU buffers and GPUs. It cannot evaluate a symmetric "SSD on both sockets"
placement policy.

## Current Artifacts

Only the directories below are current evidence. Older motivation runs and
superseded reports have been removed.

| Directory | Experiment | Current conclusion |
|---|---|---|
| `results_exp_a_raw_io_20260617_223511/` | Raw fio O_DIRECT reads | remote/local P99 `0.93-1.07x`; no SSD-only gap |
| `results_exp_bc_cpu_restore_20260616_153232/` | CPU restore and concurrent CPU restore | P99 difference usually `<3%`; CPU-only hypothesis not supported |
| `results_exp_d_pageable_20260617_223647/` | SSD -> pageable CPU buffer -> GPU | GPU stall worst/all-local `1.59-1.67x`; strongest topology evidence |
| `results_exp_d_pinned_20260618_015758/` | SSD -> pinned CPU buffer -> GPU | topology gap shrinks to `1.01-1.07x`; supports staging/copy/cache-coherence mechanism |
| `results_exp_e_inference_sync_20260618_011756/` | inference plus restore storm | inference P99 up to `+27.7%`, P999 up to `+304.8%` |
| `results_hierarchy_h1h2_complete_20260618_063600/` | DRAM <-> HBM read/evict | complete 128-row sweep; pageable concurrent H2D GPU-stall gap up to `3.49x`; pinned GPU-stall gap mostly `<=1.15x` |
| `results_hierarchy_h3_basic_20260618_060934/` | HBM -> DRAM -> SSD spill | pinned spill P99 worst/best `1.20-1.63x` |
| `results_eviction_r1_affinity_hbm_20260618_081000/` | R1 single-process rank-like HBM eviction | lane-affinity-fixed GPU stall gap `1.10-1.17x` |
| `results_eviction_r1_affinity_spill_small_20260618_081000/` | R1 single-process rank-like spill | lane-affinity-fixed spill P99 gap `1.15-1.44x` |
| `results_eviction_r2_hbm_full_20260618_073000/` | R2 multi-GPU rank-like HBM eviction | multi-GPU GPU stall gap up to `1.81x` |
| `results_eviction_r2_spill_node1_small_20260618_073000/` | R2 multi-GPU rank-like spill | node1-only spill P99 gap up to `1.85x` |

The detailed narrative and exact tables live in
`CURRENT_EXPERIMENT_RECORD.md`.

## Files

```text
benchmark.py              # Experiments A/B/C/D
_restore_worker.py        # CPU O_DIRECT restore worker
_gpu_restore_worker.py    # SSD -> host buffer -> GPU worker
_inference_stress.py      # Experiment E controller
_restore_storm_worker.py  # Experiment E restore worker
_dma_stress.py            # Pure GPU DMA stress helper
hierarchy_benchmark.py    # HBM/DRAM/SSD hierarchy follow-up runner
_hierarchy_worker.py      # Worker for DRAM<->HBM and spill tests
eviction_concurrency_benchmark.py
                          # Realistic eviction concurrency runner
_eviction_stream_worker.py
                          # Single-process multi-CUDA-stream eviction worker
plot_results.py           # Basic plots for A/B/C/D CSVs
run_all.sh                # Generic A/B/C/D runner
run_exp_e_small_gemm.sh   # Current Experiment E runner
REMOTE_RUNBOOK.md         # Remote A800 run commands
CURRENT_EXPERIMENT_RECORD.md
EXPERIMENT_SUMMARY_TEMPLATE.md
                          # Template for adding consistent experiment summaries
```

## Run Commands

Use the repository virtual environment; do not use system `python3`.

Probe topology:

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py --probe
```

Raw SSD IO:

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp A \
  --bs 1m,4m \
  --num-blocks 256 \
  --output tools/numa_kv_benchmark/results_exp_a_raw_io_$(date +%Y%m%d_%H%M%S)
```

GPU restore, pageable:

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pageable \
  --output tools/numa_kv_benchmark/results_exp_d_pageable_$(date +%Y%m%d_%H%M%S)
```

GPU restore, pinned ablation:

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pinned \
  --output tools/numa_kv_benchmark/results_exp_d_pinned_$(date +%Y%m%d_%H%M%S)
```

Inference plus restore storm:

```bash
OUT=tools/numa_kv_benchmark/results_exp_e_inference_sync_$(date +%Y%m%d_%H%M%S) \
  bash tools/numa_kv_benchmark/run_exp_e_small_gemm.sh
```

HBM/DRAM hierarchy complete basic sweep:

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode dram_to_hbm,hbm_to_dram \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,8 \
  --memory-mode pageable,pinned \
  --output tools/numa_kv_benchmark/results_hierarchy_h1h2_$(date +%Y%m%d_%H%M%S)
```

`--streams` is the number of concurrent worker processes. Each worker owns one
CUDA stream, binds to one CPU from the selected CPU NUMA node, and copies the
same block size for `--num-blocks` iterations.

DRAM spill tests need `--test-dir` on the target SSD filesystem:

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,4 \
  --memory-mode pinned \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_hierarchy \
  --output tools/numa_kv_benchmark/results_hierarchy_spill_$(date +%Y%m%d_%H%M%S)
```

Realistic eviction concurrency follow-up:

```bash
.venv/bin/python tools/numa_kv_benchmark/eviction_concurrency_benchmark.py \
  --shape single_process,multi_gpu \
  --mode hbm_to_dram,hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 64 \
  --concurrency 1,4 \
  --memory-mode pinned \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_eviction_concurrency \
  --output tools/numa_kv_benchmark/results_eviction_concurrency_$(date +%Y%m%d_%H%M%S)
```

`single_process` models one rank on one GPU with multiple CUDA streams / IO
lanes. In current code, each lane pins itself to one CPU from the selected CPU
NUMA node through `--cpu-ids`. `multi_gpu` models multiple rank-like processes,
one per GPU.

## Important Limitations

- The machine has NVMe only on NUMA node 1, so conclusions are for an
  asymmetric topology.
- Experiments A/B/C use fio or synchronous `preadv(O_DIRECT)`, not LMCache's
  production IO stack.
- Experiment E is a controlled kernel-stress benchmark, not full vLLM serving.
- H1/H2 hierarchy results use aggregate CUDA event GPU stall as the primary
  copy-path metric. Wall-clock P99 also includes process scheduling and CPU
  runtime noise, especially in multi-worker runs.
- H3 spill P99 includes D2H plus `pwritev(O_DIRECT)` latency per block, but the
  final `fsync` is outside per-block latency. Treat it as an O_DIRECT spill
  path microbenchmark, not durable end-to-end serving latency.
- The current evidence focuses on SSD-backed restore. A full HBM/DRAM/SSD KV
  hierarchy claim now has basic HBM <-> DRAM and spill microbench evidence, but
  still needs repeated runs and mixed serving-style stress:
  - Repeat DRAM hit read, HBM eviction, and DRAM spill for variance.
  - Add mixed restore + eviction + inference storm.
- Follow-up work should add real vLLM/LMCache eviction/restore tests with TTFT,
  TPOT, restore/eviction P99, and GPU idle/stall metrics.
