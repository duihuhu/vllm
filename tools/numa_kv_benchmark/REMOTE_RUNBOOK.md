# Remote Experiment Runbook

This note records the remote machine, container, repository layout, and the
current run commands for the NUMA KV cache benchmark.

## Remote Access

SSH profile from `.vscode/sftp.json`:

```bash
ssh -i /Users/gaofz/.ssh/id_rsa root@182.43.57.115
```

Observed host:

```text
hostname: pm-b024
```

## Container

The benchmark is run inside the Docker container named `vllm`:

```bash
docker exec -it vllm bash
```

For one-shot commands from the local machine:

```bash
ssh -i /Users/gaofz/.ssh/id_rsa root@182.43.57.115 \
  "docker exec vllm bash -lc 'cd /workspace/vllm-mem; <command>'"
```

## Repository And Python Environment

Inside the container:

```bash
cd /workspace/vllm-mem
.venv/bin/python -V
```

Observed environment:

```text
repo: /workspace/vllm-mem
branch: topaware
python: Python 3.12.13
torch: 2.11.0+cu129
cuda_available: True
cuda_devices: 8
```

Use `.venv/bin/python` for Python commands.

## Topology

Topology from `tools/numa_kv_benchmark/benchmark.py --probe`:

```text
NUMA nodes: 2
Node 0: 64 CPUs, GPU 0/1/2/3, no NVMe
Node 1: 64 CPUs, NVMe /dev/nvme0n1 and /dev/nvme1n1, GPU 4/5/6/7
```

The machine is asymmetric: NVMe SSDs are attached only to NUMA node 1.

## Benchmark Directory

```bash
cd /workspace/vllm-mem
cd tools/numa_kv_benchmark
```

Main files:

```text
benchmark.py              # Experiments A/B/C/D
_restore_worker.py        # CPU O_DIRECT restore worker
_gpu_restore_worker.py    # SSD -> CPU -> GPU worker
_inference_stress.py      # Experiment E runner
_restore_storm_worker.py  # Experiment E restore storm worker
hierarchy_benchmark.py    # HBM/DRAM/SSD hierarchy runner
eviction_concurrency_benchmark.py
                          # Rank-like eviction concurrency runner
plot_results.py           # Basic plotting for A/B/C/D
```

Recommended result directory patterns:

```text
tools/numa_kv_benchmark/results_exp_a_raw_io_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_exp_d_pageable_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_exp_d_pinned_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_exp_e_inference_sync_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_hierarchy_h1h2_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_hierarchy_h3_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_eviction_r1_affinity_hbm_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_eviction_r1_affinity_spill_small_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_eviction_r2_hbm_full_<YYYYMMDD_HHMMSS>/
tools/numa_kv_benchmark/results_eviction_r2_spill_node1_small_<YYYYMMDD_HHMMSS>/
```

## Current Artifacts

The local benchmark directory keeps only the current evidence artifacts:

```text
results_exp_a_raw_io_20260617_223511/
results_exp_bc_cpu_restore_20260616_153232/
results_exp_d_pageable_20260617_223647/
results_exp_d_pinned_20260618_015758/
results_exp_e_inference_sync_20260618_011756/
results_hierarchy_h1h2_complete_20260618_063600/
results_hierarchy_h3_basic_20260618_060934/
results_eviction_r1_affinity_hbm_20260618_081000/
results_eviction_r1_affinity_spill_small_20260618_081000/
results_eviction_r2_hbm_full_20260618_073000/
results_eviction_r2_spill_node1_small_20260618_073000/
```

## Useful Commands

Probe topology:

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py --probe
```

Run Exp A raw IO:

```bash
OUT=tools/numa_kv_benchmark/results_exp_a_raw_io_$(date +%Y%m%d_%H%M%S)
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp A \
  --bs 1m,4m \
  --num-blocks 256 \
  --output "$OUT"
```

Run Exp D pageable:

```bash
OUT=tools/numa_kv_benchmark/results_exp_d_pageable_$(date +%Y%m%d_%H%M%S)
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pageable \
  --output "$OUT"
```

Run Exp D pinned ablation:

```bash
OUT=tools/numa_kv_benchmark/results_exp_d_pinned_$(date +%Y%m%d_%H%M%S)
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pinned \
  --output "$OUT"
```

Run Exp E inference plus restore storm:

```bash
OUT=tools/numa_kv_benchmark/results_exp_e_inference_sync_$(date +%Y%m%d_%H%M%S) \
  bash tools/numa_kv_benchmark/run_exp_e_small_gemm.sh
```
