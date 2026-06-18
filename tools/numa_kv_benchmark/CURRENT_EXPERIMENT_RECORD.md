# NUMA-Aware KV Cache 实验记录与结论

本文档记录当前 `tools/numa_kv_benchmark` 下各组实验的配置、场景设置、测试方式、结果、分析和结论边界。

## 0. 总体判断

当前 topic **条件成立**，但需要收窄表述。

不应表述为：

> Remote SSD KV restore alone causes large P99 degradation.

因为 raw SSD IO 和 CPU-only restore 路径都没有体现明显 NUMA gap。

更准确的表述是：

> 在双路非对称拓扑服务器上，SSD-backed KV cache 的性能不是单纯存储带宽问题；当 restore 路径包含 pageable host KV buffer、CPU staging/copy、GPU DMA，以及与推理并发时，NUMA/topology placement 会显著影响 GPU stall 和推理 tail latency。

最强证据来自 **Experiment D pageable GPU restore**：最新 buffer-node sweep 中，GPU stall 最坏达到 all-local 的 `1.59-1.67x`。最新 pinned ablation 进一步说明该 gap 主要来自 pageable/staging/cache-coherence 路径：切到 pinned host buffer 后，GPU stall 的 topology gap 收敛到 `1.01-1.07x`。Experiment E 同步 H2D 版本进一步说明 restore storm 会传导到 inference kernel tail latency，P99 最高约 `+27.7%`，P999 增长最高约 `+304.8%`。

## 1. 测试环境与拓扑

### 1.1 远端运行环境

- 机器：双路 A800 × 8
- SSH：`root@182.43.57.115`
- Docker container：`vllm`
- 容器内仓库：`/workspace/vllm-mem`
- Python：`/workspace/vllm-mem/.venv/bin/python`
- PyTorch：`2.11.0+cu129`
- CUDA device count：8

### 1.2 NUMA / PCIe 拓扑

通过 `tools/numa_kv_benchmark/benchmark.py --probe` 观察到：

```text
NUMA nodes: 2
Node 0: 64 CPUs, GPU 0/1/2/3, no NVMe
Node 1: 64 CPUs, NVMe /dev/nvme0n1 and /dev/nvme1n1, GPU 4/5/6/7
```

核心特征是 **非对称拓扑**：NVMe SSD 全部在 NUMA node 1。该机器不能测试“node0 SSD vs node1 SSD”的对称 placement policy，只能测试 node1 SSD 到 node0/node1 CPU/GPU/buffer 的路径差异。

## 2. Experiment A：Raw SSD IO

### 2.1 目标

排除 CPU copy、GPU DMA、staging buffer 等因素，单独验证裸 NVMe O_DIRECT 读是否存在明显 NUMA 惩罚。

如果 raw SSD IO 已经存在显著 remote/local gap，那么后续 GPU restore 的问题可能只是存储 DMA 路径本身。如果 raw SSD IO 无 gap，则说明问题更可能来自 CPU staging、cache coherence、GPU DMA 或并发干扰。

### 2.2 场景设置

数据路径：

```text
NVMe(node1) -> DRAM
```

测试中 CPU 线程分别绑定到：

- node0：相对 node1 NVMe 是 remote CPU
- node1：相对 node1 NVMe 是 local CPU

### 2.3 测试方式

使用 `fio`：

- `--direct=1`
- `--ioengine=libaio`
- `--rw=randread`
- CPU 通过 `--cpus_allowed` 绑定

最新重测命令：

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp A \
  --bs 1m,4m \
  --num-blocks 256 \
  --output tools/numa_kv_benchmark/results_exp_a_raw_io_20260617_223511
```

测试矩阵：

| 维度 | 取值 |
|------|------|
| block size | 1MB, 4MB |
| iodepth | 1, 4, 16 |
| num_jobs | 1, 4 |
| CPU node | 0, 1 |
| SSD node | 1 |

资源配置：

| 资源 | 配置 |
|------|------|
| GPU | 不使用 GPU |
| CPU 绑定 | 每个 NUMA node 取前 4 个 CPU，传给 fio `--cpus_allowed` |
| fio jobs | `num_jobs=1,4` |
| fio queue depth | `iodepth=1,4,16` |
| effective streams | `num_jobs × iodepth`，范围 1-64 |
| 每个配置数据量 | `block_size × num_blocks`，本轮 `num_blocks=256` |
| 文件/设备 | 直接读 `/dev/nvme*` block device |

### 2.4 结果

最新结果路径：

```text
tools/numa_kv_benchmark/results_exp_a_raw_io_20260617_223511/raw_io.csv
```

关键结果：

- 数据点：24
- `p99_us` 全部非 0，说明 fio percentile 解析修复生效
- P99 remote/local ratio 范围：`0.93-1.07x`

### 2.5 分析

raw SSD IO 几乎没有 NUMA gap。原因是单个或双个 NVMe 的聚合带宽仍低于 UPI/cross-socket 链路可承载的带宽，裸 DMA 路径不能制造明显瓶颈。

该实验是重要 negative control：它说明后续观察到的 GPU restore gap 不能简单归因于“远端 SSD 慢”。

### 2.6 结论

Experiment A **不支持**“remote SSD read 本身显著变慢”的说法。

但它 **支持** 当前收窄后的 topic：SSD-backed KV restore 的关键问题不在裸存储读，而在完整 restore pipeline 中的 topology interaction。

## 3. Experiment B：CPU-Mediated Single-Stream KV Restore

### 3.1 目标

模拟 KV offload restore 的 CPU-only 路径：O_DIRECT SSD read 到 NUMA-controlled buffer，然后 CPU touch buffer。该实验用于判断 CPU polling、buffer placement、CPU remote access 是否足以带来明显 tail latency gap。

### 3.2 场景设置

数据路径：

```text
NVMe(node1) -> CPU buffer(buf_node) -> CPU(cpu_node) touch
```

核心变量：

| 维度 | 取值 |
|------|------|
| SSD node | 1 |
| CPU node | 0, 1 |
| Buffer node | 0, 1 |
| touch mode | sum, memmove 等 |
| block size | 256KB, 1MB, 4MB 等 |

资源配置：

| 资源 | 配置 |
|------|------|
| GPU | 不使用 GPU |
| worker 数 | 1 个 Python 子进程 |
| CPU 绑定 | 每个配置取目标 `cpu_node` 的前 2 个 CPU，传给 `numactl --physcpubind` |
| buffer 绑定 | `numactl --membind=<buf_node>` + worker 内 `numa_alloc_onnode(buf_node)` |
| IO 模式 | 单 worker、同步 `os.preadv`、`O_DIRECT` |
| 每个配置 block 数 | 默认 `num_blocks=128`，既有实验按具体 run 设置 |
| touch 线程 | 与 worker 同进程同 CPU affinity |

典型配置含义：

| 配置 | 含义 |
|------|------|
| ssd1 + cpu1 + buf1 | 全本地 |
| ssd1 + cpu0 + buf0 | SSD DMA 跨 socket 到 node0，CPU 本地读 node0 buffer |
| ssd1 + cpu1 + buf0 | SSD 本地到 node0 buffer 后，CPU 跨 socket 读 node0 buffer |
| ssd1 + cpu0 + buf1 | SSD 本地写 node1 buffer，CPU 跨 socket 读 node1 buffer |

### 3.3 测试方式

worker：`_restore_worker.py`

关键实现：

- `numactl --physcpubind` 绑定 CPU
- `numactl --membind` 控制内存策略
- `numa_alloc_onnode` 分配 buffer
- `os.preadv(fd, [buf], offset)` 保证 O_DIRECT 读到预分配 buffer
- 每个 block 记录 wall-clock latency
- 首次 warmup pread 不计时

### 3.4 结果

已有完整报告结果显示：

- P50 基本重合
- P99 差异通常 `<3%`
- `memmove` touch 也没有拉开稳定 gap

### 3.5 分析

单流 CPU restore 负载太轻，无法打满 cross-socket 链路。即使增加 CPU touch，SSD 带宽仍是主导因素，UPI 不是瓶颈。

这说明“CPU-only restore 会因为 NUMA remote 产生大 tail latency”这个原始假说不成立。

### 3.6 结论

Experiment B **不支持** CPU-only NUMA penalty 作为核心论点。

它是 negative control：帮助排除“只要 SSD remote 就会慢”的过强解释。

## 4. Experiment C：Concurrent Multi-Stream CPU Restore

### 4.1 目标

验证并发 restore 是否会放大 Experiment B 中不明显的 NUMA gap。原始假说是：单流差异小，但高并发下 remote P99 会明显高于 local P99。

### 4.2 场景设置

数据路径：

```text
N workers:
NVMe(node1) -> CPU buffer(cpu_node) -> CPU touch
```

核心变量：

| 维度 | 取值 |
|------|------|
| concurrency | 1, 2, 4, 8, 16, 32, 64 |
| CPU node | 0, 1 |
| Buffer node | 默认跟 CPU node |
| block size | 4MB 为主 |
| touch mode | sum, memmove |
| NVMe | single NVMe, dual NVMe |

资源配置：

| 资源 | 配置 |
|------|------|
| GPU | 不使用 GPU |
| worker 数 | 等于 `concurrency` / `nstreams` |
| CPU 绑定 | 每个 worker 绑定 1 个 CPU；CPU 来自目标 `cpu_node` |
| CPU 不足策略 | 在同一 NUMA node 内 round-robin 复用 CPU，不静默跨 NUMA node |
| buffer 绑定 | 当前实现中 `buffer_numa_node = cpu_node` |
| IO offset | 每个 worker 使用 `i × block_size × num_blocks` 错开 offset |
| dual NVMe | 开启时后一半 worker 读第二个测试文件 |
| 典型压力 | 最高 64 workers；dual NVMe 32 workers 时聚合约 12.6 GB/s |

### 4.3 测试方式

worker：`_restore_worker.py`

runner：`benchmark.py --exp C`

每个 stream 是独立进程：

- 每个 worker 用不同 offset，避免读同一位置
- parent 进程收集所有 per-block latency
- parent wall-clock time 计算整体吞吐
- CPU 不足时使用同一 NUMA node 内 round-robin，避免静默跨 NUMA node

### 4.4 结果

已有完整报告结果：

- sum touch、memmove touch、dual NVMe、stress-ng 背景争用都没有稳定拉开 gap
- remote/local P99 差异基本 `<3%`
- 手动 dual NVMe 32 流聚合约 `12.6 GB/s` 时，remote vs local wall time 差异约 `0.26%`

### 4.5 分析

即使双盘聚合，存储侧带宽仍低于 UPI 带宽上限。并发增加主要增加 NVMe 排队和 worker 竞争，而不是制造稳定的 NUMA remote penalty。

这直接证伪了早期最强假说：

> CPU-only concurrent KV restore under remote NUMA causes large P99 degradation.

### 4.6 结论

Experiment C **不支持** CPU-only 并发放大假说。

该实验迫使 topic 从“SSD remote placement”转向“完整 GPU/pageable/staging restore path 的 topology effect”。

## 5. Experiment D：End-to-End GPU Restore，Pageable Memory

### 5.1 目标

测量完整 SSD -> CPU -> GPU restore path，并用 CUDA event 统计 GPU copy/stall 时间。该实验是当前 topic 的核心证据。

### 5.2 场景设置

pageable mode 数据路径：

```text
NVMe(node1)
  -> pageable CPU buffer(buf_node)
  -> CPU touch(cpu_node)
  -> CUDA internal staging/copy path
  -> GPU(gpu_node)
```

注意：pageable host memory 不显式 `cudaHostRegister`。PyTorch/CUDA 在 host-to-device copy 时会经过内部 staging 机制，可能触发 CPU copy、cache coherence、PCIe/root complex 交互。

### 5.3 测试方式

worker：`_gpu_restore_worker.py`

runner：`benchmark.py --exp D --memory-mode pageable`

关键实现：

- `numactl --physcpubind` 控制 CPU
- `numactl --membind` 配合 worker 内 `numa_alloc_onnode` 控制 buffer node
- `os.preadv(fd, [cpu_buf], offset)` 读入 NUMA buffer
- `touch_buffer()` 模拟 CPU 侧 KV 处理
- `torch.cuda.Event(enable_timing=True)` 记录 GPU copy stall
- warmup pread + touch + copy 不计时

最新重测命令：

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pageable \
  --output tools/numa_kv_benchmark/results_exp_d_pageable_20260617_223647
```

最新测试矩阵：

| 维度 | 取值 |
|------|------|
| SSD node | 1 |
| CPU node | 0, 1 |
| Buffer node | 0, 1 |
| GPU node | 0, 1 |
| GPU id | node0 使用 GPU0，node1 使用 GPU4 |
| block size | 4MB, 8MB, 16MB, 32MB |
| memory mode | pageable |

共 32 个配置。

资源配置：

| 资源 | 配置 |
|------|------|
| GPU 数 | 每个配置使用 1 张 GPU |
| GPU 选择 | node0 取 GPU0，node1 取 GPU4 |
| CPU 绑定 | 每个配置取目标 `cpu_node` 的前 2 个 CPU |
| worker 数 | 每个配置 1 个 `_gpu_restore_worker.py` 子进程 |
| buffer 绑定 | `buffer_numa_node ∈ {0,1}`，与 `cpu_node` 解耦 |
| 每个配置 block 数 | 256 |
| GPU copy 语义 | 每个 block 后 `torch.cuda.synchronize()`；CUDA event 统计 H2D copy stall |
| warmup | 1 次 pread + touch + H2D copy，不计入统计 |

### 5.4 最新结果

结果路径：

```text
tools/numa_kv_benchmark/results_exp_d_pageable_20260617_223647/gpu_restore.csv
```

按 block size 汇总：

| Block | All-local GPU stall | Worst GPU stall | Worst / Local | Worst config |
|------:|--------------------:|----------------:|--------------:|--------------|
| 4MB | 78,668 us | 125,460 us | 1.59x | cpu0 + buf1 + gpu1 |
| 8MB | 143,413 us | 240,029 us | 1.67x | cpu0 + buf1 + gpu0 |
| 16MB | 302,291 us | 490,284 us | 1.62x | cpu0 + buf1 + gpu0 |
| 32MB | 634,299 us | 1,018,308 us | 1.61x | cpu0 + buf1 + gpu0 |

16MB 关键点：

| 配置 | GPU stall | 相对 all-local |
|------|----------:|---------------:|
| ssd1 + cpu1 + buf1 + gpu1 | 302,291 us | 1.00x |
| ssd1 + cpu0 + buf0 + gpu0 | 375,935 us | 1.24x |
| ssd1 + cpu0 + buf1 + gpu0 | 490,284 us | 1.62x |
| ssd1 + cpu1 + buf0 + gpu1 | 335,324 us | 1.11x |

### 5.5 分析

Buffer-node sweep 提供了关键机制证据。

最坏配置通常是：

```text
SSD node1 + CPU node0 + buffer node1 + GPU node0
```

该路径有几个关键特征：

1. NVMe 到 buffer 是 node1 本地写。
2. CPU 在 node0，需要跨 socket touch/read node1 buffer。
3. GPU0 在 node0，copy 目标 GPU 本地，但源 host buffer 在 node1。
4. pageable copy 路径中可能包含 CUDA 内部 staging 和 CPU/cache coherence 开销。

因此，该实验说明瓶颈不是简单的“GPU 和 SSD 是否同 socket”，而是 **CPU node、buffer node、GPU node 三者组合**。尤其 `cpu0 + buf1` 这类 CPU 跨 socket 读取 pageable buffer 的路径，会显著放大 GPU stall。

### 5.6 结论

Experiment D pageable **强支持** topic。

这是当前最强证据：完整 GPU restore path 中，NUMA/topology placement 能把 GPU stall 放大到约 `1.6x`。

## 6. Experiment D：Pinned Memory Ablation

### 6.1 目标

通过 pinned host memory 消除 pageable 内部 staging copy，验证 Experiment D pageable 的 gap 是否来自 staging/copy/cache coherence，而不是裸 PCIe 距离。

### 6.2 场景设置

pinned mode 数据路径：

```text
NVMe(node1)
  -> pinned CPU buffer(buf_node)
  -> GPU DMA directly reads pinned host buffer
  -> GPU(gpu_node)
```

worker 使用 `cudaHostRegister` 注册 NUMA buffer。

### 6.3 测试方式

runner：

```bash
.venv/bin/python tools/numa_kv_benchmark/benchmark.py \
  --exp D \
  --bs 4m,8m,16m,32m \
  --num-blocks 256 \
  --memory-mode pinned \
  --output tools/numa_kv_benchmark/results_exp_d_pinned_20260618_015758
```

资源配置：

| 资源 | 配置 |
|------|------|
| GPU 数 | 每个配置 1 张 GPU |
| CPU 绑定 | 与 Experiment D pageable 相同 |
| buffer 绑定 | 最新代码支持 `buffer_numa_node` sweep |
| host memory | `numa_alloc_onnode` 后调用 `cudaHostRegister` |
| GPU copy 语义 | 每个 block 同步完成，CUDA event 统计 H2D stall |
| 当前状态 | 已用新版 `buffer_numa_node` sweep 重跑 |

### 6.4 最新结果

结果路径：

```text
tools/numa_kv_benchmark/results_exp_d_pinned_20260618_015758/gpu_restore.csv
```

按 block size 汇总：

| Block | All-local GPU stall | Best GPU stall | Worst GPU stall | Worst / Best |
|------:|--------------------:|---------------:|----------------:|-------------:|
| 4MB | 45,590 us | 45,590 us | 48,596 us | 1.07x |
| 8MB | 89,018 us | 88,882 us | 91,459 us | 1.03x |
| 16MB | 175,906 us | 174,842 us | 177,640 us | 1.02x |
| 32MB | 343,223 us | 343,223 us | 347,593 us | 1.01x |

与最新 pageable sweep 逐配置对比，pinned 显著降低 GPU stall：

| Block | Pageable worst / local | Pinned worst / best | Pinned vs pageable 典型范围 |
|------:|-----------------------:|--------------------:|----------------------------:|
| 4MB | 1.59x | 1.07x | pinned 为 pageable 的 0.37-0.61x |
| 8MB | 1.67x | 1.03x | pinned 为 pageable 的 0.37-0.63x |
| 16MB | 1.62x | 1.02x | pinned 为 pageable 的 0.36-0.60x |
| 32MB | 1.61x | 1.01x | pinned 为 pageable 的 0.34-0.56x |

### 6.5 分析

pinned memory 消除了 pageable path 的内部 staging copy，GPU 可以直接从 pinned host buffer DMA。新版 buffer-node sweep 显示，pin 住 host buffer 后，CPU node、buffer node、GPU node 的组合差异大幅收敛：worst/best 只有 `1.01-1.07x`。

这说明 pageable 下的 `1.59-1.67x` GPU stall gap 不是裸 SSD read、单 GPU PCIe distance 或 CPU-only restore 单独造成的，而主要来自 pageable host memory 路径中的 staging/copy/cache-coherence 开销。在 fail-closed `cudaHostRegister` 和 buffer-node sweep 下，pinned 的核心结论是 **topology gap largely disappears**。

### 6.6 结论

Pinned ablation **支持机制归因**：

- pageable gap 不是简单 PCIe distance
- staging/copy/cache coherence 是关键机制之一；pin memory 后 gap 从 `1.59-1.67x` 收敛到 `1.01-1.07x`
- host memory 类型会显著改变 restore path 的瓶颈；pinned path 的 GPU stall 比 pageable 低约 `1.6-3.0x`

## 7. DMA Stress：Pure GPU DMA

### 7.1 目标

去掉 SSD read 和 CPU staging，只测 GPU 从 NUMA host buffer DMA 的影响，以及多 GPU 并发下 UPI/PCIe 争用。

### 7.2 场景设置

数据路径：

```text
pinned host buffer(buffer_node) -> GPU(gpu_node)
```

无 SSD、无 preadv。

### 7.3 测试方式

worker：`_dma_stress.py`

关键实现：

- `numa_alloc_onnode` 分配 host buffer
- `cudaHostRegister` pin host buffer
- `torch.copy_` 从 host tensor 到 GPU tensor
- CUDA event 统计 GPU stall

资源配置：

| 资源 | 配置 |
|------|------|
| GPU 数 | 单 GPU、4 GPU、8 GPU 变体 |
| CPU/SSD | 不使用 SSD；CPU 只负责分配和初始化 pinned host buffer |
| buffer | 16MB pinned host buffer，按 NUMA node 分配 |
| 每 GPU copy 次数 | 64 次 |
| GPU copy 语义 | 每次 copy 后同步，累计 CUDA event stall |

### 7.4 已有结果

既有报告结果：

| 场景 | 配置 | 结果 |
|------|------|------|
| 单 GPU | GPU0 + buf1 vs GPU4 + buf1 | 约 `1.01x`，几乎无 gap |
| 4 GPU | GPU0-3 + buf1 vs GPU4-7 + buf1 | 约 `1.22x` avg |
| 8 GPU mixed | 4 remote + 4 local | 差异收敛，噪声较大 |

### 7.5 分析

单 GPU DMA 很高效，跨 socket PCIe DMA 本身不是主要问题。但多 GPU 并发时，UPI 和 PCIe/root complex 争用开始显现，且方差较大。

这与最新 Exp D pinned ablation 的结论方向一致：当 pageable staging/copy 不再主导时，单 GPU topology gap 大幅收敛；多 GPU 场景下剩余差异更多来自 UPI/PCIe/root complex 争用。

### 7.6 结论

DMA stress **部分支持** topic：

- 不支持“单 GPU remote DMA 就明显慢”
- 支持“多 GPU / 多 DMA 并发下 topology 会影响 stall”

## 8. Experiment E：Inference + KV Restore Stress（同步 H2D 版本）

### 8.1 目标

验证 restore storm 是否会影响正在运行的推理 kernel，从 microbenchmark 走向更接近生产的并发场景。

该实验回答：

> GPU restore 的 topology effect 是否会传导到 inference tail latency？

### 8.2 场景设置

数据路径：

```text
Inference thread:
GPU kernel loop on inference GPU

Restore storm workers:
NVMe(node1)
  -> pageable KV buffer(pageable_node)
  -> memcpy
  -> pinned staging buffer(staging_node)
  -> GPU DMA(restore_gpu, synchronized per block)
```

当前 small_gemm runner 绑定策略：

- GPU0 inference 绑定 CPU node0
- GPU4 inference 绑定 CPU node1
- restore worker 绑定到 pageable_node 对应 CPU node

### 8.3 测试方式

runner：

```bash
bash tools/numa_kv_benchmark/run_exp_e_small_gemm.sh
```

核心参数：

| 参数 | 取值 |
|------|------|
| kernel | small_gemm |
| GEMM shape | 1024 × 8192 × 1024 FP16 |
| block size | 4MB |
| num_blocks | 64 |
| inference duration | 30s |
| restore storm duration | 26s |
| restore streams | 16, 32 |
| GPU | 0, 4 |
| pageable/staging node | 0 or 1 |

同步 H2D 版本中 `_inference_stress.py` 和 `_restore_storm_worker.py` 增加了：

- restore worker return code 检查，失败时直接报错
- `--inference-cpu-node`，控制推理进程 CPU affinity
- `cudaHostRegister` 失败直接报错，不再静默降级
- restore worker 每个 block 后 `stream.synchronize()`，restore latency 表示 `pread + memcpy + H2D complete`
- `--storm-duration` / `--duration`，让 restore storm 持续覆盖大部分 inference 窗口

资源配置：

| 资源 | 配置 |
|------|------|
| inference GPU 数 | 每个 case 1 张 GPU |
| restore GPU 数 | 每个 case 1 张 GPU，与 inference GPU 相同 |
| GPU 选择 | GPU0 代表 node0，GPU4 代表 node1 |
| inference CPU 绑定 | GPU0 case 绑定 node0；GPU4 case 绑定 node1 |
| restore worker 数 | `n_restore_streams=16` 或 `32` |
| restore CPU 绑定 | 每个 worker 绑定 pageable node 上 1 个 CPU；CPU 不足时 round-robin |
| host buffer | pageable KV buffer 按 `pageable_node` 分配 |
| staging buffer | pinned staging buffer 按 `staging_node` 分配 |
| 每 worker 数据流 | 按 duration 循环执行 4MB block restore |
| baseline | 无 restore storm；CSV 中 baseline 的 `n_restore_streams` 字段为默认值，真实 stream 数以 label 中 `s16/s32` 区分 |

### 8.4 最新结果

结果路径：

```text
tools/numa_kv_benchmark/results_exp_e_inference_sync_20260618_011756/inference_stress.csv
```

P99 相对同 GPU、同 stream baseline 的变化：

| Case | P99 | P99 delta | P999 delta |
|------|----:|----------:|-----------:|
| s16 GPU0 KV0 | 119.1 us | +3.4% | +175.5% |
| s16 GPU0 KV1 | 114.3 us | -0.8% | +175.7% |
| s16 GPU4 KV1 | 123.7 us | +14.8% | +253.6% |
| s16 GPU4 KV0 | 111.3 us | +3.2% | +254.4% |
| s32 GPU0 KV0 | 139.1 us | +26.9% | +256.1% |
| s32 GPU0 KV1 | 114.0 us | +4.0% | +193.5% |
| s32 GPU4 KV1 | 138.1 us | +27.7% | +304.8% |
| s32 GPU4 KV0 | 113.9 us | +5.3% | +258.2% |

restore worker 自身的同步 H2D 完成 latency：

| Case class | Restore P50 | Restore P99 | 样本数级别 |
|------------|------------:|------------:|------------|
| 16 streams | 约 9.6 ms | 约 11.4-11.5 ms | 约 44k samples |
| 32 streams | 约 19.2-19.4 ms | 约 22.1-22.4 ms | 约 45k-47k samples |

### 8.5 分析

Exp E 的结果支持“restore storm 会影响 inference tail latency”，但不能简单解释为 local/remote 二分。

观察：

1. 32 streams 下，同 GPU NUMA node 的 restore storm 最重：GPU0+KV0 为 `+26.9%`，GPU4+KV1 为 `+27.7%`。
2. 远端 KV node 反而较轻：GPU0+KV1 为 `+4.0%`，GPU4+KV0 为 `+5.3%`。
3. 16 streams 下效果较弱但已有趋势：GPU4+KV1 为 `+14.8%`，GPU0+KV0 为 `+3.4%`。
4. P999 在所有 restore case 都明显增加，说明持续 restore storm 会制造 tail jitter。
5. 最新结果说明 Exp E 的核心瓶颈更像 **同 NUMA node PCIe/root complex 或 local DMA 资源争用**，而不是简单 remote NUMA 更差。

Exp E 当前版本中，推理 CPU node 已显式绑定，restore worker 失败不会静默吞掉，staging pin 失败会 fail-closed，并且每个 restore block 都等待 H2D copy 完成。

### 8.6 结论

Experiment E **支持** topic 的生产相关性：

- restore storm 确实会传导到 inference tail latency
- P99 最高约 `+27.7%`
- P999 增长更大，最高约 `+304.8%`

但该实验也提示：优化目标不能只是“remote is bad”或“local is always best”。在非对称拓扑上，最优 placement 需要同时考虑 SSD locality、CPU/buffer locality、GPU locality 和 PCIe/root complex 争用。对 inference 干扰而言，同 node local restore 可能因为共享 PCIe/root complex 而更重。

## 9. 总体证据矩阵

| 实验 | 当前结论 | 对 topic 的支持 |
|------|----------|----------------|
| Exp A raw SSD IO | remote/local P99 `0.93-1.07x` | 不支持 SSD-only gap；支持 negative control |
| Exp B CPU single restore | P99 差异 `<3%` | 不支持 CPU-only gap |
| Exp C CPU concurrent restore | 多变体仍 `<3%` | 证伪并发放大 CPU-only 假说 |
| Exp D pageable GPU restore | GPU stall 最坏 `1.59-1.67x` | 强支持 |
| Exp D pinned ablation | pinned 后 gap 收敛到 `1.01-1.07x` | 支持机制归因 |
| DMA stress | 单 GPU 无 gap，多 GPU 有争用 | 部分支持 |
| Exp E inference + restore | P99 最高 `+27.7%`，P999 最高 `+304.8%` | 支持生产相关性 |
| H1/H2 DRAM↔HBM complete basic | H1 pageable H2D GPU-stall gap 最高 `3.49x`；H2 pageable D2H GPU-stall gap 最高 `1.66x`；pinned GPU-stall 基本收敛 | 支持三层 hierarchy motivation |
| H3 spill basic | pinned spill P99 worst/best `1.20-1.63x` | 支持写回路径也 topology-sensitive |

## 10. 最终可支持的 Claim

推荐 claim：

> SSD-backed KV cache restore is topology-sensitive in the full serving path. Although raw SSD reads and CPU-only restore do not show meaningful NUMA penalties, pageable GPU restore and concurrent inference reveal substantial topology-dependent GPU stall and tail-latency degradation. Therefore, KV placement and staging placement should be topology-aware rather than storage-capacity-only.

中文版本：

> SSD-backed KV cache restore 的性能不是单纯的 SSD 带宽或容量问题。裸 SSD 读和 CPU-only restore 在该 A800 机器上几乎没有 NUMA gap，但当路径进入 pageable GPU restore、CPU staging、GPU DMA，并与推理并发时，NUMA/PCIe topology 会显著影响 GPU stall 和 tail latency。因此，KV placement 与 staging placement 需要 topology-aware，而不能只按容量或 SSD 可用性决策。

## 11. 不应支持的 Claim

以下说法当前数据不支持：

1. Remote SSD read alone causes large P99 degradation.
2. CPU-only KV restore under concurrency causes 2-5x P99 degradation.
3. Local NUMA placement is always optimal.
4. GPU PCIe distance alone explains all observed slowdown.

## 12. 后续建议

### 12.1 现有结论的稳健性

1. 对 Exp D pageable/pinned 做 3-run variance，确认 pageable `1.6x` worst-case 和 pinned `1.01-1.07x` 收敛是否稳定。
2. 补 io_uring restore worker，验证 preadv 结果是否能迁移到生产 IO backend。
3. 如果条件允许，加入 Intel PCM/perf uncore counters，捕获 UPI/IMC/PCIe 侧证据。

### 12.2 HBM/DRAM/SSD 三层 KV cache 需要补的测试

如果论点从 “SSD-backed restore path is topology-sensitive” 扩展为：

> HBM/DRAM/SSD 三层 KV cache hierarchy 都需要 topology-aware placement。

现有 Exp D 覆盖的是 **SSD miss restore**：

```text
SSD -> DRAM/pageable host buffer -> GPU HBM
```

真实三层 cache 还包含 DRAM hit read、HBM eviction、DRAM spill 等路径。当前已补 basic microbench：

```text
results_hierarchy_h1h2_complete_20260618_063600/hierarchy.csv
results_hierarchy_h3_basic_20260618_060934/hierarchy.csv
```

其中 `results_hierarchy_h1h2_complete_20260618_063600/` 是当前保留的完整
128-row H1/H2 sweep。早期 incomplete run 和补点 supplement 已合并到该
complete artifact，清理后不再作为独立证据保留。

这些结果可以作为三层 hierarchy motivation 的初步证据，但还需要 repeated runs 和 mixed storm 来支撑最终 claim。

#### H1：DRAM hit read，host DRAM -> GPU HBM

目标：验证 KV block 已在 DRAM cache 中时，host buffer NUMA 和 GPU NUMA 是否影响 H2D stall。

数据路径：

```text
DRAM host KV buffer(buffer_node) -> GPU HBM(gpu_node)
```

矩阵：

| 维度 | 取值 |
|------|------|
| mode | `dram_to_hbm` |
| CPU node | 0, 1 |
| buffer node | 0, 1 |
| GPU node | 0, 1 |
| memory mode | pageable, pinned |
| block size | 4MB, 16MB |
| concurrent workers (`--streams`) | 1, 8 |
| blocks per worker | 64 |
| rows | `2 CPU × 2 buffer × 2 GPU × 2 memory × 2 block × 2 workers = 64` |

资源与线程/进程设置：

| 资源 | 配置 |
|------|------|
| GPU 选择 | 每个 NUMA GPU node 取第一张 GPU：node0 使用 GPU0，node1 使用 GPU4 |
| worker 数 | `--streams` 表示并发 worker 进程数，不是单进程内多个 CUDA stream |
| CPU 绑定 | 每个 worker 通过 `numactl --physcpubind` 绑定到目标 CPU node 的一个 CPU；多个 worker 在该 node CPU 列表内 round-robin |
| buffer 绑定 | worker 内 `numa_alloc_onnode(buffer_node)` 分配 host buffer；runner 也设置 `numactl --membind=buffer_node` |
| CUDA stream | 每个 worker 内部创建 1 个 `torch.cuda.Stream` |
| copy 语义 | 每个 block 执行 H2D copy 后 `torch.cuda.synchronize()`，CUDA event 统计 copy stall |
| host memory | pageable 或 `cudaHostRegister` pinned；pinned 失败会 fail-closed |

关键指标：

- `gpu_stall_total_us`：所有 worker、所有 block 的 CUDA event copy time 总和，是 H1 的主要 copy-path 指标。
- `p50_us/p90_us/p99_us/p999_us`：每个 block 的 wall-clock copy latency，包含 Python/进程调度等 CPU runtime 噪声。
- `throughput_mbps`：parent wall time 估算，包含进程启动和 PyTorch 初始化，不作为核心结论依据。

用途：如果 DRAM hit 也存在 topology gap，就能说明问题不是 SSD miss 独有，而是 DRAM cache placement 本身也要 topology-aware。

实际运行命令：

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode dram_to_hbm,hbm_to_dram \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,8 \
  --memory-mode pageable,pinned \
  --output tools/numa_kv_benchmark/results_hierarchy_h1h2_complete_20260618_063600
```

Complete 结果：

- `4MB, nstreams=8, pageable`: worst/best GPU stall `3.49x`
- `16MB, nstreams=8, pageable`: worst/best GPU stall `1.72x`
- pinned 下各组 worst/best 约 `1.01-1.07x`

按 GPU stall 汇总：

| Block | Workers | Memory | Best GPU stall | Worst GPU stall | Worst / Best |
|------:|--------:|--------|---------------:|----------------:|-------------:|
| 4MB | 1 | pageable | 22,958 us | 27,245 us | 1.19x |
| 4MB | 8 | pageable | 253,449 us | 884,687 us | 3.49x |
| 16MB | 1 | pageable | 72,172 us | 81,650 us | 1.13x |
| 16MB | 8 | pageable | 1,445,036 us | 2,480,754 us | 1.72x |
| 4MB | 1 | pinned | 11,243 us | 12,047 us | 1.07x |
| 4MB | 8 | pinned | 89,812 us | 92,125 us | 1.03x |
| 16MB | 1 | pinned | 42,997 us | 43,583 us | 1.01x |
| 16MB | 8 | pinned | 344,362 us | 352,867 us | 1.02x |

结论：

H1 支持 DRAM hit read 也具有 topology-sensitive copy stall，尤其 pageable host DRAM 在 8 个并发 worker 下放大明显。Pinned 后 GPU-stall gap 大幅收敛，说明 H2D 的主要 gap 与 pageable staging/copy/cache-coherence 路径相关，而不是简单的 GPU/host PCIe distance。

复现实验入口：

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode dram_to_hbm \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,8 \
  --memory-mode pageable,pinned \
  --output tools/numa_kv_benchmark/results_hierarchy_h1_$(date +%Y%m%d_%H%M%S)
```

#### H2：HBM eviction，GPU HBM -> host DRAM

目标：验证 KV eviction 写回 DRAM 时，D2H copy 是否受 GPU/buffer NUMA placement 影响。

数据路径：

```text
GPU HBM(gpu_node) -> DRAM host KV buffer(buffer_node)
```

矩阵：

| 维度 | 取值 |
|------|------|
| mode | `hbm_to_dram` |
| CPU node | 0, 1 |
| GPU node | 0, 1 |
| buffer node | 0, 1 |
| memory mode | pageable, pinned |
| block size | 4MB, 16MB |
| concurrent workers (`--streams`) | 1, 8 |
| blocks per worker | 64 |
| rows | `2 CPU × 2 buffer × 2 GPU × 2 memory × 2 block × 2 workers = 64` |

资源与线程/进程设置：

| 资源 | 配置 |
|------|------|
| GPU 选择 | node0 使用 GPU0，node1 使用 GPU4 |
| worker 数 | `--streams` 表示并发 worker 进程数；每个 worker 内 1 个 CUDA stream |
| CPU 绑定 | 每个 worker 绑定到目标 CPU node 的一个 CPU |
| buffer 绑定 | `numa_alloc_onnode(buffer_node)` 分配 host destination buffer |
| copy 语义 | 每个 block 执行 D2H copy 后 `torch.cuda.synchronize()`，CUDA event 统计 D2H stall |
| host memory | pageable 或 `cudaHostRegister` pinned；pinned 失败会 fail-closed |

关键指标：

- `gpu_stall_total_us`：D2H CUDA event copy time 总和，是 H2 的主要 copy-path 指标。
- `p50_us/p90_us/p99_us/p999_us`：per-block wall latency，包含 worker 调度、CPU runtime 和 D2H 完成等待。
- `ssd_write_total_us`：H2 中为 0；只在 H3 spill 中使用。

用途：补齐写路径的第一段。当前结果主要是 restore/H2D，不能替代 D2H eviction 结论。

Complete 结果：

- pageable D2H eviction worst/best 约 `1.30-1.66x`
- pinned D2H eviction worst/best 约 `1.08-1.15x`
- 说明 eviction 写回 DRAM 的 pageable 路径也有 topology/争用敏感性，但 pinned 明显收敛。

按 GPU stall 汇总：

| Block | Workers | Memory | Best GPU stall | Worst GPU stall | Worst / Best |
|------:|--------:|--------|---------------:|----------------:|-------------:|
| 4MB | 1 | pageable | 21,446 us | 31,050 us | 1.45x |
| 4MB | 8 | pageable | 208,454 us | 346,913 us | 1.66x |
| 16MB | 1 | pageable | 69,567 us | 106,049 us | 1.52x |
| 16MB | 8 | pageable | 1,505,591 us | 1,960,622 us | 1.30x |
| 4MB | 1 | pinned | 10,818 us | 12,444 us | 1.15x |
| 4MB | 8 | pinned | 87,660 us | 100,266 us | 1.14x |
| 16MB | 1 | pinned | 41,928 us | 47,781 us | 1.14x |
| 16MB | 8 | pinned | 336,353 us | 364,588 us | 1.08x |

结论：

H2 支持 eviction 写回 DRAM 的 D2H copy path 也受 placement 影响。Pageable D2H 在当前 basic sweep 中存在 `1.30-1.66x` GPU-stall gap；pinned 后收敛到 `1.08-1.15x`。这说明写回路径不能只按 DRAM 容量选择目标 buffer，也需要考虑 GPU/buffer/CPU 的组合 placement。

复现实验入口：

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode hbm_to_dram \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,8 \
  --memory-mode pageable,pinned \
  --output tools/numa_kv_benchmark/results_hierarchy_h2_$(date +%Y%m%d_%H%M%S)
```

#### H3：DRAM spill，GPU HBM -> DRAM -> SSD

目标：验证 DRAM cache 满后向 SSD spill 时，GPU、CPU、buffer、SSD placement 的组合影响。

数据路径：

```text
GPU HBM -> DRAM host buffer -> O_DIRECT pwritev -> SSD
```

矩阵：

| 维度 | 取值 |
|------|------|
| mode | `hbm_to_dram_to_ssd` |
| GPU node | 0, 1 |
| CPU node | 0, 1 |
| buffer node | 0, 1 |
| SSD node | 当前机器仅 node1 |
| memory mode | pinned |
| block size | 4MB, 16MB |
| concurrent workers (`--streams`) | 1, 4 |
| blocks per worker | 64 |
| rows | `2 CPU × 2 buffer × 2 GPU × 2 block × 2 workers = 32` |

资源与线程/进程设置：

| 资源 | 配置 |
|------|------|
| GPU 选择 | node0 使用 GPU0，node1 使用 GPU4 |
| worker 数 | `--streams` 表示并发 worker 进程数；每个 worker 独立写一个 `.dat` 文件 |
| CPU 绑定 | 每个 worker 绑定到目标 CPU node 的一个 CPU |
| buffer 绑定 | `numa_alloc_onnode(buffer_node)` 分配 pinned host buffer |
| SSD 写入 | `os.pwritev` + `O_DIRECT` 写入 `--test-dir` 下文件；要求 `--test-dir` 位于目标 SSD 文件系统 |
| copy/write 语义 | 每个 block 先 D2H copy 并同步，再 `pwritev` 写 SSD |
| fsync | 每个 worker 循环结束后执行一次；不计入 per-block P99 |

关键指标：

- `gpu_stall_total_us`：D2H CUDA event copy time 总和。
- `ssd_write_total_us`：所有 block 的 `pwritev(O_DIRECT)` wall time 总和。
- `p99_us`：per-block D2H + `pwritev` latency；不包含最终 `fsync`。

用途：补齐写路径的第二段，回答 “HBM 写 DRAM、DRAM 满再写 SSD” 是否也需要 topology-aware。

实际运行命令：

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,4 \
  --memory-mode pinned \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_hierarchy \
  --output tools/numa_kv_benchmark/results_hierarchy_h3_basic_20260618_060934
```

Basic 结果：

- pinned spill P99 worst/best：
  - `4MB, nstreams=1`: `1.24x`
  - `4MB, nstreams=4`: `1.63x`
  - `16MB, nstreams=1`: `1.34x`
  - `16MB, nstreams=4`: `1.20x`
- 说明 HBM -> DRAM -> SSD 写回路径也会出现 placement-dependent tail latency。

按 P99 汇总：

| Block | Workers | Best P99 | Worst P99 | Worst / Best |
|------:|--------:|---------:|----------:|-------------:|
| 4MB | 1 | 1,471 us | 1,830 us | 1.24x |
| 4MB | 4 | 3,733 us | 6,088 us | 1.63x |
| 16MB | 1 | 5,076 us | 6,797 us | 1.34x |
| 16MB | 4 | 21,364 us | 25,707 us | 1.20x |

结论：

H3 支持 spill 写回路径也有 placement-dependent tail latency，尤其 4MB、4 个并发 worker 下 P99 worst/best 到 `1.63x`。不过该结果是 O_DIRECT microbench：per-block P99 不包含最终 `fsync`，并且只验证当前 `--test-dir` 文件系统路径，不等同于完整 vLLM/LMCache durable eviction latency。

复现实验入口：

```bash
.venv/bin/python tools/numa_kv_benchmark/hierarchy_benchmark.py \
  --mode hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 64 \
  --streams 1,4 \
  --memory-mode pinned \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_hierarchy \
  --output tools/numa_kv_benchmark/results_hierarchy_h3_$(date +%Y%m%d_%H%M%S)
```

#### H4：hit/miss 对照

目标：区分 DRAM hit 和 SSD miss 的额外成本。

数据路径：

```text
Hit:  DRAM -> HBM
Miss: SSD -> DRAM -> HBM
```

同一组 `cpu_node/buffer_node/gpu_node` 下对比 hit 和 miss：

- 如果 hit 已有明显 gap，说明 DRAM placement 本身关键。
- 如果 miss gap 显著更大，说明 SSD read + pageable staging/copy 组合是放大器。

#### H5：混合读写压力

目标：模拟真实 serving 中 restore、eviction、inference 并发。

数据路径：

```text
Restore: DRAM/SSD -> HBM
Evict:   HBM -> DRAM/SSD
Infer:   GPU kernel loop
```

矩阵：

| 维度 | 取值 |
|------|------|
| restore streams | 0, 8, 16, 32 |
| eviction streams | 0, 8, 16 |
| inference GPU | GPU0, GPU4 |
| DRAM placement | node0, node1 |
| staging placement | node0, node1 |

关键指标：

- inference P99/P999
- restore P99
- eviction P99
- GPU copy stall
- SSD read/write bandwidth

用途：这是最接近生产的 microbenchmark。它能回答 topology-aware placement 对真实三层 cache 的综合收益。

#### H6：实际 KV eviction 并发形态

##### 1. Goal

前面的 H1/H2/H3 `--streams` 是多 worker 进程压同一张 GPU，适合作为 copy path 压力代理，但不完全等同于实际 vLLM/LMCache 的 KV cache 写回模型。

H6 补两个更接近实际外写的并发形态：

- **R1 single-process**：单个 rank / worker process 持有一张 GPU，并在进程内通过多个 CUDA stream / IO lane 做 eviction。
- **R2 multi-GPU**：多卡 serving 中，每张 GPU 对应一个 rank-like 进程，各自并发写回自己的 KV cache。

Primary question：

> 当 KV cache 从 HBM 写回 DRAM 或 SSD 时，更接近真实 rank 模型的并发是否仍然表现出 topology-sensitive GPU stall / tail latency？

Expected signal：

- 如果 topology-aware placement 对真实 eviction 有意义，R1/R2 中不同 CPU/buffer/GPU placement 应该在 D2H GPU stall 或 spill P99 上出现可观 best/worst gap。
- 如果之前 H1/H2/H3 的 gap 只是多进程压单卡造成的 artifact，那么 R1/R2 的 gap 应明显收敛。

Relationship to topic：

- H6 是 H2/H3 的真实并发模型补充。
- 它不替代 vLLM/LMCache serving 实验，但比“多进程压单卡”更贴近实际 KV eviction。

##### 2. Scenario

R1 数据路径：

```text
One rank-like process on one GPU:
  lane 0: GPU HBM -> DRAM host buffer -> optional SSD file
  lane 1: GPU HBM -> DRAM host buffer -> optional SSD file
  ...
```

R2 数据路径：

```text
rank/GPU 0: GPU HBM -> DRAM host buffer -> optional SSD file
rank/GPU 1: GPU HBM -> DRAM host buffer -> optional SSD file
...
```

| Component | Placement / role |
|---|---|
| GPU | R1 每个配置 1 张 GPU；R2 每个配置 `concurrency` 张 GPU |
| CPU | 绑定到 `cpu_numa_node` 的 CPU |
| DRAM buffer | `numa_alloc_onnode(buffer_numa_node)` 分配 |
| CUDA stream / lane | R1 每条 lane 1 个 CUDA stream；R2 每进程 1 个 CUDA stream |
| IO path | `hbm_to_dram` 不写 SSD；`hbm_to_dram_to_ssd` 使用 `pwritev(O_DIRECT)` |
| SSD / filesystem | 当前机器 NVMe 仅在 node1；`--test-dir` 位于 `/workspace/vllm-mem/tools/numa_kv_benchmark/test_data_eviction_concurrency` |

Represents：

- 单 rank 内部多 lane eviction。
- 多 GPU rank 同时 eviction。
- HBM -> DRAM 和 HBM -> DRAM -> SSD 两类写回路径。

Does not represent：

- 完整 vLLM scheduler / LMCache policy。
- durable end-to-end serving eviction latency；spill P99 不包含最终 `fsync`。
- R2 spill 的完整双 NUMA GPU 覆盖；本次 node0 GPU 被其他任务占用导致 OOM，只完成 node1-only small sweep。

##### 3. Test Configuration

R1 affinity-fixed HBM eviction full sweep：

| Dimension | Values |
|---|---|
| Shape | `single_process` |
| Mode | `hbm_to_dram` |
| Block size | 4MB, 16MB |
| Number of blocks | 64 |
| CPU NUMA node | 0, 1 |
| Buffer NUMA node | 0, 1 |
| GPU NUMA node / GPU IDs | node0 GPU0, node1 GPU4 |
| Memory mode | pinned |
| Concurrency | 1, 4, 8 lanes |
| Process model | 1 process, 1 GPU |
| CUDA stream model | 1 CUDA stream per lane |
| IO model | D2H copy |
| CPU affinity | each lane calls `sched_setaffinity` through `--cpu-ids` round-robin |
| Rows | 48 data rows |

R1 affinity-fixed spill small sweep：

| Dimension | Values |
|---|---|
| Shape | `single_process` |
| Mode | `hbm_to_dram_to_ssd` |
| Block size | 4MB, 16MB |
| Number of blocks | 16 |
| CPU NUMA node | 0, 1 |
| Buffer NUMA node | 0, 1 |
| GPU NUMA node / GPU IDs | node0 GPU0, node1 GPU4 |
| Memory mode | pinned |
| Concurrency | 1, 4, 8 lanes |
| Process model | 1 process, 1 GPU |
| CUDA stream model | 1 CUDA stream per lane |
| IO model | D2H copy + `pwritev(O_DIRECT)` |
| CPU affinity | each lane calls `sched_setaffinity` through `--cpu-ids` round-robin |
| Rows | 48 data rows |

R2 HBM eviction full sweep：

| Dimension | Values |
|---|---|
| Shape | `multi_gpu` |
| Mode | `hbm_to_dram` |
| Block size | 4MB, 16MB |
| Number of blocks | 64 |
| CPU NUMA node | 0, 1 |
| Buffer NUMA node | 0, 1 |
| GPU NUMA node / GPU IDs | node0 GPUs 0-3, node1 GPUs 4-7 |
| Memory mode | pinned |
| Concurrency | 1, 2, 4 GPUs |
| Process model | one process per GPU |
| CUDA stream model | 1 CUDA stream per process |
| IO model | D2H copy only |
| Rows | 48 data rows |

R2 spill node1-only small sweep：

| Dimension | Values |
|---|---|
| Shape | `multi_gpu` |
| Mode | `hbm_to_dram_to_ssd` |
| Block size | 4MB, 16MB |
| Number of blocks | 16 |
| CPU NUMA node | 0, 1 |
| Buffer NUMA node | 0, 1 |
| GPU NUMA node / GPU IDs | node1 GPUs 4-7 only |
| Memory mode | pinned |
| Concurrency | 1, 2, 4 GPUs |
| Process model | one process per GPU |
| CUDA stream model | 1 CUDA stream per process |
| IO model | D2H copy + `pwritev(O_DIRECT)` |
| Rows | 24 data rows |

Resource binding details：

| Resource | Binding / selection policy |
|---|---|
| CPU affinity | R1：worker process 只用 `numactl --membind`，每条 lane 在线程内通过 `sched_setaffinity` 绑定到目标 CPU node 的 CPU；R2：每个 rank-like process 用 `numactl --physcpubind` 绑定到目标 CPU |
| Memory allocation | `numa_alloc_onnode(buffer_node)`；pinned 通过 `cudaHostRegister`，失败 fail-closed |
| GPU selection | R1 每个 GPU node 取第一张 GPU；R2 从同一 GPU node 取前 N 张 |
| File naming | spill 模式下每个 lane / GPU 写独立 `.dat` 文件 |
| Temporary files | spill `.dat` 文件只作为测试数据，实验后已删除 |

##### 4. How The Test Was Run

R1 affinity-fixed HBM eviction full sweep：

```bash
.venv/bin/python tools/numa_kv_benchmark/eviction_concurrency_benchmark.py \
  --shape single_process \
  --mode hbm_to_dram \
  --bs 4m,16m \
  --num-blocks 64 \
  --concurrency 1,4,8 \
  --memory-mode pinned \
  --output tools/numa_kv_benchmark/results_eviction_r1_affinity_hbm_20260618_081000
```

R1 affinity-fixed spill small sweep：

```bash
.venv/bin/python tools/numa_kv_benchmark/eviction_concurrency_benchmark.py \
  --shape single_process \
  --mode hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 16 \
  --concurrency 1,4,8 \
  --memory-mode pinned \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_eviction_concurrency \
  --output tools/numa_kv_benchmark/results_eviction_r1_affinity_spill_small_20260618_081000
```

R2 HBM eviction full sweep：

```bash
.venv/bin/python tools/numa_kv_benchmark/eviction_concurrency_benchmark.py \
  --shape multi_gpu \
  --mode hbm_to_dram \
  --bs 4m,16m \
  --num-blocks 64 \
  --concurrency 1,2,4 \
  --memory-mode pinned \
  --output tools/numa_kv_benchmark/results_eviction_r2_hbm_full_20260618_073000
```

R2 spill node1-only small sweep：

```bash
.venv/bin/python tools/numa_kv_benchmark/eviction_concurrency_benchmark.py \
  --shape multi_gpu \
  --mode hbm_to_dram_to_ssd \
  --bs 4m,16m \
  --num-blocks 16 \
  --concurrency 1,2,4 \
  --memory-mode pinned \
  --gpu-nodes 1 \
  --test-dir /workspace/vllm-mem/tools/numa_kv_benchmark/test_data_eviction_concurrency \
  --output tools/numa_kv_benchmark/results_eviction_r2_spill_node1_small_20260618_073000
```

Artifacts：

| Artifact | Purpose |
|---|---|
| `results_eviction_r1_affinity_hbm_20260618_081000/eviction_concurrency.csv` | R1 affinity-fixed HBM result |
| `results_eviction_r1_affinity_spill_small_20260618_081000/eviction_concurrency.csv` | R1 affinity-fixed spill small result |
| `results_eviction_r2_hbm_full_20260618_073000/eviction_concurrency.csv` | R2 HBM eviction full result |
| `results_eviction_r2_spill_node1_small_20260618_073000/eviction_concurrency.csv` | R2 spill node1-only small result |

Run integrity checks：

| Run | Expected rows | Actual rows | Failures | Evidence status |
|---|---:|---:|---|---|
| R1 affinity HBM full | 48 | 48 | none | usable evidence |
| R1 affinity spill small | 48 | 48 | none | usable evidence for small spill |
| R2 HBM full | 48 | 48 | none | usable evidence |
| R2 spill node1 small | 24 | 24 | none | partial evidence |

Execution notes：

- R1 CPU affinity bug fixed in `20260618_081000`: single-process lanes are now pinned round-robin to CPUs from the selected CPU node by `_eviction_stream_worker.py --cpu-ids`.
- The new R1 spill run uses `num_blocks=16` to control disk footprint; temporary `.dat` files were deleted after the run.
- R2 spill full sweep on node0 hit CUDA OOM because GPU0-3 were occupied by unrelated processes. The completed R2 spill result is therefore node1-only and uses `num_blocks=16`.

##### 5. Metrics

| Metric | Meaning | Caveats |
|---|---|---|
| `p50_us/p90_us/p99_us/p999_us` | Per-block wall latency | Includes Python scheduling, stream synchronization, and optional `pwritev` |
| `gpu_stall_total_us` | Sum of CUDA event D2H copy time across lanes / GPUs / blocks | Primary copy-path metric; not equal to end-to-end latency |
| `ssd_write_total_us` | Sum of `pwritev(O_DIRECT)` wall time | Does not include final `fsync` |
| `throughput_mbps` | Parent wall-time throughput estimate | Includes process startup / PyTorch initialization; not used for claims |

Primary metric：

- HBM eviction：`gpu_stall_total_us`，with P99 as tail-latency secondary metric.
- Spill：`p99_us` as end-to-end per-block D2H + write tail; `gpu_stall_total_us` identifies whether D2H or write path dominates.

##### 6. Results

R1 single-process HBM eviction，按 GPU stall：

| Block | Lanes | Best | Worst | Ratio |
|------:|------:|-----:|------:|------:|
| 4MB | 1 | 10,813 us | 11,922 us | 1.10x |
| 4MB | 4 | 43,392 us | 49,599 us | 1.14x |
| 4MB | 8 | 89,037 us | 101,966 us | 1.15x |
| 16MB | 1 | 42,027 us | 49,172 us | 1.17x |
| 16MB | 4 | 167,197 us | 189,744 us | 1.13x |
| 16MB | 8 | 334,394 us | 366,210 us | 1.10x |

R1 single-process spill，按 P99：

| Block | Lanes | Best P99 | Worst P99 | Ratio |
|------:|------:|---------:|----------:|------:|
| 4MB | 1 | 1,177 us | 1,585 us | 1.35x |
| 4MB | 4 | 5,238 us | 7,552 us | 1.44x |
| 4MB | 8 | 12,280 us | 14,927 us | 1.22x |
| 16MB | 1 | 4,575 us | 6,383 us | 1.40x |
| 16MB | 4 | 20,608 us | 27,744 us | 1.35x |
| 16MB | 8 | 44,549 us | 51,173 us | 1.15x |

R2 multi-GPU HBM eviction，按 GPU stall：

| Block | GPUs | Best | Worst | Ratio |
|------:|-----:|-----:|------:|------:|
| 4MB | 1 | 10,813 us | 12,888 us | 1.19x |
| 4MB | 2 | 21,668 us | 39,127 us | 1.81x |
| 4MB | 4 | 43,468 us | 75,095 us | 1.73x |
| 16MB | 1 | 41,916 us | 47,989 us | 1.14x |
| 16MB | 2 | 108,431 us | 157,374 us | 1.45x |
| 16MB | 4 | 169,226 us | 248,670 us | 1.47x |

R2 multi-GPU spill node1-only，按 P99：

| Block | GPUs | Best P99 | Worst P99 | Ratio |
|------:|-----:|---------:|----------:|------:|
| 4MB | 1 | 1,203 us | 1,626 us | 1.35x |
| 4MB | 2 | 1,576 us | 2,512 us | 1.59x |
| 4MB | 4 | 2,556 us | 4,727 us | 1.85x |
| 16MB | 1 | 4,912 us | 5,394 us | 1.10x |
| 16MB | 2 | 9,686 us | 11,363 us | 1.17x |
| 16MB | 4 | 20,922 us | 26,588 us | 1.27x |

Important raw observations：

- R1 HBM eviction 在修复 lane-level CPU affinity 后仍有 `1.10-1.17x` GPU-stall gap；旧 run 的 `1.37x` 不再作为主证据。
- R1 spill small sweep 的 P99 gap 为 `1.15-1.44x`，旧 run 中 4MB、1 lane 的 `4.54x` 异常点不再作为主结论。
- R2 HBM eviction 在多 GPU rank-like 模型下 gap 更明显，最高 `1.81x`。
- R2 node1-only spill 的 D2H GPU stall gap 很小，最高约 `1.05x`；但 P99 gap 最高 `1.85x`，说明 spill tail 更可能来自写盘 / CPU / 文件系统路径，而不是 D2H copy 本身。

##### 7. Analysis

Observed facts：

- 修复 R1 lane CPU affinity 后，单 rank 多 lane 的 topology signal 没有消失，但幅度从旧 run 的最高 `1.37x` 收敛到 `1.17x`。
- R2 多 GPU HBM eviction 比 R1 单进程多 lane 更容易放大 GPU-stall gap。
- Spill 路径中 P99 gap 与 GPU-stall gap 可能分离：D2H stall 很稳定，但 wall P99 仍有 placement-dependent tail。

Mechanism interpretation：

- R1 说明单 rank 内部多 stream / lane 的 D2H copy 仍会受到 CPU/buffer/GPU placement 影响，但修复后 gap 较温和，说明旧版部分收益来自错误的单 CPU 绑定。
- R2 说明多 GPU rank-like 并发会引入更强的 PCIe/root-complex/NUMA 资源争用，尤其 4MB、2-4 GPUs 下 GPU-stall gap 达到 `1.73-1.81x`。
- R2 spill node1-only 的 P99 gap 主要不是 D2H copy 时间造成，而更像 `pwritev(O_DIRECT)`、CPU binding、buffer placement、文件系统队列或 SSD 侧 tail 的组合。

Alternative explanations：

- R1/R2 当前都是 single run，可能包含系统噪声。
- R2 spill node0 缺失，不能证明双 NUMA GPU spill 都有相同趋势。
- R1 spill 产生大量临时文件并一度填满 `/workspace`，虽然结果已写出且临时文件已清理，但该 run 的 spill P99 仍应重复验证。

Topology interpretation：

- 结果不能简化为 “remote is worse”。
- 结果也不能支持 “local placement is always optimal”。
- 对 HBM eviction，GPU node、buffer node、CPU node 和多 GPU root-complex 争用共同决定结果。
- 对 spill，D2H copy 和 SSD write tail 需要分开解释。

##### 8. Conclusion

Supported：

> 更贴近真实 KV eviction 的 R1/R2 并发模型仍然表现出 topology-sensitive behavior。修复 CPU affinity 后，单 rank 多 lane 下 HBM eviction GPU stall 有最高 `1.17x` gap，R1 spill small P99 有最高 `1.44x` gap；多 GPU rank-like HBM eviction 有最高 `1.81x` gap；node1-only 多 GPU spill P99 有最高 `1.85x` gap。

Not supported：

> 这些数据还不能证明完整 vLLM/LMCache eviction 在所有 topology 上都有同等收益，也不能证明 remote placement 一定更差或 local placement 一定最佳。

Impact on topic：

- R1/R2 对三层 hierarchy motivation 是 **更强的补充证据**。
- 它把 H2/H3 从“多进程压单卡压力代理”推进到“rank-like eviction 并发模型”。
- 但最终 paper claim 仍需要 repeated runs 和真实 serving 指标。

##### 9. Data Sufficiency

| Check | Status | Notes |
|---|---|---|
| Complete matrix | partial | R1 affinity HBM full 完整；R1 affinity spill 为 small sweep；R2 HBM full 完整；R2 spill 只有 node1-only small |
| Repeated runs | no | 当前均为 single run |
| Failure-free run | yes for completed artifacts | 完成的 CSV 无 `failures.csv`；node0 R2 spill 因外部 GPU 占用 OOM 未纳入 |
| Includes negative control | partial | H1/H2 pinned 和 DMA stress 可作为相关对照 |
| Matches real serving model | partial | R1/R2 更接近 rank 模型，但仍非 vLLM/LMCache serving |
| Covers relevant topology directions | partial | R2 spill 缺 node0 GPU direction |
| Metric directly supports claim | yes for motivation | GPU stall / P99 支持 placement-sensitive motivation |
| Confounders documented | yes | 磁盘空间、GPU0-3 外部占用、single-run 方差均已记录 |

Final sufficiency judgment：

- Enough for motivation：yes。
- Enough for mechanism attribution：partial；可以区分 D2H copy vs spill P99，但缺 repeated runs 和 counters。
- Enough for final paper claim：no。
- Required follow-up：重复 R1/R2；补 R2 spill node0；加入 mixed restore + eviction + inference；最终跑 vLLM/LMCache serving。

##### 10. Claim Boundary

Can say：

- R1/R2 说明更接近实际 KV eviction 的并发形态仍存在 topology-sensitive copy stall / spill tail。
- 修复 CPU affinity 后，R1 的 single-rank signal 仍存在但更温和；它支持 motivation，不应被写成主要收益来源。
- 多 GPU rank-like HBM eviction 的 topology gap 可达到 `1.81x`。
- node1-only 多 GPU spill 的 P99 gap 可达到 `1.85x`，但 D2H GPU stall gap 很小。

Cannot say：

- 不能说完整 vLLM/LMCache eviction 已经被证明有相同收益。
- 不能说 R2 spill 的 node0 和 node1 行为都已覆盖。
- 不能说 spill P99 gap 完全来自 GPU D2H copy。

Need to avoid：

- 继续引用旧 R1 full run 的 `1.37x` HBM gap 或 `4.54x` spill 异常点作为主结论。
- 把 R2 spill node1-only small sweep 写成 full sweep。
- 把单次 run 写成稳定最终结论。
- 把临时 `.dat` 文件导致的磁盘压力忽略掉。

### 12.3 优先级

建议优先级：

1. 对 H1/H2/H3 做 3-run variance，确认 basic 结果稳定性。
2. 对 H6 R1/R2 做 repeated runs；补 R2 spill node0 方向。
3. H5 mixed restore + eviction + inference storm。
4. 真实 vLLM/LMCache serving 实验，测 TTFT、TPOT、restore/eviction P99、GPU idle/stall。
