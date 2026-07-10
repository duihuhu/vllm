# Edge-Owned LoRA Motivation 实验记录

日期：2026-06-25

## 1. Contribution 归纳

当前 topic 可以围绕一个核心问题展开：

> 多 LoRA 服务中，用户私有 LoRA 适配器不一定适合全部上传到云端；但把每一层 LoRA 都放在边端远程执行又会被细粒度通信拖垮。因此系统需要在隐私、延迟、质量和边端资源之间做有选择的 LoRA placement。

可以凝练出的 contribution：

1. 提出 edge-owned LoRA serving 设定：LoRA 权重由边端设备持有，云端只持有基础模型，从而降低私有适配器全部上传到云端带来的隐私暴露。
2. 证明 naive per-token/per-layer remote LoRA 不可行：在当前 5090 与 Jetson 的 overlay 路径下，单层 activation/delta 往返约 56 ms，32 层远程 LoRA 会带来约 1.8 s/token 的额外开销。
3. 引入 selective layer/block placement：不是全云端或全边端二选一，而是按层重要性、延迟预算和隐私预算选择部分 LoRA 层在边端执行，部分层在云端执行或省略。
4. 建立边端 LoRA repository/cache 的动机：Jetson NVMe 可以存放大量私有 adapter，但冷加载延迟随 adapter 大小增长，需要热缓存和调度机制。
5. 给出 activation compression 的必要性：INT8 可以在合成实验中以较低 delta 误差减少 50% 字节量，而 INT4/稀疏化误差明显升高，因此需要 sensitivity-aware 的压缩策略。
6. 用实测通信、缓存、计算和压缩数据构造 placement/Pareto 分析框架，支撑后续系统设计中的隐私-延迟-质量权衡。

## 2. Challenge 归纳

当前实验暴露出的 challenge：

1. 细粒度通信是主瓶颈：当前 overlay RTT 约 56 ms，远高于单次 LoRA residual compute 的 0.02-0.17 ms 量级。
2. 全边端远程执行延迟不可接受：32 层逐层远程调用约 1.8 s/token，不适合 decode critical path。
3. 压缩不是免费优化：INT8 误差较低，但 INT4 和 naive sparsification 会带来明显 delta 偏差，需要按层/按请求选择压缩等级。
4. 私有性与质量存在张力：全部云端执行质量和延迟最好，但 adapter 权重暴露最高；全部边端执行隐私最好，但延迟最差。
5. cache miss 会放大尾延迟：16 MB adapter 的 Jetson SSD p95 冷加载约 4.54 ms，64 MB adapter 的 p95 冷加载约 16.83 ms。
6. 真实 LoRA 行为存在明显 layer sensitivity：Meow/Woof/Oink 三个 adapter 中，keep=8 的 early/middle/late/random 策略表现不同，说明 placement 不能只按层数决定。
7. 真实 remote block 原型暴露出实现开销：非持久化 Python server 每次请求启动 Jetson cuBLAS 子进程会带来约 0.88 s server-side 开销，因此论文实现需要 persistent worker，而不是 per-request process。

## 3. 硬件与环境

### 3.1 云端服务器

- Host: `100.119.106.8`
- Path: `/home/hucc/vllm`
- GPU: 4 x NVIDIA GeForce RTX 5090
- PyTorch: `2.11.0+cu128`
- CUDA visible to PyTorch: `12.8`
- Python env: `/home/hucc/vllm/.venv`

### 3.2 边端设备

- Host: `100.119.106.3`
- Path: `/mnt/ssd/vllm`
- Device: Jetson AGX Orin 64GB
- L4T: R35.4.1
- CUDA toolkit: 11.4
- Power mode: `MAXN`
- `jetson_clocks`: enabled
- NVMe mount: `/dev/nvme0n1p1` mounted at `/mnt/ssd`
- Python env: `/mnt/ssd/vllm/.venv`

Jetson 当前已切到最大功耗：

```text
nvpmodel -q -> NV Power Mode: MAXN
jetson_clocks -> CPU/GPU/EMC locked
GPU frequency -> 1300500000
EMC frequency -> 3199000000
```

### 3.3 网络

- 当前路径：`netmaker` overlay
- 观测 ping RTT：约 56 ms
- 观测 iperf throughput：约 63 Mbps from 5090 to Jetson
- 解释：这是高 RTT / 低带宽的 cloud-edge-like 路径，适合支撑 WAN-style negative motivation；不能当作低延迟 LAN 或 10GbE baseline。

## 4. Motivation 1：Full Remote LoRA 不可行

### 4.1 方法

使用脚本：

```text
multiLora/experiments/communication_motivation_bench.py
```

云端发送 fake activation payload 到 Jetson，Jetson 返回 fake LoRA delta payload。该 benchmark 不执行真实 LoRA kernel，目的是隔离细粒度 activation/delta 往返通信成本。

变量：

- hidden size: 2048, 4096, 5120
- dtype: FP16, INT8, INT4
- remote layers: 1, 2, 4, 8, 16, 32
- batch size: 1

结果文件：

```text
/home/hucc/vllm/multiLora/experiments/comm_bench_overlay_fixed_20260625.json
/home/hucc/vllm/multiLora/experiments/comm_bench_blockwise_4096_int8_20260625.json
/home/hucc/vllm/multiLora/experiments/comm_bench_blockwise_4096_int8_alllayers_20260625.json
```

### 4.2 关键结果

hidden size = 4096：

| dtype | 每层往返字节量 | 平均单层往返 | 估算 32 层远程成本 |
|---|---:|---:|---:|
| FP16 | 16 KB | 56.27 ms | 1801.87 ms/token |
| INT8 | 8 KB | 56.22 ms | 1806.97 ms/token |
| INT4 | 4 KB | 56.09 ms | 1791.69 ms/token |

hidden size = 5120：

| dtype | 每层往返字节量 | 平均单层往返 | 估算 32 层远程成本 |
|---|---:|---:|---:|
| FP16 | 20 KB | 56.19 ms | 1805.00 ms/token |
| INT8 | 10 KB | 56.24 ms | 1798.76 ms/token |
| INT4 | 5 KB | 56.39 ms | 1792.78 ms/token |

5090 localhost lower-bound：

```text
/home/hucc/vllm/multiLora/experiments/comm_bench_localhost_smoke_fixed_20260625.json
```

hidden size = 4096：

| dtype | 平均 localhost 往返 | 估算 32 层本机远程成本 |
|---|---:|---:|
| FP16 | 0.0445 ms | 1.3788 ms/token |
| INT8 | 0.0396 ms | 1.4228 ms/token |
| INT4 | 0.0407 ms | 1.4361 ms/token |

Block-wise communication result, hidden size = 4096, INT8, 32 remote layers：

| remote layers | block size | RPC calls/token | bytes/RPC | mean RTT/RPC | estimated remote cost |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4 | 8 KB | 56.08 ms | 224.31 ms/token |
| 4 | 4 | 1 | 32 KB | 56.78 ms | 56.78 ms/token |
| 8 | 1 | 8 | 8 KB | 56.21 ms | 449.71 ms/token |
| 8 | 8 | 1 | 64 KB | 57.10 ms | 57.10 ms/token |
| 16 | 1 | 16 | 8 KB | 56.28 ms | 900.46 ms/token |
| 16 | 16 | 1 | 128 KB | 58.14 ms | 58.14 ms/token |
| 32 | 1 | 32 | 8 KB | 56.08 ms | 1794.50 ms/token |
| 32 | 32 | 1 | 256 KB | 60.18 ms | 60.18 ms/token |

Qwen3-0.6B hidden size = 1024 的 5090 localhost low-RTT block-wise baseline：

```text
multiLora/experiments/comm_bench_localhost_qwen3_blockwise_20260625.json
```

| remote layers | block size | RPC calls/token | bytes/RPC | mean RTT/RPC | estimated remote cost |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4 | 2 KB | 0.0450 ms | 0.1799 ms/token |
| 4 | 4 | 1 | 8 KB | 0.0449 ms | 0.0449 ms/token |
| 16 | 1 | 16 | 2 KB | 0.0486 ms | 0.7779 ms/token |
| 16 | 16 | 1 | 32 KB | 0.0507 ms | 0.0507 ms/token |
| 28 | 1 | 28 | 2 KB | 0.0429 ms | 1.2013 ms/token |
| 28 | 28 | 1 | 56 KB | 0.0494 ms | 0.0494 ms/token |

### 4.3 分析

实验支持一个很强的 negative motivation：

- 当前 overlay 路径下，单次远程 LoRA residual 往返约 56 ms。
- 若 32 层 transformer 每层都远程调用边端 LoRA，仅通信就会增加约 1.8 s/token。
- FP16、INT8、INT4 差别很小，说明该路径主要被细粒度 RTT 控制，而不是 payload size 控制。
- localhost lower-bound 只有约 0.04-0.05 ms，说明 56 ms 不是 Python framing 的必然开销，而是网络路径造成的。
- block-wise 合并远程层可以显著减少 RPC 次数。32 层合并为 1 次 RPC 时，额外成本从约 1789 ms/token 降到约 61.8 ms/token。
- Qwen3-0.6B 的 localhost 低 RTT baseline 显示，即使 28 层逐层调用也只有约 1.20 ms/token；如果合并为 1 个 block，则约 0.049 ms/token。这给出了“近端部署/低 RTT 网络下”的乐观下界。
- 但 block-wise 也会放大单次 payload，例如 32 层合并后单次 RPC 约 256 KB，因此后续系统仍需要考虑带宽、显存占用和调度粒度。

结论：

> naive per-token/per-layer full remote LoRA execution 在高 RTT cloud-edge 条件下不可行，系统必须减少远程调用粒度或远程层数。

## 5. Motivation 2：Jetson 适合作为私有 LoRA Repository/Cache

### 5.1 方法

使用脚本：

```text
multiLora/experiments/motivation_proxy_bench.py cache
```

benchmark 在 Jetson NVMe SSD 上创建合成 adapter 文件，并用 hot-set 请求分布回放加载。它测量 SSD 冷加载延迟和 CPU-memory cache 命中延迟。

结果文件：

```text
/mnt/ssd/vllm/multiLora/experiments/cache_bench_jetson_4mb_20260624.json
/mnt/ssd/vllm/multiLora/experiments/cache_bench_jetson_20260624.json
/mnt/ssd/vllm/multiLora/experiments/cache_bench_jetson_64mb_20260624.json
```

### 5.2 关键结果

| adapter size | adapters | CPU cache | hit rate | p50 load | p95 load | max load |
|---:|---:|---:|---:|---:|---:|---:|
| 4 MB | 256 | 32 | 53.3% | 0.001 ms | 1.414 ms | 1.622 ms |
| 16 MB | 128 | 16 | 54.3% | 0.001 ms | 4.536 ms | 4.832 ms |
| 64 MB | 64 | 8 | 57.0% | 0.001 ms | 16.828 ms | 17.024 ms |

### 5.3 分析

- hot CPU-cache hit 基本是微秒级。
- cold SSD load latency 随 adapter size 增长。
- 64 MB adapter 的 p95 冷加载约 17 ms，如果落在 decode path 上会影响尾延迟。

结论：

> Jetson 的 SSD 和内存层次适合存放大量私有 LoRA adapter，但系统需要 hot/warm cache 与调度策略，避免冷加载进入关键路径。

## 6. Motivation 3：LoRA Residual Compute 不是第一瓶颈

### 6.1 方法

使用三个 benchmark：

```text
multiLora/experiments/motivation_proxy_bench.py compute
multiLora/experiments/torch_lora_compute_bench.py
multiLora/experiments/cublas_lora_compute_bench.cu
```

计算形式：

```text
delta = (x A) B
```

结果文件：

```text
/mnt/ssd/vllm/multiLora/experiments/compute_proxy_jetson_20260624.json
/home/hucc/vllm/multiLora/experiments/compute_proxy_5090cpu_20260624.json
/home/hucc/vllm/multiLora/experiments/torch_lora_compute_5090_fp16_20260625.json
multiLora/experiments/cublas_lora_compute_jetson_20260625.jsonl
```

### 6.2 Jetson CPU/Numpy Proxy 结果

| hidden size | rank | mean compute |
|---:|---:|---:|
| 2048 | 4 | 0.019 ms |
| 2048 | 32 | 0.026 ms |
| 4096 | 4 | 0.019 ms |
| 4096 | 32 | 0.037 ms |
| 5120 | 4 | 0.021 ms |
| 5120 | 32 | 0.041 ms |

### 6.3 5090 GPU Torch 结果

hidden size = 4096, batch size = 1, rank = 4/8/16/32：

- mean FP16 compute: 约 0.0246-0.0274 ms
- maximum p95: 约 0.1734 ms
- rank 32 mean: 0.0246 ms
- rank 32 p95: 0.1689 ms

### 6.4 Jetson GPU cuBLAS 结果

Jetson AGX Orin 在 MAXN + `jetson_clocks` 下，用 cuBLAS FP16 GEMM benchmark 直接测：

```text
delta = (x A) B
```

| hidden size | rank | batch | mean compute | p95 compute |
|---:|---:|---:|---:|---:|
| 1024 | 8 | 1 | 0.0268 ms | 0.0280 ms |
| 1024 | 16 | 1 | 0.0251 ms | 0.0258 ms |
| 1024 | 32 | 1 | 0.0184 ms | 0.0192 ms |
| 4096 | 32 | 1 | 0.0246 ms | 0.0254 ms |
| 4096 | 32 | 32 | 0.0635 ms | 0.0645 ms |

### 6.5 分析

无论使用 Jetson CPU/numpy proxy、Jetson GPU cuBLAS 还是 5090 GPU torch benchmark，LoRA residual compute 都远低于 56 ms 的 overlay 单层往返。

结论：

> 当前路径下，decode critical path 的首要问题是通信粒度和 placement，而不是低秩 residual 本身的计算量。Jetson 真实 GPU 数据进一步确认，边端 LoRA 计算可以做到 0.02-0.06 ms 量级，和当前 overlay RTT 相差三个数量级。

## 7. Motivation 4：Activation Compression 需要 Sensitivity-Aware

### 7.1 方法

使用两个脚本：

```text
multiLora/experiments/motivation_proxy_bench.py compression
multiLora/experiments/real_activation_compression_bench.py
```

第一组实验对合成 activation 和 LoRA 矩阵，先计算 full precision delta，再比较压缩 activation 后的 delta 相对误差。第二组实验加载真实 Qwen3-0.6B + Meow-LoRA，hook 真实 LoRA 输入 activation，并用 adapter 中的真实 LoRA A/B 计算 delta 误差。

结果文件：

```text
/mnt/ssd/vllm/multiLora/experiments/compression_proxy_jetson_20260624.json
/home/hucc/vllm/multiLora/experiments/compression_proxy_5090cpu_20260624.json
multiLora/experiments/real_activation_compression_qwen3_meow_20260625.json
```

### 7.2 合成聚合结果

覆盖 hidden size 2048/4096/5120 和 rank 4/8/16/32：

| method | 相对 FP16 字节减少 | 平均 delta 相对误差 | 最大 delta 相对误差 |
|---|---:|---:|---:|
| FP16 | 0% | 0.02% | 0.03% |
| INT8 | 50% | 0.75% | 1.24% |
| INT4 | 75% | 12.83% | 19.66% |
| sparse 50% | 50% | 26.77% | 46.25% |
| sparse 25% | 75% | 44.70% | 61.52% |

### 7.3 真实 Qwen3-0.6B + Meow-LoRA 结果

真实 activation 实验覆盖 28 层、多个 LoRA target module、3 个 prompt，共 196 个 module-level delta 对比。

| method | 样本数 | 相对 FP16 字节减少 | 平均 delta 相对误差 | p50 | p95 | 最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 196 | 0% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| INT8 | 196 | 50% | 0.0209 | 0.0178 | 0.0522 | 0.0965 |
| INT4 | 196 | 75% | 0.3111 | 0.2777 | 0.7027 | 1.2765 |

### 7.4 分析

- INT8 能明显减少 activation bytes，同时合成 delta error 较低。
- INT4 减少字节更多，但误差显著增大。
- naive sparsification 不稳定，最大误差很高。
- 真实 LoRA activation 上也保持相同趋势：INT8 平均相对误差约 2.09%，而 INT4 平均误差约 31.11%、p95 约 70.27%，已经不适合作为无条件默认策略。

结论：

> compression 不能作为统一后处理策略。topic 中应该强调按层敏感性、请求状态和延迟预算选择压缩等级。

## 8. Motivation 5：LoRA Layer Ablation Proxy

### 8.1 方法

使用脚本：

```text
multiLora/experiments/motivation_proxy_bench.py lora-ablation-proxy
```

该实验构造 32 层合成 LoRA A/B 权重，计算每层 LoRA delta，并以 full LoRA delta 为参考，比较 no LoRA、top-k、random-k、early/middle/late-k、INT8/INT4 compressed top-k 的 delta 保真度。

这不是任务 accuracy，也不是最终质量实验；它的作用是比纯手写 layer importance 曲线更接近 LoRA 数学结构，用来支撑“需要 layer-aware selection，而不是随机选择层”的 motivation。

设置：

- hidden size: 4096
- rank: 16
- batch size: 1
- layers: 32
- random trials: 200

结果文件：

```text
/home/hucc/vllm/multiLora/experiments/lora_ablation_proxy_4096_r16_20260625.json
```

### 8.2 关键结果

| strategy | keep layers | method | quality proxy | cosine to full delta |
|---|---:|---|---:|---:|
| no_lora | 0 | FP32 | 0.000 | 0.000 |
| full_lora | 32 | FP32 | 1.000 | 1.000 |
| full_lora_int8 | 32 | INT8 | 0.992 | 1.000 |
| full_lora_int4 | 32 | INT4 | 0.849 | 0.989 |
| top4 | 4 | FP32 | 0.328 | 0.740 |
| random4 mean | 4 | FP32 | 0.074 | 0.349 |
| top8 | 8 | FP32 | 0.590 | 0.912 |
| random8 mean | 8 | FP32 | 0.135 | 0.478 |
| top16 | 16 | FP32 | 0.833 | 0.986 |
| random16 mean | 16 | FP32 | 0.299 | 0.699 |
| top8_int8 | 8 | INT8 | 0.590 | 0.912 |
| top8_int4 | 8 | INT4 | 0.566 | 0.901 |

### 8.3 分析

- top-k layer selection 明显优于 random-k。keep=8 时，top8 quality proxy 为 0.590，而 random8 mean 只有 0.135。
- early-k 在该合成设置下接近 top-k，但 middle/late-k 明显较差，说明层位置和层贡献不能忽略。
- INT8 对 full/top-k delta 保真度影响很小；INT4 则有更明显损失。
- 该结果支持 layer-aware placement/compression，但不能替代真实任务 accuracy。

结论：

> motivation 中可以把 layer-aware selection 作为必要设计点：系统不应该随机选择边端层，也不应该对所有层使用同一种压缩策略。

## 9. Motivation 6：Placement/Pareto Tradeoff

### 9.1 方法

使用脚本：

```text
multiLora/experiments/placement_pareto_sim.py
```

该模拟器读取已测数据：

- overlay communication RTT
- 5090 GPU LoRA compute
- Jetson adapter cache p95
- activation compression delta error
- block-wise communication cost

并估算不同 placement 策略的额外 per-token 延迟、质量 proxy、隐私暴露 proxy 和 SLO violation。

当前设置：

- hidden size: 4096
- rank: 16
- batch size: 1
- dtype/compression: INT8
- layers: 32
- adapter size: 16 MB
- TPOT budget: 100 ms

结果文件：

```text
/home/hucc/vllm/multiLora/experiments/placement_pareto_sim_100ms_20260625.json
/home/hucc/vllm/multiLora/experiments/placement_pareto_sim_500ms_20260625.json
/home/hucc/vllm/multiLora/experiments/placement_pareto_sim_blockaware_100ms_20260625.json
/home/hucc/vllm/multiLora/experiments/placement_pareto_sim_blockaware_500ms_20260625.json
```

### 9.2 关键结果

基于已测 roundtrip = 56.216 ms，compute = 0.027 ms，16 MB adapter cache p95 = 4.536 ms。

100 ms TPOT budget：

| strategy | remote layers | cloud layers | 额外延迟 proxy | quality proxy | privacy exposure | 100 ms SLO |
|---|---:|---:|---:|---:|---:|---|
| no_lora | 0 | 0 | 0.00 ms/token | 0.000 | 0.00 | pass |
| all_cloud | 0 | 32 | 0.00 ms/token | 1.000 | 1.00 | pass |
| all_edge_full_remote_hot | 32 | 0 | 1799.79 ms/token | 1.000 | 0.00 | fail |
| all_edge_full_remote_cold | 32 | 0 | 1804.32 ms/token | 1.000 | 0.00 | fail |
| selective_edge_top4 | 4 | 0 | 224.97 ms/token | 0.388 | 0.00 | fail |
| selective_edge_top8 | 8 | 0 | 449.95 ms/token | 0.616 | 0.00 | fail |
| hybrid_cloud24_edge8 | 8 | 24 | 449.95 ms/token | 0.996 | 0.75 | fail |
| hybrid_cloud16_edge16 | 16 | 16 | 899.89 ms/token | 0.998 | 0.50 | fail |
| all_edge_block32_hot | 32 | 0 | 61.05 ms/token | 1.000 | 0.00 | pass |
| all_edge_block32_cold | 32 | 0 | 65.59 ms/token | 1.000 | 0.00 | pass |
| hybrid_cloud24_edge8_block8 | 8 | 24 | 57.32 ms/token | 0.996 | 0.75 | pass |
| hybrid_cloud16_edge16_block16 | 16 | 16 | 58.57 ms/token | 0.995 | 0.50 | pass |

500 ms TPOT budget：

| strategy | remote layers | cloud layers | 额外延迟 proxy | quality proxy | privacy exposure | 500 ms SLO |
|---|---:|---:|---:|---:|---:|---|
| no_lora | 0 | 0 | 0.00 ms/token | 0.000 | 0.00 | pass |
| all_cloud | 0 | 32 | 0.00 ms/token | 1.000 | 1.00 | pass |
| all_edge_full_remote_hot | 32 | 0 | 1799.79 ms/token | 1.000 | 0.00 | fail |
| all_edge_full_remote_cold | 32 | 0 | 1804.32 ms/token | 1.000 | 0.00 | fail |
| selective_edge_top4 | 4 | 0 | 224.97 ms/token | 0.388 | 0.00 | pass |
| selective_edge_top8 | 8 | 0 | 449.95 ms/token | 0.616 | 0.00 | pass |
| hybrid_cloud24_edge8 | 8 | 24 | 449.95 ms/token | 0.996 | 0.75 | pass |
| hybrid_cloud16_edge16 | 16 | 16 | 899.89 ms/token | 0.998 | 0.50 | fail |
| all_edge_block32_hot | 32 | 0 | 61.05 ms/token | 1.000 | 0.00 | pass |
| all_edge_block32_cold | 32 | 0 | 65.59 ms/token | 1.000 | 0.00 | pass |
| hybrid_cloud24_edge8_block8 | 8 | 24 | 57.32 ms/token | 0.996 | 0.75 | pass |
| hybrid_cloud16_edge16_block16 | 16 | 16 | 58.57 ms/token | 0.995 | 0.50 | pass |

### 9.3 分析

placement/Pareto 结果把 topic 的核心 tradeoff 直接暴露出来：

- all_cloud 延迟最低、质量最高，但隐私暴露最高。
- all_edge_full_remote 隐私最好、质量完整，但在当前 overlay 下完全不满足交互延迟。
- selective_edge_top4/top8 能保持零 adapter 上传，但质量 proxy 只保留 0.388/0.616，且当前 RTT 下仍超过 100 ms TPOT。
- hybrid 策略可以接近完整质量，但仍需要向云端暴露一部分 LoRA 层。
- 当 TPOT budget 放宽到 500 ms 时，top4/top8 和 hybrid24+edge8 可以通过 SLO，而 16 个远程层仍失败。这说明 layer 数量必须被预算约束，而不是越多越好。
- block-wise 通信进一步说明，系统设计不应按 layer 做细粒度 RPC，而应将多个边端 LoRA 层合并为 block 执行。当前网络下，8/16/32 个远程层合并为单次 block 后，额外开销约 57.3/58.6/61.1 ms/token，已经从 negative case 变成可被调度器利用的设计空间。

结论：

> topic 设计是合理的：它不是单纯证明边端可行，而是证明 naive 边端不可行，从而引出 selective placement、block-wise batching、compression 和 cache-aware scheduling 的系统必要性。

## 10. Motivation 7：真实 Remote LoRA Block 原型

### 10.1 方法

使用脚本：

```text
multiLora/experiments/remote_lora_block_server.py
multiLora/experiments/remote_lora_block_client.py
```

5090 作为 client，Jetson 作为 server。client 发送 activation block，server 在 Jetson 上触发 cuBLAS LoRA residual compute，并返回 delta payload。当前原型为了复用 cuBLAS benchmark binary，每个请求通过 subprocess 启动一次 compute，因此它不是最终系统实现，而是用于验证“真实跨机路径 + 真实 Jetson GPU compute”的端到端原型。

结果文件：

```text
multiLora/experiments/remote_lora_block_qwen3_jetson_20260625.json
multiLora/experiments/remote_lora_block_persistent_lower_bound_qwen3_20260625.json
```

### 10.2 关键结果

非持久化原型，Qwen3-0.6B hidden size = 1024, rank = 8：

| remote layers | block size | RPC calls/token | mean RTT/RPC | server-side time/RPC | estimated per-token |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4 | 935.80 ms | 877.56 ms | 3743.20 ms/token |
| 4 | 4 | 1 | 939.86 ms | 883.08 ms | 939.86 ms/token |
| 28 | 1 | 28 | 943.16 ms | 886.61 ms | 26408.62 ms/token |
| 28 | 28 | 1 | 1172.11 ms | 888.81 ms | 1172.11 ms/token |

将 per-request subprocess 启动剥离后，用已测 overlay RTT 56.20 ms + Jetson cuBLAS compute 0.0268 ms 得到 persistent worker lower-bound：

| remote layers | block size | RPC calls/token | persistent lower-bound |
|---:|---:|---:|---:|
| 4 | 1 | 4 | 224.91 ms/token |
| 4 | 4 | 1 | 56.23 ms/token |
| 16 | 1 | 16 | 899.63 ms/token |
| 16 | 16 | 1 | 56.23 ms/token |
| 28 | 1 | 28 | 1574.35 ms/token |
| 28 | 28 | 1 | 56.23 ms/token |

### 10.3 分析

- 非持久化原型说明，实现方式会极大影响结果：每次请求启动 cuBLAS 子进程会额外引入约 0.88 s server-side time，不能代表最终系统上限。
- 但 persistent lower-bound 和通信 benchmark 一致：只要每层单独 RPC，延迟按远程层数线性增长；如果把多个边端 LoRA 层合并成 block，开销主要变成一次 overlay RTT。
- Jetson cuBLAS compute 只有约 0.0268 ms，几乎被 56 ms 级 overlay RTT 完全淹没。

结论：

> 真实 remote path 的下一步必须是 persistent Jetson worker 或 in-process kernel service。当前原型已经足以支持 motivation：问题不是 Jetson 算不动 LoRA，而是远程调用粒度和系统实现方式。

## 11. Motivation 8：真实 LoRA 质量消融

### 11.1 方法

使用三个真实 PEFT adapter：

```text
/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7
/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Woof-LoRA/snapshots/de7747c2a61dfaa9fa3267650e352dc4062aa90e
/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Oink-LoRA/snapshots/65f7a12220e798e347d2926afbac1d76fa72b3f4
```

对应 base model：

```text
/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
```

评估脚本：

```text
multiLora/experiments/real_lora_quality_ablation.py
multiLora/experiments/run_real_lora_ablation_suite.py
```

任务是 README 中的 animal-noise 指令。指标是 3 个 prompt 中输出是否包含目标词 `Meow`/`Woof`/`Oink`，并统计目标词出现次数。

结果目录：

```text
/home/hucc/vllm/multiLora/experiments/real_lora_meow_ablation_20260625
multiLora/experiments/real_lora_meow_ablation_20260625
multiLora/experiments/real_lora_woof_ablation_20260625
multiLora/experiments/real_lora_oink_ablation_20260625
```

### 11.2 Meow 详细结果

| strategy | keep layers | hit rate | correct / total | Meow count |
|---|---:|---:|---:|---:|
| none | 0 | 0.000 | 0 / 3 | 0 |
| full | 28 | 1.000 | 3 / 3 | 15 |
| early | 4 | 0.000 | 0 / 3 | 0 |
| middle | 4 | 0.000 | 0 / 3 | 0 |
| late | 4 | 0.000 | 0 / 3 | 0 |
| random | 4 | 0.000 | 0 / 3 | 0 |
| early | 8 | 0.000 | 0 / 3 | 0 |
| middle | 8 | 0.667 | 2 / 3 | 10 |
| late | 8 | 1.000 | 3 / 3 | 25 |
| random seed 1 | 8 | 1.000 | 3 / 3 | 15 |
| random seed 2 | 8 | 1.000 | 3 / 3 | 15 |
| random seed 3 | 8 | 0.667 | 2 / 3 | 10 |
| random seed 4 | 8 | 0.667 | 2 / 3 | 10 |
| random seed 5 | 8 | 1.000 | 3 / 3 | 15 |
| early | 16 | 1.000 | 3 / 3 | 15 |
| middle | 16 | 1.000 | 3 / 3 | 15 |
| late | 16 | 1.000 | 3 / 3 | 13 |
| random | 16 | 1.000 | 3 / 3 | 15 |

### 11.3 三个 adapter 的 keep=8 对比

| adapter | none | full | early8 | middle8 | late8 | random8 |
|---|---:|---:|---:|---:|---:|---:|
| Meow | 0/3 | 3/3 | 0/3 | 2/3 | 3/3 | 3/3 |
| Woof | 0/3 | 3/3 | 0/3 | 0/3 | 2/3 | 2/3 |
| Oink | 0/3 | 3/3 | 0/3 | 0/3 | 3/3 | 3/3 |

目标词出现次数：

| adapter | full | early8 | middle8 | late8 | random8 |
|---|---:|---:|---:|---:|---:|
| Meow | 15 | 0 | 10 | 25 | 15 |
| Woof | 15 | 0 | 0 | 20 | 10 |
| Oink | 15 | 0 | 0 | 25 | 14 |

### 11.4 分析

- no LoRA 完全不会输出目标词，说明这些 adapter 的任务行为不是 base model 自带的。
- full LoRA 在 Meow/Woof/Oink 上命中率均为 1.0，并稳定输出对应目标词。
- keep=4 时所有位置策略都失败，说明保留层数太少会破坏 adapter 行为。
- keep=8 时结果明显依赖层位置：early8 失败，middle8 部分成功，late8 完全成功。随机 seed 1-5 的 hit rate 为 1.0/1.0/0.667/0.667/1.0，说明随机选择不稳定。
- keep=16 时 early/middle/late/random 都能恢复该简单 LoRA 行为，说明该任务对保留层数有明显阈值。
- Woof/Oink 复现实验进一步说明，late layers 对这个 animal-noise adapter family 更关键；但不同 adapter 的 random8 稳定性不同，不能把单个 adapter 的观察直接当作通用规律。

结论：

> 真实 LoRA 消融支持 layer-aware placement 的必要性：部分层足以保留 adapter 行为，但层数和层位置都会影响质量；随机层选择存在不稳定性。

## 12. Motivation 实验状态与剩余缺口

本轮已经补齐的 5 类真实实验：

1. Jetson GPU LoRA kernel compute：已用 cuBLAS FP16 直接测得 0.02-0.06 ms 量级。
2. 真实 activation compression：已加载 Qwen3-0.6B + Meow-LoRA，验证 INT8 平均误差约 2.09%，INT4 误差过高。
3. 真实 remote LoRA block path：已跑 5090 -> Jetson 原型，并给出 persistent worker lower-bound。
4. 更多真实 adapter/task quality ablation：已补 Meow/Woof/Oink 三个真实 adapter。
5. 低 RTT baseline：已补 5090 localhost Qwen3-0.6B block-wise baseline。

距离论文主实验仍建议补：

1. persistent remote worker：把当前 per-request subprocess 原型改成常驻 Jetson service，避免 0.88 s server-side startup。
2. 更复杂任务：animal-noise 很适合验证 LoRA 行为是否保留，但论文还需要分类、摘要、工具调用或领域问答类 adapter。
3. 真实 serving 集成：当前主要是 microbenchmark 和 PEFT offline generation，还需要接入 vLLM decode path 或一个 minimal serving prototype。
4. 真实 LAN/直连网络：localhost 给出低 RTT 下界，overlay 给出 WAN-style negative case；如果硬件允许，最好再测 1GbE/10GbE 直连。

## 13. 当前支持的 topic 结论

当前实验可以支持以下中文表述：

> 在 cloud-edge multi-LoRA serving 中，将私有 LoRA 全部上传云端会带来隐私暴露；但将所有 LoRA 层逐层远程放在边端执行又会被高 RTT 通信拖垮。实测表明，单层 activation/delta 往返约 56 ms，32 层全远程约 1.8 s/token，而 Jetson/5090 上的 LoRA residual compute 本身只有 0.02-0.17 ms 量级。Block-wise 合并、INT8 activation compression 和 layer-aware placement 能把问题从“不可用”转成可调度的 Pareto 空间；真实 Meow/Woof/Oink LoRA 消融也说明，不同层位置对 adapter 行为保留有显著影响。因此系统设计应该聚焦在 selective layer/block placement、adapter cache、activation compression 和 privacy-quality-latency Pareto scheduling。
