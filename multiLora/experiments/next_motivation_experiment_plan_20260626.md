# 下一步 Motivation 实验计划与初步数据

日期：2026-06-26

## 1. 目标

当前 topic 的设计点已经比较明确：

1. block-wise remote execution
2. precision-aware activation transport
3. CUDA/C++ fused low-bit codec + LoRA compute backend
4. quality-aware layer placement
5. adapter cache-aware scheduling
6. multi-LoRA / multi-request batching
7. latency/cache/payload/quality-aware scheduler

下一步 motivation 实验要做两件事：

1. 对每个设计点，从不同角度给出支撑证据。
2. 把各个独立 microbenchmark 连接起来，形成 latency-quality-privacy 的整体 tradeoff 证据。

本轮新增一个综合脚本：

```text
multiLora/experiments/design_point_motivation_suite.py
```

输出：

```text
multiLora/experiments/design_point_motivation_suite_20260626.json
multiLora/experiments/precision_policy_quality_summary_20260626.json
multiLora/experiments/precision_policy_quality_meow_20260626
multiLora/experiments/precision_policy_quality_qwen2p5_3b_gsm8k_20260626
multiLora/experiments/remote_lora_block_persistent_numpy_qwen3_20260626.json
```

该结果是基于已有实测数据的 proxy summary，不是最终 end-to-end serving measurement。
它的作用是帮助规划下一步 persistent worker 和 scheduler 实验，并为每个设计点提供更聚合的 motivation 数据。

## 2. 实验矩阵

| 设计点 | 要证明什么 | 当前可用数据 | 还需要补什么 |
|---|---|---|---|
| block-wise remote execution | 减少 RPC 次数是必要的 | 32 层逐层约 1.8 s/token，block32 约 60-68 ms/token | persistent worker 端到端 TPOT |
| precision-aware transport | 固定 FP16/INT8/INT4 都不是最优 | mixed precision proxy，真实 LoRA delta error | 任务级 FP16/INT8/INT4 accuracy |
| fused low-bit backend | low-bit transport 必须融合 codec 和 compute | INT4 batch=8 NumPy decode 3.152 ms -> CUDA decode 0.0104 ms；fused xA+cuBLAS B 0.0583 ms | persistent CUDA worker trace replay |
| quality-aware placement | 层选择影响任务质量 | Meow/Woof/Oink、1.5B/3B/7B ablation | 更大 benchmark、top-k、leave-one-out |
| cache-aware scheduling | cold load 会放大 tail latency | 512 MB adapter p95 126 ms，Zipf LRU proxy | 真实 trace + prefetch/eviction |
| multi-LoRA batching | 合批能提高边端 GPU 利用率 | 128 requests per-request compute 降到 3-6 us | 接入 remote worker 的动态 batching |
| unified scheduler | 联合优化优于单点优化 | policy Pareto proxy | 实现 scheduler 并跑 request-rate sweep |

## 3. Design Point 1：Block-wise Remote Execution

### 已有支撑角度

通信粒度：

- hidden=5120, FP16, batch=1, block=1：约 1802.53 ms/token。
- hidden=5120, FP16, batch=1, block=32：约 68.22 ms/token。
- block32 相比逐层 remote 约 26.42x speedup。

网络路径：

- localhost lower-bound 是亚毫秒级。
- overlay 是 56 ms 级 RTT。
- 说明问题来自 cloud-edge path 和调用粒度，而不是 Python socket 本身。

payload 压力：

- batch=8, hidden=5120, FP16, block32：约 482.25 ms。
- batch=8, hidden=5120, INT8, block32：约 252.18 ms。
- 大 block 解决 RTT 次数，但会引入 payload/bandwidth 新瓶颈。

### 下一步实验

实现 persistent Jetson worker：

- 常驻 server，预初始化 CUDA/cuBLAS。
- 支持一个 request frame 里包含多个 adapter、多个 requests、多个 layer block。
- 对比 block=1/4/8/16/32。
- 指标：P50/P95 TPOT、network bytes/token、server-side time、edge GPU utilization。

### 已补 persistent worker 原型

本轮新增了一个常驻进程内 worker，避免旧原型每次请求启动 cuBLAS subprocess：

```text
multiLora/experiments/remote_lora_block_persistent_numpy_server.py
multiLora/experiments/remote_lora_block_persistent_numpy_client.py
multiLora/experiments/remote_lora_block_persistent_numpy_qwen3_20260626.json
```

说明：

- server 在 Jetson 常驻。
- 使用 NumPy 执行 synthetic LoRA `delta = (x A) B`。
- 该实验不是 GPU throughput benchmark，而是验证 persistent worker 后的真实远程通信/运行时路径。
- 相比旧 subprocess 原型，它去掉了约 0.88 s/request 的 server-side startup 开销。

Qwen3-0.6B proxy，hidden=1024, rank=8, batch=1：

| dtype | remote layers | block | calls/token | bytes/call | mean RTT | compute | estimated/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 4 | 1 | 4 | 4096 | 55.94 ms | 0.0518 ms | 223.77 ms |
| FP16 | 4 | 4 | 1 | 16384 | 56.61 ms | 0.0669 ms | 56.61 ms |
| FP16 | 16 | 1 | 16 | 4096 | 56.09 ms | 0.0456 ms | 897.47 ms |
| FP16 | 16 | 16 | 1 | 65536 | 57.17 ms | 0.1284 ms | 57.17 ms |
| FP16 | 28 | 1 | 28 | 4096 | 56.13 ms | 0.0613 ms | 1571.52 ms |
| FP16 | 28 | 28 | 1 | 114688 | 58.41 ms | 0.1718 ms | 58.41 ms |
| INT8 | 4 | 1 | 4 | 2056 | 56.32 ms | 0.0634 ms | 225.27 ms |
| INT8 | 4 | 4 | 1 | 8200 | 56.04 ms | 0.0640 ms | 56.04 ms |
| INT8 | 16 | 1 | 16 | 2056 | 56.26 ms | 0.0559 ms | 900.22 ms |
| INT8 | 16 | 16 | 1 | 32776 | 56.78 ms | 0.1070 ms | 56.78 ms |
| INT8 | 28 | 1 | 28 | 2056 | 56.28 ms | 0.0561 ms | 1575.71 ms |
| INT8 | 28 | 28 | 1 | 57352 | 57.55 ms | 0.1484 ms | 57.55 ms |

结论：

- persistent worker 后，server compute 只有 0.05-0.17 ms，远小于 56 ms overlay RTT。
- 28 层逐层远程仍约 1.57 s/token。
- 28 层合成一个 block 后约 57-58 ms/token。
- block-wise speedup：FP16 约 26.90x，INT8 约 27.38x。

这组数据把旧的 lower-bound 推进为真实常驻 worker 原型：

> persistent worker + block-wise execution 可以把 all-edge remote LoRA 从不可用的逐层 1.5s/token 降到一次 RTT 量级。

## 4. Design Point 2：Precision-aware Activation Transport

### 本轮新增 proxy 数据

输入是 Qwen3-0.6B + Meow-LoRA 的真实 activation compression 结果，覆盖 196 个 layer/module units。

| policy | bytes reduction vs FP16 | mean relative error | p95 error | precision mix |
|---|---:|---:|---:|---|
| all FP16 | 0.0% | 0.0000 | 0.0000 | FP16=196 |
| all INT8 | 50.0% | 0.0209 | 0.0521 | INT8=196 |
| all INT4 | 75.0% | 0.3111 | 0.6665 | INT4=196 |
| random mixed | 42.1% | 0.1311 | 0.5538 | FP16=65, INT8=65, INT4=66 |
| sensitivity strict | 39.6% | 0.0125 | 0.0271 | FP16=36, INT8=160 |
| sensitivity balanced | 50.0% | 0.0225 | 0.0681 | FP16=11, INT8=170, INT4=15 |
| sensitivity aggressive | 61.2% | 0.0905 | 0.2403 | FP16=1, INT8=107, INT4=88 |

### 解释

- all INT8 是一个强 baseline：字节减半，平均误差约 2.09%。
- all INT4 太激进：平均误差约 31.11%，p95 约 66.65%。
- random mixed 不好：字节只减少 42.1%，但平均误差已经到 13.11%。
- sensitivity-balanced 可以做到和 all INT8 类似的字节节省，同时只把 15/196 个低敏感 unit 降到 INT4。
- sensitivity-strict 更保守，平均误差降到 1.25%，但字节节省只有 39.6%。

这说明：

> 动态精度选择不是为了替代 INT8，而是为了在 FP16、INT8、INT4 之间形成可调的 latency-quality knob。

### 下一步实验

任务级验证：

- 在真实 inference 中分别运行 all FP16、all INT8、all INT4、random mixed、sensitivity-aware mixed。
- 指标：task accuracy / hit rate、quality retention、bytes/token、P95 TPOT。
- 任务：Meow/Woof/Oink、3B GSM8K、中文纠错更难集。

### 已补任务级验证

本轮进一步补了真实 inference 任务级 precision policy 实验：

```text
multiLora/experiments/run_precision_policy_quality.py
multiLora/experiments/precision_policy_quality_summary_20260626.json
```

Qwen3-0.6B Meow-LoRA：

| policy | correct / total | hit rate | target count | precision mix |
|---|---:|---:|---:|---|
| none | 0 / 3 | 0.00 | 0 | {} |
| fp16 | 3 / 3 | 1.00 | 15 | FP16=196 |
| int8 | 3 / 3 | 1.00 | 15 | INT8=196 |
| int4 | 3 / 3 | 1.00 | 15 | INT4=196 |
| random mixed | 3 / 3 | 1.00 | 15 | FP16=65, INT8=65, INT4=66 |
| sensitivity strict | 3 / 3 | 1.00 | 15 | FP16=36, INT8=160 |
| sensitivity balanced | 3 / 3 | 1.00 | 15 | FP16=11, INT8=170, INT4=15 |
| sensitivity aggressive | 3 / 3 | 1.00 | 15 | FP16=1, INT8=107, INT4=88 |

解释：

- Meow 是一个简单且强触发的 adapter 行为，任务级输出对 INT4 也很鲁棒。
- 这说明 toy adapter 不能单独用来证明 precision-aware 优于 fixed precision。
- 但它可以作为 sanity check：hook 只影响 LoRA branch，没有破坏 full LoRA 行为。

Qwen2.5-3B GSM8K LoRA，10 条初测：

| policy | correct / total | hit rate | target count | precision mix |
|---|---:|---:|---:|---|
| none | 4 / 10 | 0.40 | 4 | {} |
| fp16 | 5 / 10 | 0.50 | 5 | FP16=252 |
| int8 | 5 / 10 | 0.50 | 5 | INT8=252 |
| int4 | 3 / 10 | 0.30 | 3 | INT4=252 |
| random mixed | 5 / 10 | 0.50 | 5 | FP16=89, INT8=84, INT4=79 |

解释：

- INT8 保持了 FP16/full LoRA 的 5/10。
- all INT4 降到 3/10，比 no LoRA 的 4/10 还低，说明 INT4 不能作为全局默认策略。
- random mixed 在这 10 条样本上保持 5/10，但样本太小，不能证明随机策略稳定。

Qwen2.5-3B GSM8K LoRA，50 条复测：

| policy | correct / total | hit rate | target count | precision mix |
|---|---:|---:|---:|---|
| none | 16 / 50 | 0.32 | 19 | {} |
| fp16 | 18 / 50 | 0.36 | 18 | FP16=252 |
| int8 | 18 / 50 | 0.36 | 23 | INT8=252 |
| int4 | 16 / 50 | 0.32 | 19 | INT4=252 |
| random mixed | 17 / 50 | 0.34 | 23 | FP16=89, INT8=84, INT4=79 |
| sensitivity strict | 18 / 50 | 0.36 | 23 | FP16=13, INT8=239 |
| sensitivity balanced | 19 / 50 | 0.38 | 24 | FP16=5, INT8=202, INT4=45 |
| sensitivity aggressive | 16 / 50 | 0.32 | 19 | FP16=2, INT8=113, INT4=137 |

新增解释：

- 50 条复测后，full LoRA/FP16 从 no LoRA 的 16/50 提升到 18/50，说明这个 LoRA 对当前简化 math prompts 的增益存在但较弱。
- INT8 仍保持 FP16 的 18/50，可作为强 baseline。
- INT4 回到 no LoRA 的 16/50，说明激进压缩会抹掉 adapter 带来的小幅收益。
- random mixed 从 10 条中的 5/10 退到 17/50，低于 FP16/INT8 的 18/50，说明随机混合不能作为最终策略。
- 新增 Qwen2.5-3B 自身 profile 后，sensitivity-balanced 达到 19/50，超过 FP16/INT8 的 18/50，同时只把 45/252 个 unit 降到 INT4。
- sensitivity-aggressive 使用 137/252 个 INT4 后回落到 16/50，说明过度使用 INT4 会破坏 adapter 效用。

Qwen2.5-3B GSM8K-50 activation profile：

| method | mean relative error | p50 | p95 | max |
|---|---:|---:|---:|---:|
| INT8 | 0.0119 | 0.0091 | 0.0267 | 0.1309 |
| INT4 | 0.2776 | 0.2212 | 0.7153 | 0.9169 |

当前能支撑的谨慎结论：

> task-level results confirm that precision choice can affect adapter utility:
> INT8 is a strong baseline, all-INT4 can erase the adapter's gain, and
> sensitivity-balanced mixed precision can improve the quality/bytes tradeoff
> on the current 3B GSM8K-50 task.

## 5. Design Point 3：CUDA/C++ Fused Low-bit Backend

### 要证明什么

Precision-aware transport 不能只停留在 wire format。FP16、INT8、INT4 或其他
low-bit 选择只有在 codec 和 LoRA compute 被硬件友好地融合时，才能稳定转化为
latency/resource gain。

当前 NumPy worker 中 localhost 下 INT4 比 INT8 慢，并不说明 INT4 方向错误，而是说明：

```text
packed payload -> NumPy unpack/dequant -> FP16/FP32 buffer -> generic GEMM
```

这条路径把 INT4 的 payload/GEMM 收益消耗在 bit unpack、astype、scale 和临时数组上。更合理的执行路径是：

```text
packed payload -> CUDA/C++ fused unpack + dequant + xA -> cuBLAS/CUTLASS B -> packed delta
```

或者进一步让 GPU kernel 直接消费 packed INT4/INT8 block。

### 已有支撑角度

实现分解：

- NumPy INT4 protocol 已证明 payload 可以减半，但 codec 开销明显。
- CUDA decode-only 已证明 unpack/dequant 可以从毫秒级降到微秒级。
- fused xA + cuBLAS B 已证明完整 LoRA residual 可以做到 0.02-0.06 ms 级。
- CUDA backend projection 已估计 batch=8 INT4 overlay RTT 可从 72.19 ms 降到 65.77 ms。

关键数据：

| batch | dtype | NumPy worker compute | CUDA decode | fused xA + cuBLAS B | speedup vs NumPy |
|---:|---|---:|---:|---:|---:|
| 1 | INT8 | 0.255 ms | 0.006753 ms | 0.017356 ms | 14.7x |
| 1 | INT4 | 0.693 ms | 0.006916 ms | 0.017760 ms | 39.0x |
| 4 | INT8 | 1.363 ms | 0.008399 ms | 0.034671 ms | 39.3x |
| 4 | INT4 | 2.935 ms | 0.008370 ms | 0.036397 ms | 80.6x |
| 8 | INT8 | 3.221 ms | 0.010095 ms | 0.055047 ms | 58.5x |
| 8 | INT4 | 6.042 ms | 0.010407 ms | 0.058321 ms | 103.6x |

### 当前结论

> low-bit transport 的关键 claim 不是“INT4 一定快”，而是“scheduler 必须把
> dtype 和 implementation 绑定建模”。同样是 INT4，NumPy transport、CUDA
> codec、fused kernel 和 hardware-aware packed kernel 是不同 execution option。

代价模型应写成：

```text
cost(dtype, implementation) =
    network_transfer(dtype)
  + codec_cost(dtype, implementation)
  + lora_compute(dtype, implementation)
  + output_pack(dtype, implementation)
```

### 下一步实验

- 把 persistent TCP worker 的 NumPy backend 替换为 CUDA/C++ backend。
- 支持 INT8/INT4 packed activation 输入，server 端 fused unpack/dequant + xA。
- B projection 先接 cuBLAS/CUTLASS，之后再评估完整 fused residual kernel。
- 重跑 batch=1/4/8/16 overlay replay 和 Jetson localhost replay。
- 指标：server decode、GEMM、encode、worker time、network bytes、P50/P95 RTT、SLO attainment。

## 6. Design Point 4：Quality-aware Layer Placement

### 本轮聚合数据

| experiment | none | full | best partial | worst partial | spread |
|---|---:|---:|---|---|---:|
| Meow | 0.00 | 1.00 | late=1.00 | early=0.00 | 1.00 |
| Woof | 0.00 | 1.00 | late=0.67 | early=0.00 | 0.67 |
| Oink | 0.00 | 1.00 | late=1.00 | early=0.00 | 1.00 |
| Qwen2.5-1.5B CSC | 0.80 | 0.80 | middle=1.00 | early/late=0.80 | 0.20 |
| Qwen2.5-3B GSM8K | 0.40 | 0.50 | early/late/random=0.50 | middle=0.30 | 0.20 |
| Qwen2.5-3B GSM8K-50 | 0.32 | 0.36 | random=0.36 | middle=0.30 | 0.06 |
| Qwen2.5-3B GSM8K-50 random seeds | 0.32 | 0.36 | random seed1/2/4=0.36 | random seed3=0.32 | 0.04 |
| Qwen2.5-7B CSC | 1.00 | 1.00 | early/late/random=1.00 | middle=0.90 | 0.10 |

### 解释

- 层段选择确实影响任务输出。
- small animal-noise LoRA 中 late8 明显优于 early8。
- 3B GSM8K 中 middle8 低于 full/random，在 10 条和 50 条上方向一致。
- 3B GSM8K-50 的 random-k8 seeds 1-5 分布为 16-18/50，均值 17.4/50；说明 random partial 有机会接近 full，但不是稳定等价于 full。
- 50 条复测显示 3B GSM8K LoRA 的总体收益较小，说明需要更难、更正式的数学 benchmark 来放大 adapter 差异。
- 1.5B/7B 中文纠错存在样本过易或 ceiling effect，不能强 claim。

这说明：

> placement 不能只按 latency 或层数决定，需要 adapter/task-specific quality signal。

### 下一步实验

- benchmark 扩到 50-100 条 prompts。
- 做 top-k、leave-one-out、per-layer sensitivity profiling。
- 把 layer quality score 输入 scheduler。
- 指标：quality retention、privacy exposure、latency。

## 7. Design Point 5：Cache-aware Scheduling

### 本轮新增 Zipf LRU proxy

用 Zipf(alpha=1.2) 模拟 1000 个 adapter、5000 个请求。cold load 使用实测 p95。

64 MB adapter：

| cache slots | hit rate | mean load penalty | p95 load penalty |
|---:|---:|---:|---:|
| 8 | 37.58% | 10.50 ms | 16.83 ms |
| 32 | 60.62% | 6.63 ms | 16.83 ms |
| 128 | 78.20% | 3.67 ms | 16.83 ms |

512 MB adapter：

| cache slots | hit rate | mean load penalty | p95 load penalty |
|---:|---:|---:|---:|
| 8 | 37.58% | 79.05 ms | 126.64 ms |
| 32 | 60.62% | 49.87 ms | 126.64 ms |
| 128 | 78.20% | 27.61 ms | 126.64 ms |

### 解释

- 大 adapter 下，cache miss 的平均 penalty 足以破坏 100 ms/token SLO。
- 增大 effective cache residency 可以显著降低 mean penalty。
- 但 p95 仍由 cold miss 决定，所以还需要 prefetch 和 admission control，而不只是 LRU。

### 本轮新增 workload/cache scheduler proxy

进一步用 Zipf adapter popularity + Poisson arrivals 生成 5000 个请求，把
persistent remote LoRA block 的 TPOT、base TTFT 和 adapter cold-load penalty
组合起来，比较 `no_cache`、`lru`、`static_hot_prefetch` 三类策略。

其中 remote LoRA path 使用 Qwen3-0.6B persistent NumPy worker 的实测
block28 INT8 结果：57.55 ms/token。TTFT SLO 设为 120 ms。

64 MB adapter：

| cache slots | policy | hit rate | mean TTFT | p95 TTFT | TTFT SLO attainment |
|---:|---|---:|---:|---:|---:|
| 8 | no_cache | 0.0% | 99.37 ms | 99.37 ms | 100.0% |
| 8 | lru | 35.5% | 93.41 ms | 99.37 ms | 100.0% |
| 8 | static_hot_prefetch | 54.4% | 90.22 ms | 99.37 ms | 100.0% |
| 32 | lru | 59.3% | 89.39 ms | 99.37 ms | 100.0% |
| 32 | static_hot_prefetch | 72.2% | 87.23 ms | 99.37 ms | 100.0% |
| 128 | lru | 77.5% | 86.33 ms | 99.37 ms | 100.0% |
| 128 | static_hot_prefetch | 85.6% | 84.97 ms | 99.37 ms | 100.0% |

512 MB adapter：

| cache slots | policy | hit rate | mean TTFT | p95 TTFT | TTFT SLO attainment |
|---:|---|---:|---:|---:|---:|
| 8 | no_cache | 0.0% | 209.18 ms | 209.18 ms | 0.0% |
| 8 | lru | 35.5% | 164.28 ms | 209.18 ms | 35.5% |
| 8 | static_hot_prefetch | 54.4% | 140.27 ms | 209.18 ms | 54.4% |
| 32 | lru | 59.3% | 134.06 ms | 209.18 ms | 59.3% |
| 32 | static_hot_prefetch | 72.2% | 117.80 ms | 209.18 ms | 72.2% |
| 128 | lru | 77.5% | 111.01 ms | 209.18 ms | 77.5% |
| 128 | static_hot_prefetch | 85.6% | 100.78 ms | 209.18 ms | 85.6% |

这个结果说明：

- 小 adapter 的 cold load 对 TTFT 影响有限，cache 主要优化平均延迟。
- 512 MB adapter 下，是否 cache hit 直接决定请求能否满足 120 ms TTFT SLO。
- hot-prefetch 比纯 LRU 更适合 skewed multi-tenant workload。
- p95 TTFT 仍然由冷门 adapter 的 miss 决定，因此最终 scheduler 需要 admission control、prefetch window、hot adapter pinning 和可能的降级策略，而不是只做本地 LRU。

### 本轮新增 request-rate sweep + queue proxy

进一步把 edge LoRA worker 建模为有限服务资源。这个 proxy 不是完整 serving
系统，但可以回答一个关键 motivation 问题：

> cache-aware scheduling 和 multi-LoRA batching 是否必须联合设计？

设定：

- 512 MB adapter。
- 1000 个 adapters，Zipf(alpha=1.2)，5000 个请求。
- remote path 使用 block28 INT8 persistent worker：57.55 ms/token。
- cold load 使用 Jetson 512 MB adapter p95：126.64 ms。
- cache miss 会阻塞 edge worker。
- TTFT SLO = 120 ms。

128 cache slots 下的关键结果：

| effective batch | arrival rate | policy | hit rate | mean TTFT | p95 queue | worker util | TTFT SLO |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2 req/s | lru | 77.5% | 122.5 ms | 85.0 ms | 0.17 | 69.8% |
| 1 | 2 req/s | static_hot_prefetch | 85.0% | 110.0 ms | 55.4 ms | 0.15 | 78.1% |
| 1 | 8 req/s | lru | 77.5% | 234.0 ms | 451.6 ms | 0.67 | 33.2% |
| 1 | 8 req/s | static_hot_prefetch | 85.0% | 172.9 ms | 279.8 ms | 0.60 | 46.4% |
| 4 | 8 req/s | lru | 77.5% | 137.9 ms | 139.9 ms | 0.34 | 61.5% |
| 4 | 8 req/s | static_hot_prefetch | 85.0% | 116.7 ms | 111.0 ms | 0.26 | 73.3% |
| 4 | 16 req/s | lru | 77.5% | 239.6 ms | 493.2 ms | 0.67 | 35.5% |
| 4 | 16 req/s | static_hot_prefetch | 85.0% | 149.5 ms | 214.9 ms | 0.52 | 55.8% |
| 4 | 24 req/s | lru | 77.5% | 2250.3 ms | 5022.5 ms | 1.01 | 2.3% |
| 4 | 24 req/s | static_hot_prefetch | 85.0% | 268.5 ms | 560.2 ms | 0.78 | 30.2% |

解释：

- 只做 cache-aware，不能保证高负载下的 queue tail。
- effective batch=4 把 8 req/s 下 static-hot-prefetch 的 SLO attainment 从 46.4% 提到 73.3%。
- 在 16 req/s 以上，即使 cache hit 较高，cold-miss burst 仍会显著推高 p95 queue。
- 24 req/s 下 LRU worker utilization 已接近或超过 1，系统进入排队失稳区；hot-prefetch 仍能保持更低 utilization 和更高 SLO。
- 这支撑 unified scheduler 需要同时看 cache state、batching opportunity、arrival pressure 和 SLO，而不是只做静态 cache policy。

### 下一步实验

- 实现 cache-aware scheduler：prefetch、pin hot adapter、evict cold adapter。
- 用 Zipf + Poisson workload 跑 request-rate sweep。
- 指标：P95 TTFT、cache hit rate、cold-load p95、SLO attainment。

## 8. Design Point 6：Multi-LoRA / Multi-request Batching

### 本轮聚合数据

| hidden | rank | single per-request | batched per-request | speedup | total requests |
|---:|---:|---:|---:|---:|---:|
| 4096 | 64 | 26.40 us | 5.78 us | 4.57x | 128 |
| 5120 | 64 | 26.67 us | 5.80 us | 4.60x | 128 |
| 5120 | 32 | 24.74 us | 2.83 us | 8.73x | 128 |

### 解释

- 单请求 LoRA GEMM 太小，边端 GPU 利用率低。
- 多 adapter、多 request 合批后，per-request compute 明显下降。
- rank 越低，合批后的 per-request 下降越明显。

### 下一步实验

- 在 persistent worker 中实现 adapter/rank bucket。
- 输入 Poisson request arrival。
- 指标：edge GPU utilization、queueing delay、P95 TPOT、throughput under SLO。

## 9. Design Point 7：Unified Scheduler / Pareto Tradeoff

### 本轮新增 policy Pareto proxy

该表把已有实测组件数据组合起来，比较不同 policy 的 latency-quality-privacy tradeoff。
注意：这是 proxy，不是最终 end-to-end serving result。

| policy | latency proxy | quality retention | privacy exposure | bytes factor | SLO 100ms | SLO 250ms |
|---|---:|---:|---:|---:|---|---|
| no_lora | 0.00 ms | 0.000 | 0.00 | 0.000 | pass | pass |
| all_cloud_full_lora | 0.00 ms | 1.000 | 1.00 | 0.000 | pass | pass |
| edge_lora_remote_per_layer_fp16 | 1802.53 ms | 1.000 | 0.00 | 1.000 | fail | fail |
| edge_lora_remote_block_fp16 | 68.22 ms | 1.000 | 0.00 | 1.000 | pass | pass |
| all_edge_block_int8 | 60.48 ms | 0.979 | 0.00 | 0.500 | pass | pass |
| quality_aware_edge8_int8 | 60.48 ms | 1.000 | 0.00 | 0.125 | pass | pass |
| precision_aware_balanced | 34.11 ms | 0.977 | 0.00 | 0.500 | pass | pass |
| precision_aware_strict | 41.18 ms | 0.987 | 0.00 | 0.604 | pass | pass |
| batching_aware_block_int8_b8 | 54.86 ms | 0.979 | 0.00 | 0.500 | pass | pass |
| cache_unaware_512mb | 139.53 ms | 0.979 | 0.00 | 0.500 | fail | pass |
| cache_aware_512mb | 88.09 ms | 0.979 | 0.00 | 0.500 | pass | pass |

### 解释

- all_cloud 是质量/延迟上界，但 privacy exposure=1。
- edge_lora_remote_per_layer 保护 LoRA 权重隐私但完全不可用。
- block-wise 让 remote edge-owned LoRA 从 1802 ms 降到 68 ms。
- precision-aware proxy 显示有机会进一步降低 payload/latency。
- cache-aware 在 512 MB adapter 场景下能把 proxy latency 从 139.53 ms 降到 88.09 ms，使 100 ms SLO 从 fail 变成 pass。

### 本轮新增 workload-level unified policy Pareto proxy

进一步把 request-rate sweep、cache/queue、batching 和 3B GSM8K 任务级质量组合起来，
在同一个 workload scenario 下比较 baseline：

- 512 MB adapter。
- arrival rate = 8 req/s。
- cache slots = 128。
- TTFT SLO = 120 ms。
- quality source = Qwen2.5-3B GSM8K 50 条 prompt 复测。
- workload source = `workload_cache_scheduler_sweep_512mb_batch1/batch4_20260626.json`。

关键结果：

| policy | type | mean TTFT | p95 TTFT | TTFT SLO | quality retention | privacy exposure | bytes factor | cache hit | p95 queue | dominated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| no_lora | quality lower bound | 25.0 ms | 25.0 ms | 100.0% | 0.889 | 0.0 | 0.000 | 1.000 | 0.0 ms | no |
| all_cloud_full_lora | privacy upper-risk bound | 25.0 ms | 25.0 ms | 100.0% | 1.000 | 1.0 | 0.000 | 1.000 | 0.0 ms | no |
| edge_no_cache_int8_batch1 | cache-unaware | 140763.0 ms | 266154.0 ms | 0.0% | 1.000 | 0.0 | 0.500 | 0.000 | 265944.8 ms | yes |
| edge_lru_int8_batch1 | cache only | 234.0 ms | 578.1 ms | 33.2% | 1.000 | 0.0 | 0.500 | 0.775 | 451.6 ms | yes |
| edge_hot_prefetch_int8_batch1 | cache only | 172.9 ms | 399.0 ms | 46.4% | 1.000 | 0.0 | 0.500 | 0.850 | 279.8 ms | yes |
| edge_hot_prefetch_int8_batch4 | cache + batching | 116.7 ms | 218.6 ms | 73.3% | 1.000 | 0.0 | 0.500 | 0.850 | 111.0 ms | yes |
| edge_hot_prefetch_int4_batch4 | aggressive precision | 116.7 ms | 218.6 ms | 73.3% | 0.889 | 0.0 | 0.250 | 0.850 | 111.0 ms | yes |
| ours_cache_batch_precision | unified scheduler proxy | 116.7 ms | 218.6 ms | 73.3% | 1.056 | 0.0 | 0.465 | 0.850 | 111.0 ms | no |

解释：

- `all_cloud_full_lora` 仍是质量/延迟上界，但 privacy exposure=1。
- `no_lora` 是零隐私暴露和零网络开销的下界，但 50 条 3B GSM8K 质量只有 full LoRA 的 88.9%。
- `edge_no_cache_int8_batch1` 在 512 MB adapter 下完全不可用，说明 cache state 必须进入 scheduler。
- LRU 和 hot-prefetch 提升 cache hit rate，但 batch1 下 queue tail 仍然太高。
- hot-prefetch + batch4 把 private LoRA SLO 提到 73.3%，说明 cache-aware 和 batching-aware 必须联合。
- INT4 虽然把 bytes factor 降到 0.25，但 50 条 3B GSM8K 上退回到 no-LoRA 水平，不能作为默认策略。
- sensitivity-balanced mixed precision 在当前 50 条任务上达到 quality retention=1.056，bytes factor=0.465，因此在 proxy 中支配固定 INT8。
- 这个结果不应被过度解释为“mixed precision 总能提升质量”；更合理的解释是：per-adapter sensitivity profile 可以作为 scheduler 的质量约束信号，避免 random/aggressive mixed precision 的质量损失。

### 下一步实验

把 proxy 变成真实 scheduler：

- 输入：SLO、adapter id、cache state、layer quality score、payload model。
- 输出：remote layers、block size、precision mix、batching plan。
- 对比：fixed_edge_k、fixed_int8_block、cache_unaware、batching_unaware、ours_full_scheduler。
- 指标：P95 TTFT、P95 TPOT、SLO attainment、quality retention、privacy exposure、network bytes/token。

### 本轮新增 trace-level scheduler proxy

为避免 unified Pareto 只停留在静态 policy 表，本轮进一步新增一个逐请求 scheduler
proxy。它生成 Zipf + Poisson request trace，并为每个请求记录：

- adapter id。
- cache hit/miss。
- queue delay。
- precision policy。
- bytes factor。
- quality retention。
- TTFT 和 SLO hit。

实验文件：

```text
multiLora/experiments/trace_level_unified_scheduler_sim.py
multiLora/experiments/trace_level_unified_scheduler_512mb_r8_20260626.json
```

场景：

- 512 MB adapter。
- 1000 adapters，5000 requests。
- arrival rate = 8 req/s。
- cache slots = 128。
- effective batch size = 4。
- TTFT SLO = 120 ms。
- cold load p95 = 126.64 ms。
- INT8 remote TPOT = 57.55 ms。
- quality source = Qwen2.5-3B GSM8K-50。

结果：

| policy | TTFT SLO | mean TTFT | p95 TTFT | p95 queue | cache hit | bytes factor | quality retention | worker util | precision decisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| no_lora | 100.0% | 25.0 ms | 25.0 ms | 0.0 ms | 100.0% | 0.000 | 0.889 | 0.00 | none=5000 |
| all_cloud_full_lora | 100.0% | 25.0 ms | 25.0 ms | 0.0 ms | 100.0% | 0.000 | 1.000 | 0.00 | fp16=5000 |
| edge_no_cache_int8_batch1 | 0.0% | 144730.8 ms | 276089.0 ms | 275879.8 ms | 0.0% | 0.500 | 1.000 | 1.46 | int8=5000 |
| edge_hot_prefetch_int8_batch4 | 72.7% | 117.5 ms | 217.3 ms | 113.9 ms | 85.0% | 0.500 | 1.000 | 0.26 | int8=5000 |
| edge_hot_prefetch_int4_batch4 | 77.2% | 85.6 ms | 180.4 ms | 101.3 ms | 85.0% | 0.250 | 0.889 | 0.21 | int4=5000 |
| edge_hot_prefetch_balanced_batch4 | 73.3% | 113.0 ms | 212.0 ms | 111.3 ms | 85.0% | 0.465 | 1.056 | 0.26 | balanced=5000 |
| ours_dynamic_slo_quality | 77.1% | 104.7 ms | 181.0 ms | 102.3 ms | 85.0% | 0.410 | 1.013 | 0.24 | balanced=3727, int4=1273 |

解释：

- `edge_no_cache_int8_batch1` worker utilization > 1，进入排队失稳，SLO 为 0。
- 固定 INT8 保持质量，但在 cold miss 和 queue 下 SLO 只有 72.7%。
- 固定 INT4 改善 SLO 和 bytes，但质量退回到 no-LoRA 水平，不适合作为默认。
- 固定 sensitivity-balanced 保持最好质量，但不是最优 SLO。
- `ours_dynamic_slo_quality` 在预测 TTFT 会超过 SLO 时把部分请求临时降到 INT4：5000 个请求中 1273 个使用 INT4、3727 个使用 balanced。它把 SLO 提高到 77.1%，mean bytes factor 降到 0.410，同时 quality retention 仍为 1.013。

这说明：

> scheduler 不应该只选择一个全局精度。更合理的是把 sensitivity-balanced 作为默认质量保护策略，并在 queue/cold-load 压力下对部分请求使用 INT4 作为 SLO rescue knob。

### 本轮新增 CUDA-cost-aware scheduler proxy

前面的 trace-level scheduler 使用 NumPy worker anchor 和 bytes factor 线性缩放 remote TPOT。
在 persistent CUDA worker、mixed wire 和 batch sweep 已补齐后，本轮新增一个更贴近当前实现的 scheduler proxy：

```text
multiLora/experiments/trace_level_cuda_cost_scheduler_sim.py
multiLora/experiments/trace_level_cuda_cost_scheduler_512mb_b8_remote_tpot_loadblocks_20260626.json
multiLora/experiments/trace_level_cuda_cost_scheduler_summary_20260626.json
```

设置：

- 使用 persistent CUDA worker batch=8 的实测 RTT/compute/bytes。
- 512 MB adapter，1000 adapters，Zipf(alpha=1.2)，5000 requests。
- arrival rate = 8 req/s，cache slots = 128。
- cold load 会阻塞 edge worker。
- TTFT SLO = 120 ms。

结果：

| policy | SLO | mean TTFT | p95 TTFT | p95 queue | mean bytes | quality | precision decisions |
|---|---:|---:|---:|---:|---:|---:|---|
| fixed INT8 CUDA | 73.1% | 124.0 ms | 218.4 ms | 103.0 ms | 229,380 | 1.000 | INT8=5000 |
| fixed INT4 CUDA | 73.4% | 121.6 ms | 216.1 ms | 102.5 ms | 114,692 | 0.889 | INT4=5000 |
| fixed balanced INT8-wire CUDA | 73.4% | 122.5 ms | 216.9 ms | 102.7 ms | 197,267 | 1.056 | balanced=5000 |
| fixed balanced mixed-wire CUDA | 73.0% | 124.5 ms | 218.9 ms | 103.2 ms | 185,531 | 1.056 | balanced=5000 |
| dynamic INT8-wire CUDA | 73.4% | 122.3 ms | 216.1 ms | 102.6 ms | 175,286 | 1.011 | balanced=3669, INT4=1331 |
| dynamic mixed-wire CUDA | 73.4% | 123.7 ms | 216.1 ms | 102.7 ms | 166,504 | 1.011 | balanced=3657, INT4=1343 |

关键解释：

- 相比 fixed INT8，dynamic INT8-wire 在 SLO 基本持平时减少约 23.6% activation bytes，并略高于 fixed INT8 的 quality retention。
- fixed balanced 保留最高质量，但 bytes 更高；dynamic policy 用部分 INT4 rescue 换取更低 bytes。
- dynamic mixed-wire 比 dynamic INT8-wire 再少约 5.0% bytes，但 mean TTFT 增加约 1.43 ms，说明 naive mixed segment execution 的 overhead 进入 scheduler cost。
- 在 CUDA backend 下，queue/SLO 主要仍由 cold-load blocking 和 remote RTT 决定，单纯优化 compute 不足以解决 runtime scheduling。

这进一步支撑 unified scheduler 的设计：

> scheduler 需要同时看 cache/cold-load、network/RTT、precision quality、wire bytes 和 backend implementation cost。mixed precision 不应作为固定优化，而应作为带实现代价的 execution option。

### 最终 baseline 和指标设计

最终 evaluation 不应该只比较“ours vs one baseline”，而要覆盖不同设计点对应的固定策略：

| baseline | 要回答的问题 |
|---|---|
| no_lora | 不用 adapter 的质量下界和延迟/隐私上界是什么 |
| all_cloud_full_lora | 把完整 LoRA 放在云端的质量/延迟上界，以及隐私暴露代价 |
| all_edge_full_model | base + LoRA 都在 64GB Jetson 时，edge-only 是否已经足够 |
| edge_lora_remote_per_layer | base 在 5090、LoRA 在 Jetson 时，naive 每层远程调用是否不可行 |
| edge_lora_remote_block_fp16 | 只改变通信粒度后能带来多少收益 |
| fixed_edge_k | 固定远程 k 层是否足够，作为 quality-aware placement 的对照 |
| fixed_early/middle/late_k | 不同层段固定选择是否稳定 |
| random_edge_k | 随机 placement 是否会破坏质量 |
| fixed_int8_block | INT8 是否是一个强通用 baseline |
| fixed_int4_block | INT4 的激进压缩是否会引入质量风险 |
| random_mixed_precision | 动态精度选择是否需要 sensitivity signal |
| cache_unaware | 不看 cache state 时的 TTFT tail 和 SLO 损失 |
| batching_unaware | 不做 multi-LoRA batching 时的边端 GPU 利用率损失 |
| ours_full_scheduler | 联合考虑 latency、cache、payload、quality 的完整策略 |

如果能复现或模拟已有系统，还可以加两个 system-level baseline：

| baseline | 说明 |
|---|---|
| vLLM/S-LoRA style all-cloud | 标准云端 multi-LoRA serving，对比吞吐和质量，但 privacy exposure=1 |
| InfiniLoRA-like disaggregated LoRA server | 对比 multi-tenant/cache/workload 方法，但需要说明它不是 edge-owned privacy 场景 |

正式指标建议分成四组：

| 指标组 | 具体指标 | 支撑的 claim |
|---|---|---|
| latency/serving | P50/P95 TTFT、average TPOT、P95/P99 TPOT、SLO attainment、throughput under SLO | remote LoRA 是否可服务化 |
| quality | task accuracy、quality retention、FP16/INT8/INT4 delta error、cosine similarity to FP16 residual | partial placement 和动态精度是否保持任务质量 |
| privacy/exposure | cloud LoRA exposure ratio、cloud LoRA parameter ratio、edge-owned ratio、privacy budget violation rate | 私有 adapter 是否仍主要留在边端 |
| resource/system | network bytes/token、cache hit rate、cold-load p95、edge GPU utilization、adapters per batch、precision mix | payload、cache、batching 是否真的被 scheduler 优化 |

其中最重要的主图可以是 latency-quality-privacy Pareto frontier：

- x 轴：P95 TPOT 或 P95 TTFT。
- y 轴：quality retention 或 task accuracy。
- 点大小/颜色：privacy exposure 或 network bytes/token。
- 每个点代表一个 baseline/policy。

期望结论不是“ours 在所有单项指标都第一”，而是：

> 在 privacy exposure 受限时，ours 在 SLO attainment、quality retention 和 network/cache/resource 开销之间给出更好的 Pareto tradeoff。

### 必补：all-edge-full-model baseline

因为当前 Jetson 是 64GB 版本，最终 evaluation 必须加入：

```text
all_edge_full_model = base model + LoRA adapter both on Jetson
```

这个 baseline 不能再用“可能放不下”简单带过。对 64GB Jetson，更合理的假设是：

- 0.6B/1.5B/3B 基本能放下。
- 7B 大概率也能放下。
- 真正要测的是 TPOT、TTFT、max batch、KV cache、吞吐和功耗。

建议测试矩阵：

| model/task | Jetson all-edge | 5090 all-cloud | hybrid |
|---|---|---|---|
| Qwen3-0.6B + animal LoRA | base only, base+LoRA | base+LoRA | cloud base + edge LoRA block |
| Qwen2.5-1.5B + CSC LoRA | base only, base+LoRA | base+LoRA | cloud base + edge LoRA block |
| Qwen2.5-3B + GSM8K LoRA | base only, base+LoRA | base+LoRA | cloud base + edge LoRA block |
| Qwen2.5-7B + CSC LoRA | base only, base+LoRA | base+LoRA | cloud base + edge LoRA block |

指标：

| metric | all-edge 要回答的问题 |
|---|---|
| TTFT | Jetson 本地 prefill 和模型加载是否可接受 |
| TPOT / tokens/s | Jetson 跑完整 base decode 是否慢于 hybrid/all-cloud |
| max batch size / concurrency | 64GB 容量是否能支持多用户 |
| peak memory / KV cache | 权重放得下后，KV cache 是否成为限制 |
| power | edge-only 能耗边界 |
| quality | all-edge full LoRA 的质量上界 |

论文里可写成三角对比：

> all-cloud 是性能/吞吐上界但隐私最弱；all-edge-full-model 是隐私上界但可能牺牲 latency/throughput；hybrid edge-owned LoRA 的目标是在 adapter 不上传云端的前提下，尽量接近 all-cloud 的 serving 性能。

### 2026-06-26 更新：最终对比对象与指标组织

更推荐把 baseline 分成三层，而不是放在一张混杂表里。

第一层是 end-to-end 主对比，用来回答系统是否有价值：

| baseline | 作用 | 预期现象 |
|---|---|---|
| no_lora | 质量下界、延迟下界、隐私最好 | 延迟最低，但 quality retention < 1 |
| all_cloud_full_lora | 质量/延迟上界、隐私最差 | 质量最好或接近最好，但 privacy exposure=1 |
| all_edge_full_model | base + LoRA 都在 64GB Jetson | 隐私最好；容量可能够，但 TPOT、batch、KV cache 和吞吐可能弱 |
| edge_lora_remote_per_layer | naive edge-owned LoRA remote path | TPOT 被 RTT 放大到不可接受 |
| edge_lora_remote_block_fp16 | 只做 block-wise，不做压缩/调度 | 比 per-layer 好很多，但 payload 和 cache 压力仍高 |
| fixed_int8_block | 强压缩固定策略 | 延迟/bytes 较好，质量通常接近 FP16，但不能处理所有 SLO |
| fixed_int4_block | 激进压缩固定策略 | bytes 和 SLO 好，但可能损伤 LoRA 效用 |
| static_hot_prefetch_int8_batch4 | cache + batching 固定策略 | 证明 cache/batching 有收益，但缺少质量感知动态选择 |
| ours_full_scheduler | 联合调度策略 | 在隐私受限下给出更好的 latency-quality-resource Pareto 点 |

第二层是设计点消融，用来证明每个模块不可替代：

| ablation | 去掉什么 | 对应 claim |
|---|---|---|
| no_blocking / block=1 | 去掉 block-wise RPC | 证明通信粒度是首要瓶颈 |
| no_precision_policy / all FP16 | 去掉精度选择 | 证明 payload 影响 TPOT/SLO |
| all INT8 / all INT4 / random mixed | 去掉 sensitivity signal | 证明动态精度需要质量/误差信号 |
| cache_unaware / LRU_only | 去掉 hot adapter awareness | 证明 cold load 会放大 TTFT tail |
| batching_unaware / batch1 | 去掉 multi-LoRA batching | 证明小 GEMM 需要合批提升利用率 |
| fixed_early/middle/late/random_k | 去掉 quality-aware placement | 证明层选择不能只靠固定规则 |
| no_slo_rescue | 不根据 queue/cold-load 降精度 | 证明逐请求动态策略能改善 SLO |

第三层是已有系统参考，用来帮助定位相关工作：

| system baseline | 对比方式 |
|---|---|
| vLLM / S-LoRA all-cloud | 作为云端 multi-LoRA serving 上界，对比吞吐和质量，但 privacy exposure=1 |
| InfiniLoRA-like disaggregated LoRA server | 作为 datacenter disaggregation 参考，对比 cache/SLO 思路；需要说明它不解决 edge-owned adapter privacy |

最终指标建议固定成四组，并在每张图里只突出一到两个核心指标：

| 指标组 | 核心指标 | 辅助指标 | 用来支撑 |
|---|---|---|---|
| latency / serving | P95 TTFT、P95 TPOT、SLO attainment | P50、P99、queueing delay、throughput under SLO | remote LoRA 是否可服务化 |
| quality | task accuracy、quality retention | delta relative error、cosine similarity、per-layer sensitivity | partial placement / mixed precision 是否保留 LoRA 效用 |
| privacy / exposure | cloud LoRA exposure ratio、cloud parameter ratio | privacy budget violation rate、edge-owned ratio | 私有 adapter 是否主要留在边端 |
| resource / system | network bytes/token、cache hit rate、edge GPU utilization | cold-load p95、precision mix、adapters per batch、eviction rate | scheduler 是否真正优化 payload/cache/batching |

最重要的图应该按 claim 组织：

| 图 | x 轴 | y 轴 | 对比对象 |
|---|---|---|---|
| Pareto frontier | P95 TTFT 或 P95 TPOT | quality retention | no_lora、all_cloud、fixed_int8、fixed_int4、ours |
| SLO curve | request rate 或 cache slots | SLO attainment | cache_unaware、LRU、hot_prefetch、ours |
| precision-quality curve | bytes/token | task accuracy / retention | FP16、INT8、INT4、random mixed、sensitivity-aware |
| placement ablation | placement policy | quality retention | early/middle/late/random/top-k/ours |
| resource breakdown | policy | bytes、cache miss、queue、edge util | fixed policy vs ours |

因此论文里的主结论可以写成：

> Compared with fixed cloud-only, edge-only, fixed-precision, and cache-unaware policies, the proposed scheduler improves the latency-quality-privacy Pareto frontier under an edge-owned LoRA constraint.

### 本轮新增：trace-level scheduler 的真实 RPC replay

为了把 trace-level proxy 往真实 runtime measurement 推进一步，本轮新增并运行了：

```text
multiLora/experiments/remote_lora_trace_replay_client.py
multiLora/experiments/remote_lora_trace_replay_ours_dynamic_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_fixed_int8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_fixed_int4_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_summary_20260626.json
multiLora/experiments/remote_lora_block_persistent_numpy_int4_smoke_20260626.json
```

实验设置：

- Jetson 运行 persistent NumPy LoRA block worker。
- 5090 作为 client，连接 Jetson `100.119.106.3`。
- replay 输入来自 `trace_level_unified_scheduler_512mb_r8_20260626.json` 的前 200 条 sample decisions。
- hidden=1024，rank=8，batch=1，block_size=28。
- 当前 worker 支持单一 wire dtype 的 block；因此 `sensitivity_balanced` 决策在 wire 上映射为 INT8，`int4` rescue 决策使用真实 INT4 wire encoding。

先补了 INT4 wire protocol：

| dtype | activation bytes / call | delta bytes / call | mean RTT |
|---|---:|---:|---:|
| INT8 | 28,676 | 28,676 | 57.24 ms |
| INT4 | 14,340 | 14,340 | 57.64 ms |

这说明 INT4 framing 正常工作，并把 payload 约减半；但在 batch=1/block28 的 overlay 路径下，端到端 RTT 仍主要由约 57 ms 网络往返主导。

trace replay 结果：

| policy | requests | scheduler decisions | wire dtype | mean activation bytes | mean RTT | p95 RTT |
|---|---:|---|---|---:|---:|---:|
| fixed INT8 | 200 | INT8=200 | INT8=200 | 28,676 | 58.12 ms | 58.58 ms |
| fixed INT4 | 200 | INT4=200 | INT4=200 | 14,340 | 57.94 ms | 58.03 ms |
| ours dynamic | 200 | balanced=144, INT4=56 | INT8=144, INT4=56 | 24,661.92 | 58.03 ms | 58.31 ms |

当前能支撑的结论：

- 逐请求动态 precision decision 已经可以通过真实 5090-to-Jetson persistent RPC 路径 replay。
- `ours_dynamic_slo_quality` 在这 200 条 sample trace 中把 56/200 个请求降到 INT4，使 mean activation bytes 从固定 INT8 的 28,676 降到 24,661.92，约减少 14.0%。
- p95 RTT 与固定 INT8 接近，因为当前实验是 batch=1 且 overlay RTT 主导；precision 对 latency 的收益会在更大 batch、更大 hidden/block 或更低 RTT 的网络下更明显。
- 因此这组数据更适合作为“scheduler decision 可落到真实 RPC runtime，且能减少 payload/resource”的证据，而不是最终端到端 latency 优势证据。

下一步要补：

- batch=4/8 的 trace replay，让 payload 差异真正进入 RTT。
- LAN baseline，区分 overlay RTT 主导和 payload/bandwidth 主导。
- worker 支持 per-layer mixed block，使 `sensitivity_balanced` 不再近似为 INT8 wire，而是真正按 FP16/INT8/INT4 layer mix 编码。

### 本轮新增：batch=4/8 trace replay sweep

继续沿用同一批 200 条 sample decisions，把 batch 从 1 扩到 4 和 8：

```text
multiLora/experiments/remote_lora_trace_replay_batch_sweep_20260626.json
```

结果汇总：

| batch | policy | mean activation bytes | mean RTT | p95 RTT | mean compute | wire dtype |
|---:|---|---:|---:|---:|---:|---|
| 1 | fixed INT8 | 28,676 | 58.12 ms | 58.58 ms | 0.139 ms | INT8=200 |
| 1 | fixed INT4 | 14,340 | 57.94 ms | 58.03 ms | 0.542 ms | INT4=200 |
| 1 | ours dynamic | 24,661.92 | 58.03 ms | 58.31 ms | 0.258 ms | INT8=144, INT4=56 |
| 4 | fixed INT8 | 114,692 | 66.92 ms | 64.57 ms | 2.483 ms | INT8=200 |
| 4 | fixed INT4 | 57,348 | 63.89 ms | 63.84 ms | 2.585 ms | INT4=200 |
| 4 | ours dynamic | 98,635.68 | 66.85 ms | 66.94 ms | 3.125 ms | INT8=144, INT4=56 |
| 8 | fixed INT8 | 229,380 | 72.59 ms | 99.96 ms | 5.375 ms | INT8=200 |
| 8 | fixed INT4 | 114,692 | 72.19 ms | 102.56 ms | 7.930 ms | INT4=200 |
| 8 | ours dynamic | 197,267.36 | 74.95 ms | 104.03 ms | 6.514 ms | INT8=144, INT4=56 |

对比固定 INT8：

| batch | dynamic payload reduction | dynamic mean RTT delta | INT4 payload reduction | INT4 mean RTT delta |
|---:|---:|---:|---:|---:|
| 1 | 14.0% | -0.08 ms | 50.0% | -0.18 ms |
| 4 | 14.0% | -0.07 ms | 50.0% | -3.03 ms |
| 8 | 14.0% | +2.36 ms | 50.0% | -0.39 ms |

新的解释：

- batch=1 时 RTT 主导，payload reduction 几乎不转化成端到端 latency。
- batch=4 时 payload 开始显形：固定 INT4 比固定 INT8 少约 57 KB activation bytes，mean RTT 低约 3.03 ms。
- dynamic policy 的平均 payload 稳定比 fixed INT8 少 14.0%，但因为 144/200 个请求仍按 INT8 wire replay，所以 mean RTT 更接近 fixed INT8。
- batch=8 下 tail latency 抖动和 NumPy INT4 decode/pack 开销开始干扰结果：固定 INT4 的 compute 从 5.375 ms 级 INT8 增到 7.930 ms，p95 RTT 反而略高。

因此这一轮更准确的结论是：

> batch 增大后，payload 开始影响真实 RPC latency；但当前 Python/NumPy INT4 worker 是协议原型，不代表优化后的 INT4 runtime。下一步需要 fused/compiled INT4 pack-decode 或至少把 quantization 开销从网络测量中拆开。

### 本轮新增：batch=8 server-side timing breakdown

为解释 batch=8 下 INT4 tail latency 不稳定，本轮进一步给 persistent worker
增加了 server-side timing breakdown：

```text
multiLora/experiments/remote_lora_trace_replay_b8_timing_breakdown_20260626.json
```

结果：

| policy | mean RTT | p95 RTT | compute | decode | GEMM | encode | activation bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed INT8 | 75.29 ms | 105.46 ms | 7.524 ms | 0.329 ms | 6.057 ms | 1.127 ms | 229,380 |
| fixed INT4 | 71.13 ms | 77.21 ms | 7.539 ms | 3.133 ms | 3.099 ms | 1.295 ms | 114,692 |
| ours dynamic | 85.91 ms | 125.13 ms | 9.176 ms | 1.113 ms | 6.900 ms | 1.151 ms | 197,267.36 |

INT4 vs INT8：

- activation bytes 减少 50.0%。
- mean RTT 降低 4.16 ms。
- GEMM 时间降低 2.96 ms。
- 但 NumPy INT4 decode 时间增加 2.80 ms。
- encode 时间增加 0.17 ms。
- 因此 server-side compute 几乎没有下降：7.539 ms vs 7.524 ms。

解释：

> INT4 的潜在收益确实存在：payload 减半，GEMM 更小。但当前 Python/NumPy INT4 unpack/decode 把 GEMM 节省吃掉了。因此这个 worker 只能证明 wire protocol 和调度路径可行，不能代表 optimized INT4 runtime。

这也给下一步实验提出了明确目标：

- 把 INT4/INT8 decode/encode 改成 compiled/CUDA kernel 或 vectorized C++ 实现。
- 更进一步，把 unpack + dequant + LoRA GEMM 做成 fused kernel，避免先还原成 FP32/FP16 activation 再调用通用 GEMM。
- 如果硬件和矩阵形状支持，可以让 GPU kernel 直接消费 packed low-bit activation/weight。
- 分离测量 network transfer time 和 server quant/dequant time。
- 在 optimized pack/decode 后重跑 batch=4/8/16，验证 INT4 是否稳定降低 p95 RTT。

### 本轮新增：Jetson localhost baseline，分离网络路径和本地 compute

为了区分 5090-to-Jetson overlay network 和 worker 本地处理开销，本轮新增：

```text
multiLora/experiments/run_localhost_trace_replay_suite.py
multiLora/experiments/remote_lora_trace_replay_localhost_suite_20260626.json
multiLora/experiments/remote_lora_trace_replay_overlay_vs_localhost_20260626.json
```

Jetson localhost 结果：

| batch | policy | mean RTT | p95 RTT | compute | activation bytes |
|---:|---|---:|---:|---:|---:|
| 1 | fixed INT8 | 0.372 ms | 0.382 ms | 0.255 ms | 28,676 |
| 1 | fixed INT4 | 0.807 ms | 0.819 ms | 0.693 ms | 14,340 |
| 1 | ours dynamic | 0.509 ms | 0.835 ms | 0.390 ms | 24,661.92 |
| 4 | fixed INT8 | 1.709 ms | 2.809 ms | 1.363 ms | 114,692 |
| 4 | fixed INT4 | 3.204 ms | 4.311 ms | 2.935 ms | 57,348 |
| 4 | ours dynamic | 2.060 ms | 4.150 ms | 1.734 ms | 98,635.68 |
| 8 | fixed INT8 | 3.839 ms | 6.169 ms | 3.221 ms | 229,380 |
| 8 | fixed INT4 | 6.485 ms | 9.111 ms | 6.042 ms | 114,692 |
| 8 | ours dynamic | 4.612 ms | 8.901 ms | 4.026 ms | 197,267.36 |

Overlay vs localhost mean RTT gap：

| batch | policy | overlay mean RTT | localhost mean RTT | gap |
|---:|---|---:|---:|---:|
| 1 | fixed INT8 | 58.12 ms | 0.37 ms | 57.74 ms |
| 1 | fixed INT4 | 57.94 ms | 0.81 ms | 57.13 ms |
| 1 | ours dynamic | 58.03 ms | 0.51 ms | 57.52 ms |
| 4 | fixed INT8 | 66.92 ms | 1.71 ms | 65.21 ms |
| 4 | fixed INT4 | 63.89 ms | 3.20 ms | 60.69 ms |
| 4 | ours dynamic | 66.85 ms | 2.06 ms | 64.79 ms |
| 8 | fixed INT8 | 72.59 ms | 3.84 ms | 68.75 ms |
| 8 | fixed INT4 | 72.19 ms | 6.49 ms | 65.71 ms |
| 8 | ours dynamic | 74.95 ms | 4.61 ms | 70.33 ms |

新的结论：

- overlay 路径固定引入约 57-70 ms 的网络/远程通信开销，解释了为什么 batch=1 下所有 precision 的 RTT 很接近。
- localhost 下 fixed INT4 比 fixed INT8 慢：batch=8 时 6.49 ms vs 3.84 ms。这说明即使去掉 overlay 网络，当前 INT4 原型仍有明显本地 codec/实现开销。
- 结合 server-side timing breakdown，可以看到 INT4 的 GEMM 更小，但 NumPy unpack/decode 明显更重；因此 INT4 慢不是由网络单独造成的。
- overlay 下 INT4 有时仍接近或略优于 INT8，是因为 payload 减半带来的传输收益抵消了一部分本地 codec 开销。
- dynamic policy 在 localhost 和 overlay 都稳定减少 payload，但要转化成稳定 latency gain，需要优化 INT4 pack/decode，并在 scheduler 中显式建模 `network_transfer_ms + quant_decode_ms + GEMM_ms + encode_ms`。

这组实验把 precision-aware transport 的系统模型进一步拆成：

```text
remote_lora_latency =
    network_rtt
  + payload_transfer_time(dtype, batch, block)
  + decode_time(dtype)
  + lora_gemm_time(dtype)
  + encode_time(dtype)
```

因此下一步 scheduler 不能只看 bytes factor，还要把 dtype-specific decode/encode cost 纳入代价模型。

### 设计修正：low-bit transport 应该 fused codec + compute

更一般地说，问题不只针对 INT4。任何 FP16/INT8/INT4 或混合精度
activation/delta transport，如果实现成：

```text
receive packed payload
unpack/dequant to FP32 or FP16 activation
run generic LoRA GEMM
quant/pack delta
send delta back
```

都会引入额外 memory traffic、temporary buffer 和 kernel launch / runtime overhead。
当前这里的 low-bit 指的是 activation/delta wire precision，而不是已经把 LoRA A/B
权重量化成 INT4/INT8。对 LoRA 这种小矩阵尤其明显，因为 LoRA GEMM 本身很小，
codec overhead 很容易超过计算收益。

更合理的 runtime path 应该是：

```text
receive packed payload
fused unpack/dequant + LoRA A GEMM
LoRA B GEMM
fused quant/pack delta
send packed delta
```

或者在更激进的版本里：

```text
GPU kernel directly consumes packed INT8/INT4 blocks
```

这会把 precision-aware transport 从“只省网络 bytes”升级为“同时优化 network bytes、memory traffic 和 compute path”。

因此后续实验应该至少比较四个版本：

| version | 目的 |
|---|---|
| NumPy INT8/INT4 transport | 当前原型，验证 wire protocol 和 payload reduction |
| C++/CUDA codec + generic GEMM | 降低 unpack/dequant/pack 的 CPU/NumPy 开销 |
| fused codec + LoRA GEMM | 验证 low-bit transport 是否能转化为 latency gain |
| grouped/fused mixed-segment kernel | 验证 per-layer/per-block mixed precision 不被 segment overhead 抵消 |
| hardware-aware INT4/INT8 LoRA kernel | 如果 adapter 权重也低比特化，验证硬件 low-bit GEMM 的上限 |

这也改变 scheduler 的代价模型：它不应该只有 bytes factor，而应区分不同 runtime implementation：

```text
cost(dtype, impl) =
    network_transfer(dtype)
  + codec_cost(dtype, impl)
  + lora_compute(dtype, impl)
  + output_pack(dtype, impl)
```

也就是说，同样是 INT4，NumPy transport、CUDA codec、fused kernel 和硬件 low-bit kernel
应该被 scheduler 当成不同 execution option。

注意：不能把当前问题简单替换成“调用原生 INT4 GEMM”。当前 remote worker 收到的是 packed
activation block，LoRA A/B 仍是 FP16，且 `sensitivity_balanced` 需要在一个 block 内混合
FP16/INT8/INT4 segment。原生 INT4 GEMM 通常要求矩阵 layout、scale、alignment、accumulation
path 都满足库的约束；它更适合作为下一阶段“adapter 权重也量化后”的上限 baseline。当前最直接
的系统实验应先比较：

| baseline | activation wire | adapter weight | expected lesson |
|---|---|---|---|
| NumPy codec + NumPy GEMM | INT8/INT4 packed | FP16 | 验证 naive codec overhead |
| CUDA decode + cuBLAS GEMM | INT8/INT4 packed -> FP16 tmp | FP16 | 分离 codec 与 GEMM 开销 |
| fused xA + cuBLAS B | kernel 直接消费 packed activation | FP16 | 验证不物化 activation 的收益 |
| grouped mixed fused xA + cuBLAS B | FP16/INT8/INT4 segments | FP16 | 验证 sensitivity-balanced 的真实 runtime |
| CUTLASS/cuBLASLt low-bit LoRA | packed activation + low-bit adapter | INT8/INT4 | 探索 hardware low-bit 上限 |

这样 baseline 才能回答两个不同问题：一是 low-bit wire precision 是否应该进系统，二是硬件
INT4/INT8 GEMM 是否值得作为后续 backend。

### 本轮新增：CUDA low-bit codec/fused projection microbenchmark

为验证 fused codec + compute 是否值得做，本轮新增一个最小 CUDA microbenchmark：

```text
multiLora/experiments/cuda_lowbit_lora_fused_bench.cu
multiLora/experiments/cuda_lowbit_lora_fused_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_summary_20260626.json
```

它比较两类 kernel：

- `decode_only`：只把 INT8/INT4 activation 解码到 half。
- `fused_xA`：在一个 CUDA kernel 中完成 unpack/dequant + LoRA A projection。

说明：`fused_xA` 是朴素 kernel，不是最终 optimized LoRA kernel；它的作用是验证 codec
能否从 NumPy 毫秒级开销下降到 compiled CUDA 微秒级开销。

结果：

| batch | dtype | NumPy decode | CUDA decode | decode speedup | CUDA fused xA |
|---:|---|---:|---:|---:|---:|
| 1 | INT8 | 0.041 ms | 0.006753 ms | 6.1x | 0.012496 ms |
| 1 | INT4 | 0.430 ms | 0.006916 ms | 62.2x | 0.012987 ms |
| 4 | INT8 | 0.139 ms | 0.008399 ms | 16.5x | 0.027551 ms |
| 4 | INT4 | 1.584 ms | 0.008370 ms | 189.2x | 0.029063 ms |
| 8 | INT8 | 0.335 ms | 0.010095 ms | 33.2x | 0.047681 ms |
| 8 | INT4 | 3.152 ms | 0.010407 ms | 302.9x | 0.050582 ms |

这组数据直接回答了前面的疑问：

- 当前 INT4 慢主要不是“INT4 天生慢”，而是 Python/NumPy unpack/decode 路径慢。
- CUDA decode-only 可以把 INT4 batch=8 decode 从 3.152 ms 降到 0.0104 ms。
- 朴素 fused xA 也只有约 0.0506 ms，已经远低于 NumPy worker 的毫秒级 codec+compute。
- 因此 fused codec + LoRA compute 是值得进入下一阶段系统实现的，而不是只作为纸面优化。

下一步应把这个 microbenchmark 推成两个版本：

1. `fused_xA + cuBLAS/CUTLASS B projection`，测完整 LoRA residual。
2. `persistent worker CUDA backend`，替换当前 NumPy backend，重跑 trace replay。

### 本轮新增：完整 LoRA residual 的朴素 CUDA path

继续扩展上面的 CUDA microbenchmark，本轮加入 `fused_xa_plus_b`：

```text
multiLora/experiments/cuda_lowbit_lora_fused_full_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_full_summary_20260626.json
```

路径为：

```text
fused unpack/dequant + xA projection
then naive CUDA B projection
```

结果：

| batch | dtype | NumPy worker compute | CUDA decode | CUDA fused xA | CUDA full residual | CUDA full / NumPy |
|---:|---|---:|---:|---:|---:|---:|
| 1 | INT8 | 0.255 ms | 0.006814 ms | 0.012613 ms | 0.445 ms | 1.74x |
| 1 | INT4 | 0.693 ms | 0.006877 ms | 0.012842 ms | 0.446 ms | 0.64x |
| 4 | INT8 | 1.363 ms | 0.007967 ms | 0.027255 ms | 1.745 ms | 1.28x |
| 4 | INT4 | 2.935 ms | 0.008002 ms | 0.028822 ms | 1.747 ms | 0.60x |
| 8 | INT8 | 3.221 ms | 0.009986 ms | 0.047621 ms | 3.478 ms | 1.08x |
| 8 | INT4 | 6.042 ms | 0.010382 ms | 0.050638 ms | 3.481 ms | 0.58x |

解释：

- CUDA codec 和 fused xA 的开销已经很小。
- 朴素 CUDA B projection 成为主要瓶颈：batch=8 时 full residual 约 3.48 ms，而 xA 只有约 0.05 ms。
- 对 INT4，完整 CUDA path 已经比 NumPy worker 快约 1.7x；但对 INT8 不快，说明手写 B projection 不是最终实现。
- 正确下一步不是继续优化 Python，而是把 `fused xA` 接上 cuBLAS/CUTLASS 的 B projection，或者做完整 fused low-rank residual kernel。

因此系统路线进一步明确：

```text
transport compression -> fused codec/xA -> optimized B projection -> persistent CUDA worker
```

### 本轮新增：fused xA + cuBLAS B projection

继续修正完整 residual 路径，把朴素 B projection 换成 cuBLAS：

```text
multiLora/experiments/cuda_lowbit_lora_fused_cublas_b_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_cublas_b_summary_20260626.json
```

实现说明：

- fused kernel 完成 unpack/dequant + xA。
- xA 输出 half tmp。
- cuBLAS GEMM 完成 tmpB。
- 这是一个更实际的完整 LoRA residual CUDA baseline。

结果：

| batch | dtype | NumPy worker compute | fused xA | naive full | fused xA + cuBLAS B | speedup vs NumPy | speedup vs naive B |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | INT8 | 0.255 ms | 0.012623 ms | 0.445 ms | 0.017356 ms | 14.7x | 25.7x |
| 1 | INT4 | 0.693 ms | 0.012989 ms | 0.446 ms | 0.017760 ms | 39.0x | 25.1x |
| 4 | INT8 | 1.363 ms | 0.027338 ms | 1.745 ms | 0.034671 ms | 39.3x | 50.3x |
| 4 | INT4 | 2.935 ms | 0.029007 ms | 1.746 ms | 0.036397 ms | 80.6x | 48.0x |
| 8 | INT8 | 3.221 ms | 0.047416 ms | 3.478 ms | 0.055047 ms | 58.5x | 63.2x |
| 8 | INT4 | 6.042 ms | 0.050498 ms | 3.481 ms | 0.058321 ms | 103.6x | 59.7x |

解释：

- B projection 交给 cuBLAS 后，完整 residual 从毫秒级降到 0.02-0.06 ms。
- batch=8 INT4 完整 residual 从 NumPy worker 的 6.042 ms 降到 0.058 ms，约 103.6x。
- 这证明 low-bit transport 的关键不是“只压 bytes”，而是要有 fused codec + optimized GEMM backend。
- 对当前 remote path 来说，CUDA backend 会让 worker 本地 compute/codec 不再是主要瓶颈，系统重新回到 network/payload/cache/scheduler 问题。

下一步最直接的系统实验：

- 把 persistent TCP worker 的 NumPy backend 替换为这个 CUDA backend。
- 重跑 overlay trace replay，看 batch=4/8 下端到端 RTT 是否从 `network + NumPy codec` 变成更接近 `network + payload transfer`。

### 本轮新增：CUDA backend trace replay projection

为了把 CUDA microbenchmark 和系统级 trace replay 连接起来，本轮新增：

```text
multiLora/experiments/project_cuda_backend_trace_replay.py
multiLora/experiments/project_cuda_backend_trace_replay_20260626.json
```

方法：

```text
projected_overlay_rtt =
    measured_overlay_minus_localhost_gap
  + measured_cuda_backend_worker_time
```

这不是新的端到端 measurement，而是用已有 overlay/localhost 分解和 CUDA backend microbenchmark
得到的下一阶段 persistent CUDA worker 目标值。

结果：

| batch | policy | observed overlay RTT | projected CUDA backend RTT | reduction |
|---:|---|---:|---:|---:|
| 1 | fixed INT8 | 58.12 ms | 57.76 ms | 0.36 ms |
| 1 | fixed INT4 | 57.94 ms | 57.15 ms | 0.79 ms |
| 4 | fixed INT8 | 66.92 ms | 65.25 ms | 1.67 ms |
| 4 | fixed INT4 | 63.89 ms | 60.72 ms | 3.17 ms |
| 8 | fixed INT8 | 72.59 ms | 68.80 ms | 3.78 ms |
| 8 | fixed INT4 | 72.19 ms | 65.77 ms | 6.43 ms |

解释：

- CUDA backend 会明显降低 worker 本地 codec/compute，尤其 batch=8 INT4 预计可降约 6.43 ms。
- 但 overlay path 下端到端 RTT 仍主要由 network + payload transfer 决定。
- 因此 CUDA backend 是必要条件，但不是充分条件；最终系统仍需要 block-wise RPC、payload-aware precision、cache-aware scheduling 和 network-aware placement。
- 这个投影给下一步真实 persistent CUDA worker replay 提供了 target：如果实测接近 projected RTT，说明 CUDA backend 接入正确；如果明显更差，则说明 socket framing、copy、stream sync 或 worker batching 还有额外 overhead。

### 本轮新增：persistent CUDA worker trace replay

进一步把 `fused xA + cuBLAS B` 接入 persistent TCP worker，替换此前的 NumPy backend：

```text
multiLora/experiments/remote_lora_block_persistent_cuda_server.cu
multiLora/experiments/remote_lora_trace_replay_cuda_fixed_int8_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_fixed_int4_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_ours_dynamic_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_backend_summary_20260626.json
```

设置：

- 5090 client -> Jetson CUDA persistent worker。
- hidden=1024，rank=8，batch=8，block=28。
- 200 条 trace replay。
- `sensitivity_balanced` 仍映射为 INT8 wire，INT4 rescue 使用真实 INT4 wire。
- server 路径：CUDA unpack/dequant + fused xA + cuBLAS B + CUDA delta pack。

结果：

| policy | backend | mean RTT | p95 RTT | compute | decode/fused xA | B/GEMM | encode | activation bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fixed INT8 | NumPy | 72.59 ms | 99.96 ms | 5.375 ms | 0.335 ms | 3.913 ms | 1.127 ms | 229,380 |
| fixed INT8 | CUDA | 66.74 ms | 66.58 ms | 0.647 ms | 0.088 ms | 0.150 ms | 0.088 ms | 229,380 |
| fixed INT4 | NumPy | 72.19 ms | 102.56 ms | 7.930 ms | 3.152 ms | 3.483 ms | 1.295 ms | 114,692 |
| fixed INT4 | CUDA | 64.44 ms | 62.23 ms | 0.598 ms | 0.110 ms | 0.173 ms | 0.055 ms | 114,692 |
| ours dynamic | NumPy | 74.95 ms | 104.03 ms | 6.514 ms | 1.113 ms | 4.250 ms | 1.151 ms | 197,267 |
| ours dynamic | CUDA | 65.29 ms | 64.84 ms | 0.631 ms | 0.107 ms | 0.169 ms | 0.078 ms | 197,267 |

对比 NumPy backend：

| policy | RTT reduction | compute reduction |
|---|---:|---:|
| fixed INT8 | -5.84 ms (-8.0%) | -4.73 ms (-88.0%) |
| fixed INT4 | -7.75 ms (-10.7%) | -7.33 ms (-92.5%) |
| ours dynamic | -9.66 ms (-12.9%) | -5.88 ms (-90.3%) |

结论：

- persistent CUDA worker 已经把 low-bit codec/compute 从毫秒级降到亚毫秒级。
- INT4 不再被 NumPy unpack/decode 拖慢；batch=8 fixed INT4 比 fixed INT8 RTT 低约 2.30 ms。
- dynamic policy 仍保持约 14% payload reduction，并且在 CUDA backend 下比 NumPy backend 低约 9.66 ms。
- 端到端 RTT 仍有 60ms 级，说明 overlay/network/payload 仍是主瓶颈；CUDA backend 是必要条件，不是单独充分条件。

新的 remaining gap：

- 当前 CUDA worker 仍是单连接串行和 synthetic weights。
- 还需要 per-layer mixed wire encoding，让 `sensitivity_balanced` 真正混合 FP16/INT8/INT4。
- 需要 dynamic batching、真实 adapter 权重和 vLLM decode-loop integration。

### 本轮新增：mixed wire proxy replay

后续复查发现，本节初版 mixed replay 有一个 client-side dtype id bug：
`encode_mixed_activation` 的函数参数被 segment loop 中的局部变量覆盖，导致
`mixed_balanced` 请求头返回最后一个 segment 的 dtype `INT4=2`。因此旧的
`remote_lora_trace_replay_cuda_mixed_wire_*` 结果不能作为正式 mixed runtime 证据，只能说明
wire payload 生成流程和实验路径。修复后的正式 A/B 见下一小节。

为了把 `sensitivity_balanced` 从“映射为 INT8 wire”推进到真实 mixed wire，本轮扩展了 replay client 和 CUDA worker：

```text
multiLora/experiments/remote_lora_trace_replay_client.py
multiLora/experiments/remote_lora_block_persistent_cuda_server.cu
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_balanced_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_wire_summary_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_wire_batch_sweep_20260626.json
```

实现方式：

- 使用 3B GSM8K-50 的 `sensitivity_balanced` unit mix：FP16=5，INT8=202，INT4=45。
- 在每个 block 内按比例切成 contiguous row segments。
- 每个 segment 用自己的 wire dtype 编码，server 端逐 segment 执行 CUDA path。
- 这是 mixed wire/runtime overhead proxy，不等价于最终 per-layer sensitivity placement。

batch=8 结果：

| dynamic variant | balanced wire | mean bytes | mean RTT | compute | wire dtype counts |
|---|---|---:|---:|---:|---|
| dynamic INT8-wire | balanced -> INT8 | 197,267 | 65.29 ms | 0.631 ms | INT8=144, INT4=56 |
| dynamic mixed-wire proxy | balanced -> FP16/INT8/INT4 segments | 185,531 | 67.23 ms | 0.851 ms | mixed=144, INT4=56 |

进一步做 batch sweep：

| batch | mixed payload delta | mixed RTT delta | mixed p95 delta | mixed compute delta |
|---:|---:|---:|---:|---:|
| 1 | -4.24% | +0.07 ms | +0.64 ms | +0.163 ms |
| 4 | -5.92% | -1.07 ms | -0.26 ms | +0.177 ms |
| 8 | -5.95% | +1.94 ms | +2.34 ms | +0.220 ms |
| 16 | -5.78% | +14.36 ms | +42.26 ms | +0.257 ms |

结论：

> 旧 batch sweep 因 dtype id bug 不能作为正式 mixed runtime 证据；它的价值是暴露了 protocol metadata 校验不足。修复后，正式 A/B 显示 grouped xA + single cuBLAS B 可以显著降低 mixed backend 的 mean/p95 RTT。

### 本轮新增：修复后的 grouped mixed CUDA backend

本轮随后完成了两个修正：

1. 修复 `remote_lora_trace_replay_client.py` 中 mixed dtype id 被覆盖的问题。
2. 在 `remote_lora_block_persistent_cuda_server.cu` 中新增 grouped mixed path：
   - `dtype_id=3`：grouped mixed execution。
   - `dtype_id=4`：保留旧 naive per-segment execution，用于 A/B。

grouped path 的核心变化：

```text
naive:
  segment fp16 -> xA -> cuBLAS B -> encode
  segment int8 -> xA -> cuBLAS B -> encode
  segment int4 -> xA -> cuBLAS B -> encode

grouped:
  segment fp16/int8/int4 -> xA into shared tmp
  one cuBLAS B over all rows
  per-segment encode
```

新增结果文件：

```text
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_naive_b8_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_b8_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_naive_b16_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_b16_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json
```

测试设置：

- 5090 client -> Jetson persistent CUDA worker。
- `edge_hot_prefetch_balanced_batch4` policy，200 个请求全部为 `sensitivity_balanced`。
- batch=8/16，hidden=1024，rank=8，block=28。

| batch | backend | mean RTT | p50 RTT | p95 RTT | compute | decode/xA | B/GEMM | encode | bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | naive segments | 185.03 ms | 173.39 ms | 288.52 ms | 0.969 ms | 0.148 ms | 0.297 ms | 0.146 ms | 213,080 |
| 8 | grouped xA + single B | 71.45 ms | 63.11 ms | 115.90 ms | 0.758 ms | 0.063 ms | 0.121 ms | 0.181 ms | 213,080 |
| 16 | naive segments | 143.50 ms | 132.13 ms | 185.96 ms | 1.125 ms | 0.191 ms | 0.345 ms | 0.177 ms | 427,096 |
| 16 | grouped xA + single B | 101.01 ms | 79.26 ms | 131.26 ms | 0.918 ms | 0.082 ms | 0.146 ms | 0.259 ms | 427,096 |

核心结论：

- grouped mixed backend 把 batch=8 mean RTT 降低 `113.58 ms`，p95 降低 `172.63 ms`。
- grouped mixed backend 把 batch=16 mean RTT 降低 `42.49 ms`，p95 降低 `54.70 ms`。
- B/GEMM 开销在 batch=8/16 分别减少约 `0.176 ms` 和 `0.199 ms`，说明单次大 B projection 比逐 segment 小 GEMM 更合适。
- encode 仍然更高，因为当前 delta 仍按 segment 分别 pack；后续可以继续做 grouped/fused encode。

修正后的结论：

> mixed precision 的性能问题不是 wire format 本身，而是 execution backend。修复 dtype id 并加入 grouped xA + single cuBLAS B 后，mixed backend 可以明显降低 mean/p95 RTT，说明 grouped/fused execution 是 mixed precision runtime 的必要实现方式。

### 本轮新增：direct-body mixed encode

继续针对 grouped mixed backend 的剩余 encode overhead 做了两版优化：

```text
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_encode_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_encode_b16_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_b16_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_summary_20260626.json
```

实现对比：

| version | 实现 |
|---|---|
| grouped current | 每个 segment 分别 encode、D2H、append 到 host body |
| grouped device-buffer encode | 每个 segment encode 到一个 device raw buffer，再一次 D2H |
| direct-body encode | 预分配最终 host response body，每个 segment D2H 直接写入最终位置 |

server-side 结果：

| batch | version | compute | encode | B/GEMM |
|---:|---|---:|---:|---:|
| 8 | grouped current | 0.758 ms | 0.181 ms | 0.121 ms |
| 8 | grouped device-buffer encode | 0.756 ms | 0.168 ms | 0.125 ms |
| 8 | direct-body encode | 0.723 ms | 0.140 ms | 0.122 ms |
| 16 | grouped current | 0.918 ms | 0.259 ms | 0.146 ms |
| 16 | grouped device-buffer encode | 0.936 ms | 0.263 ms | 0.153 ms |
| 16 | direct-body encode | 0.860 ms | 0.187 ms | 0.152 ms |

结论：

- direct-body encode 比 grouped current 在 batch=8/16 分别减少约 `0.041 ms` 和 `0.072 ms` encode。
- server compute 分别减少约 `0.035 ms` 和 `0.058 ms`。
- device-buffer 单次 D2H 版本没有稳定收益，说明主要 overhead 是 host body 中间拷贝和 vector append，而不是 D2H 次数本身。
- 这轮 overlay RTT 不稳定，direct encode 的端到端 RTT 不能作为主要结论；当前只 claim server-side backend improvement。

### 本轮新增：dtype-aware remote LoRA cost model

基于 overlay replay 和 Jetson localhost replay，本轮新增一个轻量解释性 cost model：

```text
multiLora/experiments/fit_remote_lora_cost_model.py
multiLora/experiments/remote_lora_cost_model_20260626.json
```

模型形式：

```text
remote_ms =
    base_rtt_ms
  + transfer_slope * (activation_bytes + delta_bytes)
  + local_worker_ms(dtype, implementation)
```

用 9 个 overlay-vs-localhost replay 点拟合得到：

| parameter | value |
|---|---:|
| fitted base/intercept | 56.97 ms |
| fitted transfer slope | 0.0321 ms / KB |
| R2 | 0.917 |

这个模型不是最终预测器，只是解释性 proxy。它的价值是把 precision decision 从“只看 bytes factor”
推进到“同时看网络路径和本地 codec/compute cost”。

在不同网络 profile 下，模型给出的 best policy：

| batch | localhost | 10GbE 0.1ms | 1GbE 0.5ms | WiFi 200Mbps 5ms | overlay-fit 57ms |
|---:|---|---|---|---|---|
| 1 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |
| 4 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |
| 8 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |

解释：

- 在 localhost / 10GbE / 1GbE 这类高带宽低 RTT 路径下，本地 codec 开销主导，当前 NumPy INT8 更优。
- 在 WiFi/overlay 这类 payload transfer 更重要的路径下，INT4 的 payload reduction 可以抵消 codec 开销。
- 因此 scheduler 不能写成“INT8 默认”或“INT4 默认”，而应该根据 network profile 和 implementation profile 动态选择。

这也进一步支持 `(dtype, implementation)` 的 execution option：

| option | 适合场景 |
|---|---|
| INT8 + generic codec | LAN / 低 RTT / codec 开销敏感 |
| INT4 + generic codec | 带宽受限或 overlay path，且质量允许 |
| INT4 + fused codec/GEMM | 目标是把低带宽收益扩展到 LAN 和高 batch 场景 |
| sensitivity-balanced mixed | 质量优先，同时用少量 INT4 做 SLO rescue |

## 10. 下一步执行顺序

建议按下面顺序做：

1. grouped/fused mixed encode：
   - grouped xA + single cuBLAS B 已完成，并显著降低 batch=8/16 mean 和 p95 RTT。
   - 当前 remaining overhead 主要在 per-segment encode/pack delta。
   - 下一步对比 grouped mixed current encode 与 grouped/fused encode。

2. persistent CUDA/C++ low-bit Jetson worker 扩展：
   - 已完成 batch=8 overlay replay，下一步扩展 batch=1/4/16、真实 adapter weights、concurrent requests。
   - 必须持续输出 server-side breakdown：decode、xA、B projection、encode、copy/sync。
   - 增加 request-rate sweep，让 scheduler proxy 变成 runtime measurement。

3. per-layer/per-block mixed wire encoding：
   - 让 `sensitivity-balanced` 真正按 layer/block 使用 FP16/INT8/INT4，而不是近似映射为 INT8 wire。
   - 复测 batch=1/4/8/16 的 overlay replay、Jetson localhost replay 和 projected-vs-measured gap。

4. precision-aware task-level inference：
   - 在 5090 上做 FP16/INT8/INT4/mixed 的真实 accuracy。
   - GSM8K/math 扩到更大样本；中文纠错换更难集，避免 7B ceiling effect。

5. cache-aware + batching-aware runtime scheduler：
   - 输入 Zipf adapter popularity、Poisson arrivals、cache state、quality score、network profile。
   - 先 mock decode，再接 persistent CUDA LoRA block。

6. quality-aware placement：
   - 扩大 benchmark，做 top-k/leave-one-out。

## 11. 当前可以写进论文的谨慎表述

可以写：

> Based on measured component-level evidence, each design point addresses a distinct bottleneck:
> block-wise execution reduces RTT amplification, precision-aware transport controls payload,
> cache-aware scheduling mitigates adapter cold-load tail, multi-LoRA batching improves edge GPU
> utilization, and quality-aware placement avoids blindly dropping task-critical LoRA layers.

不要写：

> 当前系统已经端到端证明最优。

应该写：

> The current results motivate the design and guide the next end-to-end implementation.

## 12. 阶段完成摘要：已经完成的测试与剩余缺口

本阶段已经围绕每个设计点完成了 motivation 测试和初步数据收集：

| design point | 已完成测试 | 支撑结论 | 主要剩余缺口 |
|---|---|---|---|
| Block-wise remote execution | overlay/localhost RPC、persistent worker block sweep、Qwen3 proxy block28 replay | per-layer remote 会被 RTT 放大，block-wise 是必要条件 | 接入真实 vLLM decode loop |
| Edge LoRA compute feasibility | Jetson cuBLAS hidden/rank/batch sweep、7B/8B proxy shape | LoRA residual compute 在 Jetson 上是亚毫秒级，不是第一瓶颈 | 并发 worker 与真实 adapter weights |
| Precision-aware transport | FP16/INT8/INT4 activation error、GSM8K-50 task quality、dynamic trace replay | INT8/INT4 是 quality-payload-latency tradeoff，不能固定 dtype | 更多任务和真实 per-layer mixed encoding |
| CUDA fused low-bit backend | NumPy decode、CUDA decode、fused xA、fused xA + cuBLAS B、persistent CUDA worker replay | low-bit wire precision 必须 fused codec + compute；INT4 慢主要是 naive codec 问题 | grouped/fused mixed segment backend |
| Mixed precision runtime | mixed dtype id bugfix、naive vs grouped mixed replay、CUDA-cost scheduler proxy | mixed precision 的收益依赖 backend；grouped xA + single B 明显降低 RTT/tail | grouped/fused encode、真实 per-layer mixed encoding |
| Quality-aware placement | animal LoRA、1.5B CSC、3B GSM8K、7B CSC ablation，random-k8 seed stability | layer/block 重要性依赖任务和 adapter，random partial 不稳定 | top-k/leave-one-out、正式 benchmark |
| Cache-aware scheduling | Jetson adapter cold-load bench、512MB cache/workload simulation | 大 adapter cold load 会主导 TTFT tail，cache 要进入 scheduler | 真实 cache admission/prefetch/eviction |
| Multi-LoRA batching | Jetson grouped cuBLAS microbenchmark、batch4 workload proxy | 小 GEMM 需要 batching 才能提升 GPU 利用率和 SLO | persistent worker 内 dynamic batching |
| Unified scheduler | trace-level proxy、CUDA-cost scheduler、network profile cost model | 需要联合建模 precision、backend、cache、batch、quality、network | runtime scheduler prototype |

阶段性结论：

> 当前 motivation evidence 已经覆盖 topic 的主要设计点；下一阶段不应继续只补零散 microbenchmark，而应把 grouped/fused mixed encode、persistent CUDA worker expansion 和 runtime scheduler prototype 连起来，形成真实 serving path 上的 end-to-end evidence。

当前还不能 claim：

- 完整系统已经优于所有 baseline。
- partial LoRA 总能保持 full LoRA 质量。
- INT4 或 INT8 可以作为全局固定默认策略。
- mixed precision 一定降低 latency；它必须依赖 grouped/fused backend。
- 当前 10 条 CSC 或 50 条 GSM8K prompt 足以代表正式 benchmark。
