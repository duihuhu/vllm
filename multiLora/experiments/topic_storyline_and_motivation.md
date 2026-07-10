# 当前 Topic 故事线与 Motivation 实验梳理

日期：2026-06-25

## 1. 一句话 Topic

当前 topic 可以表述为：

> 面向 cloud-edge LLM serving，研究如何在用户私有 LoRA adapter 由边端设备持有的约束下，通过 block-wise remote execution、multi-LoRA batching、precision-aware activation transport、adapter cache 和 quality-aware layer placement，在隐私、延迟、吞吐和任务质量之间做系统化权衡。

更短一点：

> Edge-owned multi-LoRA serving with latency- and quality-aware placement.

当前最终目标更具体地说是：

> 通过 partial / mixed / cache / batch scheduler 去逼近 all-cloud hot-cache 性能，并在 cloud cache-limited、large-catalog、hot/cold switching 等弱点场景中达到或超过 cache-limited cloud，同时保留 edge-owned adapter 的隐私和部署优势。

这个 topic 的重点不是简单地说“把 LoRA 放到 Jetson 上跑”，而是：

1. 用户 LoRA 可能包含私有偏好、私有任务数据或企业定制能力，不一定适合全部上传到云端。
2. 云端 5090 适合跑 base model，但边端 Jetson 更适合作为私有 LoRA repository/cache。
3. 如果每一层 LoRA 都远程调用边端，会被 RTT 拖垮。
4. 因此需要选择性地决定：哪些 LoRA 层放边端、哪些放云端、哪些可省略、多少层合成一个 block、每层/每个 block 用 FP16/INT8/INT4 中的哪种传输精度、怎样批处理多个 adapter。
5. 低比特传输不能只做成 Python/NumPy codec；INT4/INT8 activation/delta 要真正变成系统收益，需要 CUDA/C++ fused unpack、dequant 和 LoRA compute backend。

## 2. 论文故事线

### 2.1 背景矛盾

LoRA 让大量用户可以为同一个 base model 定制私有能力。真实 serving 中，一个云端 base model 可能同时服务很多用户、很多 LoRA adapter。

传统做法倾向于把 adapter 上传到云端：

- 好处：延迟低，云端 GPU 资源强，vLLM 等系统容易统一调度。
- 问题：adapter 权重本身可能泄露用户任务、偏好、数据分布或企业定制能力。

一个自然替代方案是：base model 留在云端，用户私有 LoRA 留在边端设备。云端每生成一个 token，把 activation 发到边端，边端计算 LoRA residual，再把 delta 发回云端。

但这个方案如果 naive 实现，会失败。

### 2.2 Negative Motivation

实测 5090 到 Jetson 的 overlay RTT 约 56 ms。单层 LoRA residual compute 在 Jetson 上只有 0.02-0.06 ms，但单层 activation/delta 往返约 56 ms。

如果 32 层 transformer 每层都远程调用一次：

```text
32 layers x 56 ms/layer = about 1.8 s/token
```

这说明：

> 问题不是 Jetson 算不动 LoRA，而是远程调用粒度太细。

所以 topic 的第一个动机成立：

> naive per-layer remote LoRA 不可行，必须设计新的 placement 和通信粒度。

### 2.3 系统机会

虽然 naive remote LoRA 不可行，但实验也说明它不是死路：

1. LoRA residual compute 很小。
2. 多层 LoRA 合成一个 block 后，32 次 RPC 可以变成 1 次 RPC。
3. INT8 activation compression 可以显著减少 payload，误差仍相对可控；INT4 更激进但误差较大，因此需要按层/按 adapter 动态选择精度。
4. Jetson NVMe/内存可以作为 adapter repository/cache。
5. 多 LoRA、多请求 batching 可以提升边端 GPU 利用率。
6. 真实 LoRA 的不同层对任务质量影响不同，说明可以做 quality-aware placement。

因此合理的系统方向是：

> 不做全边端，也不做全云端，而是做 block-wise、cache-aware、precision-aware、quality-aware 的 hybrid LoRA serving。

## 3. Motivation 实验地图

| Motivation | 要证明的问题 | 当前证据 | 结论强度 |
|---|---|---|---|
| Full remote LoRA 是否可行 | 每层远程调用是否能接受 | overlay 单层约 56 ms，32 层约 1.8 s/token | 强 |
| Jetson 是否算得动 LoRA | LoRA compute 是否是瓶颈 | Jetson cuBLAS 0.02-0.06 ms，larger proxy <0.1 ms | 强 |
| block-wise 是否必要 | 合并多层是否能降低延迟 | 32 层 block 从约 1.8 s/token 降到约 60 ms/token | 强 |
| activation compression 是否有价值 | 是否能减少 payload 且不过度损伤 delta | INT8 bytes 减半；真实 LoRA 平均 delta error 约 2.09% | 中强 |
| 动态精度选择是否值得做 | FP16/INT8/INT4 是否应统一固定 | INT8/INT4 误差差异明显，payload 差异明显 | 中 |
| fused low-bit backend 是否必要 | INT4/INT8 payload 收益是否会被 codec 开销抵消 | batch=8 INT4 NumPy decode 3.152 ms -> CUDA decode 0.0104 ms；fused xA+cuBLAS B 0.0583 ms | 强 |
| Jetson cache 是否必要 | adapter cold load 是否影响尾延迟 | 512 MB adapter p95 load 约 126 ms | 强 |
| cache-aware scheduling 是否必要 | hot adapter prefetch/residency 能否改善 SLO | 512 MB adapter 下 hot-prefetch 将 TTFT SLO attainment 从 0% 提到 85.6% | 强 |
| multi-LoRA batching 是否有效 | 多用户/多 adapter 下能否提高 GPU 利用率 | 128 reqs per-request compute 从约 25 us 降到 3-6 us | 强 |
| cache 与 batching 是否要联合设计 | 高负载下 cache miss 是否会造成 queue tail | 512 MB/128 slots/8 req/s 下 hot-prefetch+batch4 将 SLO 从 46.4% 提到 73.3% | 中强 |
| unified scheduler 是否必要 | 单点优化是否会被其他瓶颈支配 | workload-level Pareto 中 sensitivity-balanced policy 支配固定 INT8 proxy | 中强 |
| trace-level scheduler 是否有必要 | 是否需要逐请求根据 queue/cold-load 调整 precision | dynamic policy 将 1273/5000 个请求降到 INT4，SLO 从 73.3% 提到 77.1% | 中强 |
| partial LoRA 是否可能 | 是否必须完整执行所有 LoRA 层 | small LoRA late8 可恢复行为；3B partial 可接近 full | 中 |
| quality-aware placement 是否必要 | 不同层选择是否影响质量 | Meow/Woof/Oink 和 3B GSM8K-50 均显示层位置差异 | 中 |
| 大模型上是否仍成立 | 1.5B/3B/7B 是否支持方向 | compute 成立；quality 结果有 ceiling effect 和样本不足 | 中弱 |

## 4. 当前已经证明可行的点

### 4.1 LoRA compute 在边端不是第一瓶颈

已证明。

关键数据：

- Jetson cuBLAS，hidden=4096，rank=32，batch=32：约 0.0635 ms。
- Jetson scaling，hidden=4096，rank=64，batch=32：约 0.0652 ms。
- Jetson scaling，hidden=5120，rank=64，batch=32：约 0.0587 ms。

这支撑：

> 即使扩大到 7B/8B proxy hidden size 和 rank=64，LoRA residual compute 仍是亚 0.1 ms 量级。边端 LoRA 的主要挑战不是 GEMM 算力。

### 4.2 naive per-layer remote LoRA 不可行

已证明。

关键数据：

- overlay 单层 activation/delta 往返约 56 ms。
- hidden=4096，32 层逐层远程约 1800 ms/token。
- hidden=5120，32 层逐层远程同样约 1800 ms/token。
- localhost lower-bound 只有约 0.04-0.05 ms/RPC，说明 56 ms 主要来自网络路径，不是 Python framing 的必然开销。

这支撑：

> full remote LoRA 如果按层细粒度 RPC，会直接破坏 decode latency。

### 4.3 block-wise remote execution 是必要设计

已证明。

关键数据：

- hidden=4096，INT8，32 个 remote layers：
  - block=1：约 1794.50 ms/token。
  - block=32：约 60.18 ms/token。
- hidden=5120，FP16，block=1：约 1802.53 ms/token。
- hidden=5120，FP16，block=32：约 68.22 ms/token。

这支撑：

> 系统必须把多个 LoRA 层合并成 block，减少 RPC 次数。否则无论 LoRA compute 多快，都没有意义。

### 4.4 Precision-aware activation transport 有实际价值

基本证明可行，但仍需质量侧进一步确认。当前数据已经说明不应该只使用一个全局固定精度：

关键数据：

- 合成 compression：INT8 bytes 减少 50%，平均 delta 相对误差约 0.75%。
- 真实 Qwen3-0.6B + Meow-LoRA：INT8 平均 delta 相对误差约 2.09%，p95 约 5.22%。
- 真实 Qwen3-0.6B + Meow-LoRA：INT4 平均 delta 相对误差约 31.11%，p95 约 70.27%。
- batch=8, hidden=5120, block=32：
  - FP16 5 MB RPC：约 482 ms。
  - INT8 2.5 MB RPC：约 252 ms。

这支撑：

> INT8 不只是省带宽，它直接影响大 batch/block 下的端到端延迟。INT4 也许适合低敏感层或强 SLO 压力场景，但不适合作为全局默认策略。

因此更合理的设计不是固定 FP16、固定 INT8 或固定 INT4，而是：

> 对不同 adapter、layer、target module 或 block，基于离线 sensitivity profile 和在线 latency/bandwidth budget，动态选择 FP16 / INT8 / INT4。

一个可放入系统设计的策略是：

| condition | transport precision |
|---|---|
| 高敏感层 / 高质量请求 | FP16 |
| 默认情况 / 中等敏感层 | INT8 |
| 低敏感层 / 严格 SLO / 网络拥塞 | INT4 |
| 极低贡献层 | skip 或不远程执行 |

### 4.5 Jetson 可以作为私有 LoRA repository/cache，但必须有 cache-aware scheduling

已证明。

关键数据：

- 4 MB adapter：p95 cold load 约 1.414 ms。
- 16 MB adapter：p95 cold load 约 4.536 ms。
- 64 MB adapter：p95 cold load 约 16.828 ms。
- 512 MB adapter：p95 cold load 约 126.64 ms。
- 在 Zipf + Poisson workload proxy 中，512 MB adapter 的 no-cache TTFT SLO attainment 为 0%；128-slot static hot prefetch 可提升到 85.6%。
- 加入 edge-worker queue proxy 后，512 MB/128 slots/8 req/s 下，static hot prefetch + effective batch=4 可把 TTFT SLO attainment 从 batch1 的 46.4% 提到 73.3%。

这支撑：

> 边端存储大量私有 adapter 是可行的，但 cold load 不能进入 decode critical path。需要 prefetch、hot cache、eviction policy 和 request scheduling。

### 4.6 multi-LoRA batching 可以提升边端 GPU 利用率

已证明。

关键数据：

- hidden=4096，rank=64：
  - 1 adapter x 1 request：per-request 约 26.40 us。
  - 16 adapters x 8 requests：per-request 约 5.78 us。
- hidden=5120，rank=32：
  - 1 adapter x 1 request：per-request 约 24.74 us。
  - 16 adapters x 8 requests：per-request 约 2.83 us。

这支撑：

> 边端不应该逐请求执行小 GEMM，而应该按 adapter、rank、hidden size 分桶，做 multi-request/multi-LoRA batching。

### 4.7 partial LoRA 有机会接近 full LoRA

已有初步真实证据，但还不是最终定论。

small LoRA animal-noise：

- Meow：none 0/3，full 3/3，late8 3/3，middle8 2/3，early8 0/3。
- Woof：none 0/3，full 3/3，late8 2/3，early8 0/3。
- Oink：none 0/3，full 3/3，late8 3/3，early8 0/3。

3B GSM8K LoRA：

- 10 条初测：none 4/10，full 5/10，early/late/random 5/10，middle 3/10。
- 50 条复测：none 16/50，full 18/50，early 17/50，late 17/50，random 18/50，middle 15/50。
- 50 条 random-k8 多 seed：seed1-5 为 18/50、18/50、16/50、18/50、17/50，均值 17.4/50。

这支撑：

> 不一定每次都需要执行完整 LoRA。某些层段或部分层可以恢复接近 full adapter 的行为。

但这还不是强结论，因为样本规模小，任务简单，且不同 adapter 的层敏感性可能不同。

## 5. 当前还不能强 claim 的点

### 5.0 总览

| statement | 当前状态 | 证据强度 | 下一步 |
|---|---|---|---|
| Jetson 能快速计算 LoRA residual | 已证明可行 | 强 | 做 grouped/fused kernel 提升系统效率 |
| per-layer remote LoRA 不可行 | 已证明 | 强 | 补 LAN baseline，区分网络场景 |
| block-wise remote execution 必要且有效 | 已证明方向 | 强 | 实现 persistent worker 做真实端到端 |
| INT8 transport 有价值 | 数值和通信侧已证明 | 中强 | 补任务级 accuracy |
| 动态选择 FP16/INT8/INT4 | 设计动机成立 | 中 | 补 sensitivity-aware policy 实验 |
| CUDA/C++ fused low-bit backend 必要 | 已证明 NumPy codec 是假瓶颈，CUDA fused path 可降到微秒级 | 强 | 接入 persistent worker 并重跑 trace |
| Jetson adapter cache 可用但需要调度 | 已证明 | 强 | 做真实 trace 下 prefetch/eviction |
| multi-LoRA batching 有收益 | 已证明 | 强 | 接入动态 workload 和 scheduler |
| partial LoRA 可接近 full | 初步可行 | 中 | 扩大 benchmark 和 adapter 数量 |
| 哪些层最重要 | 尚不能固定结论 | 中弱 | 做 per-layer sensitivity profiling |
| 7B/大模型质量结论 | 当前样本不足 | 弱 | 换更难 benchmark |
| 完整 serving 系统 | 尚未证明 | 弱 | persistent worker + end-to-end trace |

### 5.1 不能 claim “partial LoRA 普遍不损质量”

原因：

- small LoRA 任务只有 3 条 prompts。
- 1.5B/7B 中文纠错样本太简单。
- 3B GSM8K 已扩到 50 条 prompts，但 full 也只比 none 多 2 条命中，说明当前 adapter/任务组合的质量增益仍偏弱。
- 3B GSM8K random-k8 多 seed 结果显示 partial random 有机会接近 full，但 seed3 退回 16/50，说明不能把单个 random seed 当成稳定结论。
- 当前指标只是 target substring hit，不是正式 benchmark accuracy。

更准确的说法应该是：

> 当前实验表明 partial LoRA 存在可行空间，并且层位置会影响质量；但还需要更大、更难、更正式的 benchmark 来证明 generalized quality-preserving placement。

### 5.2 不能 claim “某个固定层段总是最重要”

原因：

- animal-noise adapter family 中 late8 表现最好。
- 1.5B 中文纠错中 middle8 最好。
- 3B GSM8K-50 中 random8 多数 seed 接近 full，但 seed 间有 16-18/50 波动；middle8 较差，early/late 介于两者之间。
- 不同模型、任务、adapter rank 和训练数据都会改变层敏感性。

更准确的说法应该是：

> 层重要性是 adapter/task-dependent 的，因此需要 profiling 或 online/offline quality-aware placement，而不是固定规则。

### 5.3 不能 claim “INT8 对最终任务质量一定安全”

原因：

- 当前 INT8 已在 3B GSM8K-50 上保持 FP16/full 的 18/50。
- 但这仍只是一个 adapter/task 的 target hit rate，不是正式 benchmark accuracy。
- 不同任务对 delta error 的敏感性仍未知。

更准确的说法应该是：

> INT8 在当前 3B GSM8K-50 上是强 baseline，值得作为默认候选；但还需要更多 adapter 和正式 benchmark 才能 claim 普遍安全。

### 5.4 不能 claim “动态精度选择一定优于固定 INT8”

原因：

- 当前已经证明 FP16/INT8/INT4 的 bytes 和 delta error tradeoff 明显不同。
- 50 条 3B GSM8K 复测显示 random mixed 低于 FP16/INT8，说明随机混合不是足够好的策略。
- 3B 自身 activation profile 显示 INT8 mean error 1.19%、p95 2.67%，INT4 mean error 27.76%、p95 71.53%。
- sensitivity-balanced 在当前 50 条任务上达到 19/50，高于 FP16/INT8 的 18/50；但这仍只是一个 adapter/task。
- 还没有证明 layer/module 级误差 profile 能跨任务、跨 adapter 稳定预测任务级质量损失。

更准确的说法应该是：

> 当前实验已经初步支持 sensitivity-aware mixed precision 的必要性和潜在收益；下一步需要在更多 adapter、更正式 benchmark 和真实 runtime scheduler 中验证它是否稳定优于固定 INT8。

### 5.5 不能 claim “完整系统已经可用”

原因：

- 旧 remote block 原型是非持久化 subprocess，server-side overhead 约 0.88 s。
- 当前已补常驻 NumPy worker 原型，用于验证 persistent communication path；但还没有真正实现常驻 Jetson GPU/cuBLAS worker。
- 目前还没有把 scheduler、cache、compression、batching、quality placement 统一到一个 serving pipeline。

更准确的说法应该是：

> 当前实验支撑系统设计方向，但还不是完整系统实现。

### 5.6 已有 unified proxy 可以谨慎 claim 什么

新增 workload-level Pareto proxy 使用 512 MB adapter、8 req/s、128 cache slots
和 120 ms TTFT SLO，把 cache/queue、batching、precision 和 3B GSM8K-50 质量组合起来。

关键结果：

- `all_cloud_full_lora` 仍是质量/延迟上界，但 privacy exposure=1。
- `edge_no_cache_int8_batch1` 在 512 MB adapter 场景下 SLO 为 0%，说明 cache state 必须进入 scheduler。
- `edge_hot_prefetch_int8_batch1` SLO 为 46.4%，说明只做 cache-aware 不够。
- `edge_hot_prefetch_int8_batch4` SLO 提升到 73.3%，说明 batching-aware 可以缓解 queue tail。
- `edge_hot_prefetch_int4_batch4` 虽然 bytes factor 只有 0.25，但 3B GSM8K-50 上退回 no-LoRA 水平，说明 INT4 不能作为全局默认。
- `ours_cache_batch_precision` 使用 sensitivity-balanced precision 后达到 quality retention=1.056、bytes factor=0.465，在当前 proxy 中支配固定 INT8。
- 这说明 scheduler 需要 per-adapter sensitivity profile；随机 mixed 和 aggressive INT4 都不够稳。

新增 trace-level scheduler proxy 后，可以进一步看到逐请求决策：

- 固定 `sensitivity_balanced`：SLO 73.3%，bytes factor 0.465，quality retention 1.056。
- 固定 INT4：SLO 77.2%，bytes factor 0.250，但 quality retention 只有 0.889。
- `ours_dynamic_slo_quality`：在 5000 个请求中 3727 个使用 balanced、1273 个使用 INT4，把 SLO 提到 77.1%，bytes factor 降到 0.410，同时 quality retention 仍为 1.013。

这支撑：

> scheduler 需要逐请求地根据 queue/cold-load/SLO 压力调整 precision，而不是对所有请求使用一个固定 policy。

更准确的说法应该是：

> 当前数据已经支持 unified scheduler 的必要性，但还不能宣称完整系统已经优于所有 baseline；下一步必须把 trace-level proxy 变成真实 runtime measurement，并在更多任务上验证 sensitivity-aware precision。

### 5.7 CUDA-cost-aware scheduler proxy

在 persistent CUDA worker 和 mixed wire replay 补齐后，本轮又把 scheduler proxy 的 remote cost
从旧的 NumPy/bytes-factor 线性模型替换为实测 CUDA backend cost：

```text
multiLora/experiments/trace_level_cuda_cost_scheduler_sim.py
multiLora/experiments/trace_level_cuda_cost_scheduler_summary_20260626.json
```

场景保持 512 MB adapter、1000 adapters、Zipf(alpha=1.2)、5000 requests、8 req/s、
128 cache slots、120 ms TTFT SLO，并让 cold load 阻塞 edge worker。

关键结果：

| policy | SLO | mean TTFT | mean bytes | quality | precision decisions |
|---|---:|---:|---:|---:|---|
| fixed INT8 CUDA | 73.1% | 124.0 ms | 229,380 | 1.000 | INT8=5000 |
| fixed balanced INT8-wire CUDA | 73.4% | 122.5 ms | 197,267 | 1.056 | balanced=5000 |
| dynamic INT8-wire CUDA | 73.4% | 122.3 ms | 175,286 | 1.011 | balanced=3669, INT4=1331 |
| dynamic mixed-wire CUDA | 73.4% | 123.7 ms | 166,504 | 1.011 | balanced=3657, INT4=1343 |

含义：

- dynamic INT8-wire 相比 fixed INT8 少约 23.6% activation bytes，同时 SLO 基本持平。
- fixed balanced 保留最高质量，但 bytes 更高。
- dynamic mixed-wire 再少约 5.0% bytes，但 mean TTFT 增加约 1.43 ms，说明 mixed wire 的 segment overhead 必须进入 scheduler cost。
- CUDA backend 使 compute 不再是主瓶颈后，cache/cold-load、network RTT 和 implementation-specific wire cost 变成 scheduler 的核心输入。

### 5.8 Trace-level scheduler 真实 RPC replay

本轮把 trace-level scheduler 的 sample decisions 接到真实 persistent RPC 路径：

```text
multiLora/experiments/remote_lora_trace_replay_client.py
multiLora/experiments/remote_lora_trace_replay_summary_20260626.json
```

实验路径：

- 5090 client -> Jetson persistent LoRA worker。
- 输入为 `ours_dynamic_slo_quality`、fixed INT8、fixed INT4 三个 policy 的前 200 条 sample decisions。
- hidden=1024，rank=8，batch=1，block=28。
- 当前 worker 是单一 dtype block，因此 `sensitivity_balanced` 暂时映射为 INT8 wire；INT4 rescue 决策使用真实 INT4 wire encoding。

结果：

| policy | requests | scheduler decisions | wire dtype | mean activation bytes | mean RTT | p95 RTT |
|---|---:|---|---|---:|---:|---:|
| fixed INT8 | 200 | INT8=200 | INT8=200 | 28,676 | 58.12 ms | 58.58 ms |
| fixed INT4 | 200 | INT4=200 | INT4=200 | 14,340 | 57.94 ms | 58.03 ms |
| ours dynamic | 200 | balanced=144, INT4=56 | INT8=144, INT4=56 | 24,661.92 | 58.03 ms | 58.31 ms |

同时，INT4 protocol smoke test 表明：

| dtype | activation bytes / call | delta bytes / call | mean RTT |
|---|---:|---:|---:|
| INT8 | 28,676 | 28,676 | 57.24 ms |
| INT4 | 14,340 | 14,340 | 57.64 ms |

这组数据的意义：

1. 动态 precision decision 已经可以从 trace proxy 落到真实 5090-to-Jetson RPC runtime。
2. dynamic policy 在 sample trace 上把 56/200 个请求切到 INT4，使平均 activation bytes 相比固定 INT8 降低约 14.0%。
3. batch=1/block28 下 RTT 仍约 58 ms，说明当前路径主要是 overlay RTT 主导，不是 payload 主导。
4. 因此这不是最终 latency win 证据，而是“真实 runtime 可执行动态决策 + payload/resource 可下降”的中间证据。

下一步要做 batch=4/8 replay、LAN replay 和真正 per-layer mixed wire encoding，才能把该证据升级成完整 serving-level 结论。

### 5.9 Batch sweep：payload 何时开始影响真实 RPC

继续使用同一批 200 条 trace sample decisions，把 batch 从 1 扩到 4 和 8：

```text
multiLora/experiments/remote_lora_trace_replay_batch_sweep_20260626.json
```

结果：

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

解读：

- batch=1：overlay RTT 主导，payload 省下来主要体现为 resource/bytes，而不是 latency。
- batch=4：payload 开始进入真实延迟，固定 INT4 比固定 INT8 mean RTT 低约 3.03 ms。
- dynamic policy 在三个 batch 下都稳定减少约 14.0% mean activation bytes，因为 sample trace 中 56/200 个请求走 INT4 rescue。
- batch=8：当前 NumPy INT4 decode/pack 开销和网络抖动使 tail latency 不稳定，不能把它解读为优化后 INT4 的真实性能上限。

这让 precision-aware transport 的 motivation 更完整：

> precision 选择首先是 payload/resource knob；当 batch/block/payload 足够大时，它也会变成 latency knob。但要把 INT4 作为强 latency baseline，必须补 optimized pack/decode 或 kernel-level 实现。

### 5.10 Server-side timing breakdown：解释 INT4 原型瓶颈

为了区分网络 payload 和 Python/NumPy INT4 unpack 开销，本轮给 persistent worker
补了 server-side timing breakdown，并在 batch=8 上重跑 200 条 trace sample：

```text
multiLora/experiments/remote_lora_trace_replay_b8_timing_breakdown_20260626.json
```

结果：

| policy | mean RTT | p95 RTT | compute | decode | GEMM | encode | activation bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed INT8 | 75.29 ms | 105.46 ms | 7.524 ms | 0.329 ms | 6.057 ms | 1.127 ms | 229,380 |
| fixed INT4 | 71.13 ms | 77.21 ms | 7.539 ms | 3.133 ms | 3.099 ms | 1.295 ms | 114,692 |
| ours dynamic | 85.91 ms | 125.13 ms | 9.176 ms | 1.113 ms | 6.900 ms | 1.151 ms | 197,267.36 |

关键解释：

- INT4 activation bytes 比 INT8 少 50.0%。
- INT4 GEMM 时间比 INT8 少约 2.96 ms。
- 但当前 NumPy INT4 decode 比 INT8 多约 2.80 ms。
- 所以 fixed INT4 的 server compute 几乎没有下降：7.539 ms vs 7.524 ms。
- INT4 mean RTT 仍低约 4.16 ms，说明 payload 收益存在；但 Python/NumPy decode 让这个收益不稳定。

因此目前最准确的 claim 是：

> 当前 worker 证明了 INT4 wire protocol、动态调度和 payload reduction 可行；但它不是 optimized INT4 runtime。若要把 INT4 作为正式 latency baseline，需要 fused/compiled pack-decode 或 kernel-level 实现。

### 5.11 Localhost baseline：把网络 RTT 和 worker 本地开销拆开

为了分离 overlay network 和 worker 本地处理，本轮又在 Jetson 本机跑了 localhost trace replay：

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

Overlay vs localhost：

| batch | policy | overlay mean RTT | localhost mean RTT | gap |
|---:|---|---:|---:|---:|
| 1 | fixed INT8 | 58.12 ms | 0.37 ms | 57.74 ms |
| 1 | fixed INT4 | 57.94 ms | 0.81 ms | 57.13 ms |
| 4 | fixed INT8 | 66.92 ms | 1.71 ms | 65.21 ms |
| 4 | fixed INT4 | 63.89 ms | 3.20 ms | 60.69 ms |
| 8 | fixed INT8 | 72.59 ms | 3.84 ms | 68.75 ms |
| 8 | fixed INT4 | 72.19 ms | 6.49 ms | 65.71 ms |

这说明：

1. 5090-to-Jetson overlay 路径贡献了约 57-70 ms 的额外开销，是当前端到端 remote LoRA 的主要瓶颈。
2. localhost 下 INT4 明显比 INT8 慢，说明即使去掉 overlay 网络，当前 INT4 原型仍有明显本地 codec/实现开销。
3. 结合 server-side timing breakdown，INT4 的 GEMM 更小，但 NumPy unpack/decode 更重；因此不能简单说“INT4 一定更快”，也不能把问题完全归因于网络。
4. overlay 下 INT4 仍可能接近或略优于 INT8，是因为 payload 减半带来的传输收益抵消了一部分本地 codec 开销。
5. scheduler 的 cost model 应该显式拆成 network、payload transfer、decode、GEMM、encode，而不能只按 bytes factor 排序。

新的设计启发：

> precision-aware transport 不是“INT4 一定比 INT8 快”，而是要根据网络路径、payload 大小和 dtype-specific codec cost 动态选择。

### 5.12 设计修正：low-bit transport 需要 fused codec + compute

这个结论不只适用于 INT4。INT8、INT4 或其他 mixed precision transport 如果都采用：

```text
packed payload -> unpack/dequant -> FP16/FP32 activation -> generic GEMM
```

就很容易出现“payload 省了，但 codec/memory overhead 抵消收益”的问题。当前实验中的低比特主要指
activation/delta wire precision：云端把 activation 以 INT8/INT4 发送到 Jetson，Jetson
计算 LoRA residual 后再把 delta 以低比特返回；LoRA A/B adapter 权重仍是 FP16 synthetic
weights 或真实 PEFT 权重。LoRA residual 计算本身很小，rank 低，小矩阵 GEMM 的 compute time
不一定足以 amortize unpack/dequant/pack 的额外开销。

因此更合理的系统路线是：

```text
fused unpack/dequant + LoRA GEMM
```

或者更进一步：

```text
GPU kernel directly consumes packed INT8/INT4 activation blocks
```

这样 precision-aware transport 才不只是 network compression，而是同时优化：

- network bytes。
- memory traffic。
- temporary buffers。
- kernel launch / runtime overhead。
- LoRA GEMM path。

后续实验应把同一种 precision 的不同 implementation 分开比较：

| implementation | 要回答的问题 |
|---|---|
| NumPy transport prototype | wire protocol 和 payload reduction 是否可行 |
| C++/CUDA codec + generic GEMM | codec overhead 能否明显下降 |
| fused codec + LoRA GEMM | low-bit transport 是否能稳定转化为 latency gain |
| hardware-aware packed INT8/INT4 kernel | 直接消费 packed low-bit 数据的性能上限 |

因此 scheduler 的 execution option 也应该从单一 dtype 扩展为 `(dtype, implementation)`：

```text
cost(dtype, implementation) =
    network_transfer
  + codec_cost
  + lora_compute
  + output_pack
```

这能避免一个过度简化的 claim：不是“INT4 一定快”或“INT4 当前慢”，而是
“low-bit transport 的收益取决于网络路径和 codec/compute 是否融合”。

这里也解释了为什么不能简单说“直接用原生硬件 INT4 GEMM”。NVIDIA 的 INT4/INT8 Tensor Core
或 cuBLASLt/CUTLASS low-bit GEMM 更接近 weight/activation 都按特定 layout、alignment 和
scale 组织好的矩阵乘；而当前 remote LoRA 路径面对的是刚从 socket 收到的 packed activation、
per-request scale、mixed precision segment，以及 FP16 LoRA A/B。也就是说，真实算子更像：

```text
packed INT4/INT8 activation x FP16 LoRA A -> FP16 tmp
FP16 tmp x FP16 LoRA B -> delta
pack delta
```

它不是一个可以直接扔给通用 INT4 GEMM 的矩阵乘。后续可以用 CUTLASS/cuBLASLt 继续优化，
甚至把 LoRA A/B 也量化成低比特来探索 hardware INT4 上限；但在当前 topic 中，最先要证明的是
packed activation/delta codec 和 LoRA compute 必须融合，避免在 CPU 或 global memory 中物化完整
dequantized activation。

### 5.13 CUDA low-bit codec/fused projection microbenchmark

为了确认 fused codec + compute 不是纯设计想象，本轮新增一个 Jetson CUDA microbenchmark：

```text
multiLora/experiments/cuda_lowbit_lora_fused_bench.cu
multiLora/experiments/cuda_lowbit_lora_fused_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_summary_20260626.json
```

该 benchmark 测两件事：

- `decode_only`：INT8/INT4 activation unpack/dequant 到 half。
- `fused_xA`：在一个 CUDA kernel 内完成 unpack/dequant + LoRA A projection。

它不是最终 optimized LoRA kernel，但可以验证 codec 是否能从 Python/NumPy 毫秒级降到 CUDA 微秒级。

结果：

| batch | dtype | NumPy decode | CUDA decode | decode speedup | CUDA fused xA |
|---:|---|---:|---:|---:|---:|
| 1 | INT8 | 0.041 ms | 0.006753 ms | 6.1x | 0.012496 ms |
| 1 | INT4 | 0.430 ms | 0.006916 ms | 62.2x | 0.012987 ms |
| 4 | INT8 | 0.139 ms | 0.008399 ms | 16.5x | 0.027551 ms |
| 4 | INT4 | 1.584 ms | 0.008370 ms | 189.2x | 0.029063 ms |
| 8 | INT8 | 0.335 ms | 0.010095 ms | 33.2x | 0.047681 ms |
| 8 | INT4 | 3.152 ms | 0.010407 ms | 302.9x | 0.050582 ms |

这给出一个更强的 motivation：

> 当前 INT4 prototype 的问题主要来自 naive Python/NumPy codec path；一旦把 unpack/dequant 放到 CUDA kernel，INT4 decode 可以从毫秒级降到微秒级。

因此 fused codec + LoRA compute 不是次要工程优化，而是让 low-bit transport 真正转化为 latency gain 的关键系统设计点。

下一步应该实现：

- fused xA + cuBLAS/CUTLASS B projection，测完整 LoRA residual。
- persistent worker CUDA backend，替换当前 NumPy backend 并重跑 trace replay。

### 5.14 完整 LoRA residual 的朴素 CUDA path

进一步扩展 CUDA microbenchmark，加入完整 LoRA residual：

```text
multiLora/experiments/cuda_lowbit_lora_fused_full_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_full_summary_20260626.json
```

当前实现路径：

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

结论：

- fused xA 已经把 codec + A projection 降到几十微秒。
- 朴素 B projection 成为主要瓶颈。
- INT4 full CUDA path 已经比当前 NumPy worker 快约 1.7x，但 INT8 不快。
- 因此下一步必须用 cuBLAS/CUTLASS 或专门 low-rank kernel 实现 B projection，而不是手写 per-output reduction。

这进一步支撑 topic 的系统设计：

> low-bit transport 的核心不是只压 payload，而是要把 codec、low-rank projection 和 serving worker 结合成一个硬件友好的 execution path。

### 5.15 fused xA + cuBLAS B：完整 CUDA residual baseline

为了避免朴素 B projection 误导结论，本轮进一步把 B projection 换成 cuBLAS：

```text
multiLora/experiments/cuda_lowbit_lora_fused_cublas_b_jetson_20260626.jsonl
multiLora/experiments/cuda_lowbit_lora_fused_cublas_b_summary_20260626.json
```

路径：

```text
fused unpack/dequant + xA
then cuBLAS B projection
```

结果：

| batch | dtype | NumPy worker compute | fused xA | naive full | fused xA + cuBLAS B | speedup vs NumPy |
|---:|---|---:|---:|---:|---:|---:|
| 1 | INT8 | 0.255 ms | 0.012623 ms | 0.445 ms | 0.017356 ms | 14.7x |
| 1 | INT4 | 0.693 ms | 0.012989 ms | 0.446 ms | 0.017760 ms | 39.0x |
| 4 | INT8 | 1.363 ms | 0.027338 ms | 1.745 ms | 0.034671 ms | 39.3x |
| 4 | INT4 | 2.935 ms | 0.029007 ms | 1.746 ms | 0.036397 ms | 80.6x |
| 8 | INT8 | 3.221 ms | 0.047416 ms | 3.478 ms | 0.055047 ms | 58.5x |
| 8 | INT4 | 6.042 ms | 0.050498 ms | 3.481 ms | 0.058321 ms | 103.6x |

结论：

- 完整 LoRA residual 可以在 Jetson 上做到 0.02-0.06 ms 量级。
- CUDA backend 把 NumPy INT4 的本地 codec/compute 问题基本消掉了。
- 这使得 remote LoRA 的主要问题重新回到 network RTT、payload transfer、cache miss 和 scheduling，而不是 edge compute。
- 因此 fused CUDA backend 应该成为下一阶段 persistent worker 的实现目标。

### 5.16 CUDA backend trace replay projection

为了连接 microbenchmark 和系统级 replay，本轮新增：

```text
multiLora/experiments/project_cuda_backend_trace_replay.py
multiLora/experiments/project_cuda_backend_trace_replay_20260626.json
```

投影方法：

```text
projected_overlay_rtt =
    measured_overlay_minus_localhost_gap
  + measured_cuda_backend_worker_time
```

结果：

| batch | policy | observed overlay RTT | projected CUDA backend RTT | reduction |
|---:|---|---:|---:|---:|
| 1 | fixed INT8 | 58.12 ms | 57.76 ms | 0.36 ms |
| 1 | fixed INT4 | 57.94 ms | 57.15 ms | 0.79 ms |
| 4 | fixed INT8 | 66.92 ms | 65.25 ms | 1.67 ms |
| 4 | fixed INT4 | 63.89 ms | 60.72 ms | 3.17 ms |
| 8 | fixed INT8 | 72.59 ms | 68.80 ms | 3.78 ms |
| 8 | fixed INT4 | 72.19 ms | 65.77 ms | 6.43 ms |

含义：

- CUDA backend 能显著降低 worker 本地开销，但在 overlay path 下，端到端 RTT 仍被 network/payload 主导。
- batch 越大，CUDA backend 的收益越明显；batch=8 INT4 预计可降低约 6.43 ms。
- 这说明 fused CUDA backend 是必要的 runtime component，但系统 claim 仍要靠 block-wise RPC、network-aware precision 和 scheduler 共同成立。

### 5.17 Persistent CUDA worker trace replay

进一步把 `fused xA + cuBLAS B` 接入 persistent TCP worker，替换此前的 NumPy backend：

```text
multiLora/experiments/remote_lora_block_persistent_cuda_server.cu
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

关键结论：

- persistent CUDA worker 把 batch=8 INT4 compute 从 7.93 ms 降到 0.60 ms，端到端 RTT 从 72.19 ms 降到 64.44 ms。
- dynamic policy 从 NumPy backend 的 74.95 ms 降到 CUDA backend 的 65.29 ms，同时保持约 14% activation bytes reduction。
- INT4 不再被 NumPy unpack/decode 拖慢；CUDA backend 下 fixed INT4 比 fixed INT8 mean RTT 低约 2.30 ms。
- 端到端 RTT 仍在 60 ms 级，说明 network/payload 仍是主瓶颈；fused backend 是必要条件，不是单独充分条件。

这使 Claim 6 从 microbenchmark evidence 升级为真实 persistent RPC evidence。

剩余限制：

- 当前 CUDA worker 仍是 single-connection、synthetic weights。
- 还没有 per-layer mixed wire encoding。
- 还没有 dynamic batching 和 vLLM decode-loop integration。

### 5.18 Mixed wire proxy replay

注意：本节最初的 mixed-wire replay 后来发现有 client-side dtype id bug。`encode_mixed_activation`
的返回值被 loop 内部变量覆盖，导致 `mixed_balanced` 请求头返回最后一个 segment 的 dtype
`INT4=2`，server 实际按单 dtype INT4 path 解读 mixed payload。因此下面这组旧 batch sweep
只能作为“为什么要修 protocol/metadata”的历史记录，不能作为正式 mixed runtime 证据。修复后的
正式结果见 5.18b。

为了把 `sensitivity_balanced` 从“近似为 INT8 wire”推进到真实 mixed wire，本轮继续扩展 replay client 和 CUDA worker：

```text
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_balanced_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_wire_summary_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_wire_batch_sweep_20260626.json
```

实现方式：

- 使用 3B GSM8K-50 的 `sensitivity_balanced` unit mix：FP16=5，INT8=202，INT4=45。
- 在每个 block 内按比例切成 contiguous row segments。
- 每个 segment 用自己的 wire dtype 编码，server 端逐 segment 执行 CUDA path。
- 这只是 mixed wire/runtime overhead proxy，不等价于最终 per-layer sensitivity placement。

结果：

| dynamic variant | balanced wire | mean bytes | mean RTT | compute | wire dtype counts |
|---|---|---:|---:|---:|---|
| dynamic INT8-wire | balanced -> INT8 | 197,267 | 65.29 ms | 0.631 ms | INT8=144, INT4=56 |
| dynamic mixed-wire proxy | balanced -> FP16/INT8/INT4 segments | 185,531 | 67.23 ms | 0.851 ms | mixed=144, INT4=56 |

batch=8 含义：

- mixed wire 比 INT8-wire dynamic 再减少约 5.95% activation bytes。
- 但 mean RTT 增加约 1.94 ms，说明朴素 segment 串行执行会引入额外 runtime overhead。
- 这个负结果很重要：它说明 per-layer/per-block mixed precision 不能只设计 wire format，还要设计 grouped/fused mixed execution。

进一步做 batch sweep 后，趋势更明确：

| batch | mixed payload delta | mixed RTT delta | mixed p95 delta | mixed compute delta |
|---:|---:|---:|---:|---:|
| 1 | -4.24% | +0.07 ms | +0.64 ms | +0.163 ms |
| 4 | -5.92% | -1.07 ms | -0.26 ms | +0.177 ms |
| 8 | -5.95% | +1.94 ms | +2.34 ms | +0.220 ms |
| 16 | -5.78% | +14.36 ms | +42.26 ms | +0.257 ms |

这个结果说明：

- mixed wire 的 payload 收益稳定存在。
- 朴素 segment execution 的 compute overhead 也稳定存在。
- 大 batch 下，segment 串行和网络抖动会显著放大 tail latency。

因此下一步设计应从：

```text
segment1 -> cuda sync -> segment2 -> cuda sync -> segment3 -> cuda sync
```

推进到：

```text
grouped mixed segments -> one scheduled CUDA graph / grouped GEMM path
```

### 5.18b 修复后：grouped mixed CUDA backend

修复内容：

- `mixed_balanced` 现在正确发送 request dtype id `3`，走 grouped mixed CUDA path。
- `mixed_balanced_naive` 发送 request dtype id `4`，保留旧的逐 segment 串行执行 path。
- client 记录 server `backend` 和 `meta_delta_bytes`，用于确认 server 真实执行路径。

新增结果：

```text
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_naive_b8_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_b8_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_naive_b16_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_b16_200_fixed_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json
```

测试方法：

- 5090 client -> Jetson persistent CUDA worker。
- 使用 `edge_hot_prefetch_balanced_batch4` policy，使 200 个请求全部为 `sensitivity_balanced`。
- 对比两条 server path：
  - naive：每个 FP16/INT8/INT4 segment 独立执行 fused xA + cuBLAS B + encode。
  - grouped：每个 segment 只做对应 dtype 的 xA，写入同一个 tmp，然后对全部 rows 做一次 cuBLAS B。

| batch | backend | mean RTT | p50 RTT | p95 RTT | compute | decode/xA | B/GEMM | encode | bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | naive segments | 185.03 ms | 173.39 ms | 288.52 ms | 0.969 ms | 0.148 ms | 0.297 ms | 0.146 ms | 213,080 |
| 8 | grouped xA + single B | 71.45 ms | 63.11 ms | 115.90 ms | 0.758 ms | 0.063 ms | 0.121 ms | 0.181 ms | 213,080 |
| 16 | naive segments | 143.50 ms | 132.13 ms | 185.96 ms | 1.125 ms | 0.191 ms | 0.345 ms | 0.177 ms | 427,096 |
| 16 | grouped xA + single B | 101.01 ms | 79.26 ms | 131.26 ms | 0.918 ms | 0.082 ms | 0.146 ms | 0.259 ms | 427,096 |

对比收益：

| batch | mean RTT reduction | p95 RTT reduction | compute reduction | B/GEMM reduction |
|---:|---:|---:|---:|---:|
| 8 | -113.58 ms (-61.4%) | -172.63 ms | -0.211 ms | -0.176 ms |
| 16 | -42.49 ms (-29.6%) | -54.70 ms | -0.207 ms | -0.199 ms |

新的结论：

- 修复 dtype id 后，mixed wire 的真实 delta bytes 与 activation bytes 对称，说明 server 确实按 mixed body 返回。
- grouped backend 明确降低 B/GEMM 和 decode/xA overhead，证明“segment 串行执行”确实是之前 tail 的重要来源之一。
- batch=8/16 下 grouped mixed backend 显著降低 mean 和 p95 RTT，说明 mixed precision 不能只做 wire format；必须配套 grouped/fused execution。
- 当前 grouped path 仍有 encode 开销增加，因为每个 dtype segment 仍分别 pack delta。下一步可继续做 grouped/fused encode 或直接让 scheduler 输出按 dtype 排布的 block。

### 5.18c Direct-body mixed encode

在 grouped xA + single cuBLAS B 后，本轮继续优化 mixed delta encode：

```text
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_b8_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_b16_200_20260626.json
multiLora/experiments/remote_lora_trace_replay_cuda_mixed_direct_encode_summary_20260626.json
```

尝试了两版：

1. `grouped_encode`：各 segment encode 到一个 device raw buffer，然后一次 D2H。
2. `direct_encode`：预分配最终 mixed response body，各 segment 的 D2H 直接写到最终 body 位置，避免中间 `segment_delta` vector 和二次 host copy。

server-side 结果：

| batch | backend | compute | encode | B/GEMM | 说明 |
|---:|---|---:|---:|---:|---|
| 8 | grouped current | 0.758 ms | 0.181 ms | 0.121 ms | grouped xA + single B |
| 8 | grouped device-buffer encode | 0.756 ms | 0.168 ms | 0.125 ms | 一次 raw D2H，收益很小 |
| 8 | direct-body encode | 0.723 ms | 0.140 ms | 0.122 ms | encode -0.041 ms |
| 16 | grouped current | 0.918 ms | 0.259 ms | 0.146 ms | grouped xA + single B |
| 16 | grouped device-buffer encode | 0.936 ms | 0.263 ms | 0.153 ms | 没有改善 |
| 16 | direct-body encode | 0.860 ms | 0.187 ms | 0.152 ms | encode -0.072 ms |

结论：

- direct-body encode 能降低 server-side encode：batch=8 降约 `0.041 ms`，batch=16 降约 `0.072 ms`。
- server-side compute 也随之下降：batch=8 降约 `0.035 ms`，batch=16 降约 `0.058 ms`。
- `grouped_encode` 的“一次 raw D2H”版本不稳定，说明主要收益不在 D2H 次数，而在减少 host 侧中间 buffer 和二次 copy。
- 本轮 direct encode 的 overlay RTT 明显漂移，batch=16 甚至出现 400ms 级 mean RTT；因此 direct encode 当前只作为 server-side backend evidence，不把 RTT 当作 primary claim。

下一步如果继续压 mixed encode，应该从 wire layout 入手：让 mixed response body 在 device/host 上天然按最终 wire layout 写入，或者让 scheduler 输出更少 segment 的 dtype-grouped block。

### 5.19 Dtype-aware cost model：什么时候选 INT8，什么时候选 INT4

为了把上述判断变成可复用的 scheduler signal，本轮新增：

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

基于 9 个 overlay-vs-localhost replay 点，拟合得到：

| parameter | value |
|---|---:|
| fitted base/intercept | 56.97 ms |
| fitted transfer slope | 0.0321 ms / KB |
| R2 | 0.917 |

模型给出的 best policy：

| batch | localhost | 10GbE 0.1ms | 1GbE 0.5ms | WiFi 200Mbps 5ms | overlay-fit 57ms |
|---:|---|---|---|---|---|
| 1 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |
| 4 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |
| 8 | fixed INT8 | fixed INT8 | fixed INT8 | fixed INT4 | fixed INT4 |

解释：

- 高带宽/低 RTT 路径下，当前 NumPy INT4 的本地 codec 开销超过 payload 收益，因此 INT8 更优。
- 带宽受限或 overlay 路径下，payload transfer 更重要，INT4 的 bytes reduction 可以抵消本地 codec 开销。
- fused codec/GEMM 的意义是降低 `local_worker_ms(INT4)`，让 INT4 不只在低带宽路径上有价值，也可能在 LAN 或高 batch 场景中成为 latency win。

这支撑 unified scheduler 的一个更强设计点：

> scheduler 应该根据 network profile、batch/block payload、quality sensitivity 和 `(dtype, implementation)` cost jointly choose precision，而不是固定使用某一种 precision。

## 6. 当前 Storyline 中每个实验的角色

### Experiment A：通信 RTT 与 full remote negative case

角色：

> 证明 naive design 不可行。

对应论文位置：

- Introduction motivation。
- Problem statement。
- Figure 1 negative result。

想表达：

> 如果按层远程执行 LoRA，延迟随远程层数线性增长，32 层达到约 1.8 s/token。

### Experiment B：LoRA compute benchmark

角色：

> 排除“Jetson 算力不足”这个解释。

对应论文位置：

- Motivation section。
- System opportunity。

想表达：

> Jetson 上 LoRA GEMM 很快，瓶颈是 communication granularity，而不是 arithmetic throughput。

### Experiment C：block-wise communication

角色：

> 引出 block-wise remote execution。

对应论文位置：

- Design motivation。
- System overview。

想表达：

> 只要把多个 LoRA 层合并成一个 block，remote LoRA 从完全不可行变成可调度的 latency cost。

### Experiment D：precision-aware activation transport

角色：

> 引出 precision-aware transport。

对应论文位置：

- Design component。
- Evaluation ablation。

想表达：

> 大 hidden、大 batch、大 block 时，payload 变成新瓶颈；FP16/INT8/INT4 的延迟和质量代价不同，因此系统应按层、adapter、module 或 block 动态选择传输精度。

### Experiment E：CUDA/C++ fused low-bit backend

角色：

> 证明 precision-aware transport 需要匹配硬件友好的 execution backend。

对应论文位置：

- Runtime design。
- Implementation。
- Evaluation ablation。

想表达：

> NumPy INT4 慢是 codec 实现问题，不是 INT4 方向本身不可行。把 unpack、dequant 和 LoRA projection 放进 CUDA/C++ fused path 后，low-bit payload savings 才能稳定转化为 worker-side latency/resource gain。

### Experiment F：adapter cache benchmark

角色：

> 引出 edge LoRA repository/cache 和 cache-aware scheduler。

对应论文位置：

- System design。
- Runtime scheduler。

想表达：

> adapter 可以放在边端，但冷加载会造成 tail latency，必须提前调度和缓存。

### Experiment G：multi-LoRA batching

角色：

> 引出 multi-user serving 下的 adapter-aware batching。

对应论文位置：

- System design。
- Throughput evaluation。

想表达：

> 单请求 LoRA kernel 太小，合批后 per-request cost 大幅下降。

### Experiment H：真实 LoRA layer ablation

角色：

> 引出 quality-aware placement。

对应论文位置：

- Motivation。
- Placement policy。

想表达：

> 不同 LoRA 层对任务行为影响不同，placement 不能只看延迟，也要看质量敏感性。

### Experiment I：Pareto simulation

角色：

> 把隐私、质量、延迟放到同一个 tradeoff 里。

对应论文位置：

- Problem formulation。
- Design target。

想表达：

> all-cloud、all-edge、selective-edge、hybrid placement 之间存在可量化 Pareto frontier。

## 7. 当前 Topic 的核心 Claims

### Claim 1：edge-owned LoRA serving 是有动机的

证据状态：概念动机成立，隐私风险需要文献或 threat model 补强。

已有支撑：

- LoRA adapter 是用户私有资产。
- all-cloud placement 暴露完整 adapter。
- edge-owned placement 能降低 adapter 上传。

还需要：

- 更明确 threat model。
- 说明 adapter 权重为什么可能敏感。
- 引用 model personalization / adapter privacy 相关工作。

### Claim 2：naive remote LoRA 不可行

证据状态：强。

已有支撑：

- overlay 实测约 56 ms/RPC。
- 32 层逐层约 1.8 s/token。
- localhost lower-bound 排除 Python-only 解释。

还需要：

- 补 LAN baseline，区分 WAN/overlay 与局域网部署。

### Claim 3：block-wise execution 可以打开可行空间

证据状态：强。

已有支撑：

- 32 层 block 后约 60 ms/token。
- persistent lower-bound 与通信 benchmark 一致。

还需要：

- 真正 persistent Jetson worker，而不是 lower-bound。
- 真实模型 decode pipeline 中测 end-to-end TPOT。

### Claim 4：大模型/multi-LoRA 下 compute 仍不是瓶颈，但 batching 仍必要

证据状态：强。

已有支撑：

- hidden=5120/rank=64/batch=32 仍约 0.059 ms。
- 16 adapters x 8 requests 后 per-request compute 降到 3-6 us。

还需要：

- grouped GEMM 或 fused kernel 对比当前顺序 cuBLAS。
- 更真实的 mixed-rank/mixed-adapter workload。

### Claim 5：payload 和 cache 会成为新的系统瓶颈

证据状态：强。

已有支撑：

- batch=8/block32，FP16 RPC 可达 4-5 MB，overlay RTT 376-482 ms。
- INT8 能把 5120 hidden 的 482 ms 降到 252 ms。
- 512 MB adapter p95 cold load 约 126 ms。

还需要：

- cache hit/miss 与 real request trace 的联合实验。
- prefetch/eviction policy prototype。

### Claim 6：low-bit transport 需要 CUDA/C++ fused codec + compute

证据状态：强。

已有支撑：

- localhost 下 NumPy INT4 比 INT8 慢，说明 naive codec 会抵消 payload/GEMM 收益。
- server-side breakdown 显示 batch=8 INT4 GEMM 比 INT8 少约 2.96 ms，但 NumPy decode 多约 2.80 ms。
- CUDA decode-only 把 batch=8 INT4 decode 从 3.152 ms 降到 0.0104 ms。
- fused xA + cuBLAS B 把 batch=8 INT4 full residual 从 NumPy worker 的 6.042 ms 降到 0.0583 ms。
- CUDA backend projection 显示 batch=8 INT4 overlay RTT 可从 72.19 ms 降到 65.77 ms。

这支撑：

> INT4/INT8 的系统价值不能只看 bytes factor。scheduler 必须把
> `(dtype, implementation)` 作为执行选项：NumPy INT4、CUDA codec INT4、
> fused INT4 和 hardware-aware packed INT4 不是同一个成本点。

还需要：

- 把 CUDA backend 接入 persistent TCP worker。
- 重跑真实 5090-to-Jetson trace replay。
- 加 per-layer mixed wire encoding，验证 sensitivity-balanced policy 不再近似为 INT8 wire。

### Claim 7：quality-aware layer placement 有必要

证据状态：中。

已有支撑：

- LoRA ablation proxy：top-k 明显优于 random-k。
- Meow/Woof/Oink：late8 普遍优于 early8。
- 3B GSM8K：middle8 低于 early/late/random。
- 3B GSM8K-50：random-k8 seeds 1-5 为 16-18/50，均值 17.4/50，说明 partial placement 有可行空间但不稳定。

还需要：

- 更大 benchmark。
- 更多真实 adapters。
- top-k、leave-one-out、per-layer sensitivity profiling。
- 任务级指标，而不是 substring hit。

## 8. 下一步最该补的实验

详细的实验矩阵和本轮 proxy 数据记录在：

```text
multiLora/experiments/next_motivation_experiment_plan_20260626.md
multiLora/experiments/design_point_motivation_suite_20260626.json
multiLora/experiments/precision_policy_quality_summary_20260626.json
multiLora/experiments/remote_lora_block_persistent_numpy_qwen3_20260626.json
```

### 8.1 最高优先级：grouped/fused mixed encode

目的：

> 在 grouped mixed xA + single cuBLAS B 已经完成后，继续减少 mixed delta pack/encode 的 segment overhead。

已有：

- `mixed_balanced` request dtype id bug 已修复。
- FP16/INT8/INT4 segment 已经可以写入 shared tmp，并用一次 cuBLAS B 完成 projection。
- batch=8/16 的 grouped path 已显著降低 mean 和 p95 RTT。

下一步需要实现：

- grouped/fused encode，避免每个 segment 分别 pack delta。
- 保留 server-side timing breakdown：decode、xA、B projection、encode、copy/sync。
- 对比 grouped mixed current encode 与 grouped/fused encode。

要回答：

- mixed backend 中剩余 encode overhead 是否会继续影响 tail。
- grouped/fused encode 是否能进一步降低 batch=8/16 mean 和 p95 RTT。
- scheduler 是否应该把 `(dtype, implementation)` 作为执行选项，而不只是选择 dtype。

### 8.1b 高优先级：persistent Jetson worker 扩展

已有：

- batch=8 persistent CUDA worker overlay replay。
- server 端 CUDA unpack/dequant + fused xA + cuBLAS B + CUDA delta pack。

下一步需要：

- 扩展 batch=1/4/16。
- 使用真实 adapter weights，而不是 synthetic weights。
- 加 concurrent requests 和 request-rate sweep。
- 一个 request frame 支持多个 adapter、多个 requests、多个 layer block。

要回答：

- block-wise remote LoRA 在并发 workload 下的 throughput/tail latency。
- CUDA backend 下 server-side overhead 是否仍稳定在亚毫秒级。
- batch/block payload 增大后真实吞吐和 tail latency 如何。

### 8.2 高优先级：更强 quality benchmark

目的：

> 把 partial LoRA 从 motivation evidence 推到可信 claim。

需要：

- 中文纠错换成更难样本或正式 CSC benchmark，避免 7B base 满分。
- GSM8K 或 math prompts 扩到 50-100 条。
- 至少 3-5 个不同任务 adapters。
- 对比 none/full/early/middle/late/random/top-k/leave-one-out。

要回答：

- partial LoRA 是否稳定接近 full。
- 哪些层对质量最敏感。
- layer sensitivity 是否和任务、rank、模型规模有关。

### 8.3 高优先级：scheduler prototype

目的：

> 把 block size、batch size、compression、cache state、quality score 联合起来。

需要：

- latency budget 输入。
- adapter cache state 输入。
- per-layer quality sensitivity 输入。
- payload estimator。
- 输出 placement plan：remote layers、cloud layers、per-layer/per-block precision、block size。

要回答：

- scheduler 是否优于 fixed block/fixed layer strategy。
- 在不同 SLO 下如何选择 privacy-quality-latency tradeoff。

### 8.4 中优先级：LAN baseline

目的：

> 补全网络条件谱系。

已有：

- localhost lower-bound。
- overlay negative case。

缺少：

- 1GbE LAN。
- 10GbE LAN。

要回答：

- 在真实边缘局域网中，remote LoRA 是否可以支持更细粒度 placement。
- 当前 56 ms overlay 是否过于悲观。

### 8.5 高优先级：precision-aware transport 实验

目的：

> 证明动态选择 FP16 / INT8 / INT4 比固定精度更适合 cloud-edge LoRA serving。

实验 1：离线 sensitivity profiling。

- 选择 Meow/Oink/Woof、3B GSM8K、中文纠错 LoRA。
- 对每个 adapter、layer、target module 采集真实 LoRA input activation。
- 分别用 FP16、INT8、INT4 计算 LoRA delta。
- 记录 relative error、cosine similarity、layer id、module type、adapter id。

要回答：

- 不同 layer/module 的 INT8/INT4 误差是否明显不同。
- 是否存在低敏感层可以安全使用 INT4。
- 是否存在必须 FP16 或 INT8 的高敏感层。

实验 2：固定精度与 mixed precision policy 对比。

baseline：

- all FP16。
- all INT8。
- all INT4。
- random mixed precision。
- sensitivity-aware mixed precision。

指标：

- bytes/token。
- RTT / TPOT。
- delta relative error。
- task hit rate / benchmark score。

要回答：

- sensitivity-aware mixed precision 是否能接近 FP16/INT8 的质量，同时接近 INT8/INT4 的字节量。
- random mixed precision 是否不稳定。
- all INT4 是否在任务级质量上明显退化。

实验 3：SLO-driven runtime precision selection。

设置：

- strict SLO：100 ms/token。
- medium SLO：250 ms/token。
- relaxed SLO：500 ms/token。

策略：

- relaxed：更多 FP16/INT8。
- strict：更多 INT8/INT4。
- 当 block payload 超 budget 时，优先降低低敏感层精度。

指标：

- SLO attainment。
- average / P95 TPOT。
- network bytes/token。
- task quality。

要回答：

- 动态精度是否能根据不同 SLO 自动移动到合适的 latency-quality tradeoff。

实验 4：placement 与 precision 联合优化。

对比：

- fixed layer placement + fixed INT8。
- quality-aware placement + fixed INT8。
- fixed placement + precision-aware transport。
- quality-aware placement + precision-aware transport。

要回答：

- placement 和 precision 单独做是否都有收益。
- 联合优化是否优于单独优化。

可写成优化问题：

```text
choose layer placement p_i and transport precision q_i
maximize quality_score(p, q)
subject to latency(p, q) <= SLO
           privacy_exposure(p) <= budget
           cache_cost(adapter) <= budget
```

其中：

- `p_i`: 第 i 层 LoRA 在 cloud / edge / skip。
- `q_i`: 第 i 层或第 i 个 block 的 activation transport precision，取 FP16 / INT8 / INT4。
- `quality_score`: 来自 offline profiling 或 calibration prompts。
- `latency`: 来自 RTT、payload size、compute、cache load 的估计。

## 9. 2604.07173v1 / InfiniLoRA 可参考点

`multiLora/2604.07173v1.pdf` 是 **InfiniLoRA: Disaggregated Multi-LoRA
Serving for Large Language Models**。它和当前 topic 高度相关，但问题设定不完全一样。

InfiniLoRA 的核心设定是：

> 把 LoRA execution 从 LLM engine 中解耦出来，使用共享 LoRA Server 来服务多
> 个 LLM instances，从而提升 multi-LoRA serving 的资源利用率和 SLO 满足率。

我们的设定是：

> base model 在云端，私有 LoRA 由边端持有；重点是 privacy-aware cloud-edge
> placement，以及 remote block execution 的通信/质量/缓存权衡。

所以 InfiniLoRA 更像是“同机房/集群内 disaggregated LoRA serving”的参考系统，
而我们是“cloud-edge/private adapter owned by user”的扩展问题。

### 9.1 可以直接参考的模型与 workload

InfiniLoRA 的实验里使用了 MoE/大模型 multi-LoRA serving 负载，PDF 中可识别到的模型包括：

| model family | 可参考性 | 对我们实验的启发 |
|---|---|---|
| GPT-OSS-20B | 高 | 可作为 medium/large open model serving benchmark 的候选 |
| Qwen3-30B-A3B | 高 | 与我们已使用 Qwen3/Qwen2.5 系列一致，适合作为后续 MoE/Qwen 系 benchmark |
| Mixtral-8x7B | 高 | 经典 MoE serving benchmark，可用于 multi-LoRA + MoE 组合场景 |
| Scaled-MoE | 中 | 可参考结构和规模，但需要确认本地是否容易复现实验 |
| DBRX | 中 | 适合大 MoE serving 对比，但本地部署和 adapter 准备成本较高 |

它的 workload 设计也很值得借鉴：

| workload component | InfiniLoRA 做法 | 我们可借鉴的版本 |
|---|---|---|
| adapter popularity | LoRA adapter popularity follows Zipf distribution, parameter about 1.2 | 用 Zipf 模拟用户私有 LoRA 热度，替代当前手工 hot-set |
| request arrival | Poisson process | 用 Poisson 到达模拟在线 serving，而不是固定 batch microbench |
| input/output length | sampled from BurstGPT | 用 BurstGPT 或 ShareGPT 长度分布替代固定 token 长度 |
| multi-tenant setting | many adapters shared across requests | 构造 100/1K/10K adapter repository，测试 cache/scheduler |
| load sweep | varying request rates | 扫 request rate，画 P95 TTFT / TPOT / SLO attainment 曲线 |

这些设定可以显著加强我们目前 motivation 实验的真实性。当前实验大多是 microbenchmark；
下一步可以把 InfiniLoRA 的 workload generator 思路搬过来，形成更像 serving paper 的 evaluation。

### 9.2 可以直接参考的指标

InfiniLoRA 使用的 serving 指标很适合我们：

| metric | 含义 | 我们应该怎么用 |
|---|---|---|
| P95 TTFT | 首 token 延迟尾部 | 衡量 adapter cache miss、prefetch、remote worker startup 对用户体验的影响 |
| Average TPOT | 每输出 token 平均延迟 | 衡量 remote block execution 和 communication payload |
| SLO attainment | 满足延迟 SLO 的请求或 adapter 比例 | 衡量 scheduler 是否真的优于 fixed placement |
| throughput / serviceable request rate | 系统可承载请求率 | 衡量 multi-LoRA batching 和 edge worker 并发能力 |
| GPU memory / cache residency | LoRA cache 容量和命中 | 对应我们的 adapter repository/cache 设计 |

我们现在已有 TPOT proxy、cache p95、payload RTT、per-request compute，但还缺：

- P95 TTFT。
- end-to-end request-level SLO attainment。
- request rate sweep。
- cache residency / eviction under realistic adapter popularity。

### 9.3 可以参考的 baseline 设计

InfiniLoRA 的对比重点是 disaggregated LoRA Server 相对传统 multi-LoRA serving 的优势。
我们可以借鉴 baseline 分类，但要改成 cloud-edge/privacy 版本：

| baseline type | 对我们可用的对应版本 |
|---|---|
| all-in-one LoRA serving | all-cloud：base + full LoRA 都在 5090 |
| edge-only serving | all-edge-full-model：base + LoRA 都在 64GB Jetson |
| disaggregated LoRA server | edge-worker：LoRA block 在 Jetson，base 在 5090 |
| static provisioning | fixed block size / fixed remote layers |
| SLO-driven provisioning | latency-budget scheduler |
| cache-aware serving | edge adapter cache + prefetch/eviction |
| batching-aware serving | adapter/rank bucket batching |

我们不应该直接复刻 InfiniLoRA 的 claim，因为它没有强调用户私有 LoRA 留在边端。
但可以复刻它的实验结构：

1. 对比多个 baseline。
2. 扫 request rate。
3. 看 TTFT/TPOT/SLO attainment。
4. 用 Zipf adapter popularity 和 BurstGPT length distribution。
5. 报告 cache residency 和 GPU utilization。

### 9.3b 必须加入 all-edge-full-model baseline

当前 Jetson 是 64GB 版本，因此不能把 all-edge baseline 简化成“放不下”。更合理的判断是：

> 7B 级别 base + LoRA 大概率能放进 64GB Jetson；all-edge 的主要问题应从容量变成 TPOT、TTFT、batch size、KV cache、内存带宽和多用户吞吐。

因此最终 evaluation 必须包含：

```text
all_edge_full_model = base model + LoRA adapter both on Jetson
```

它回答 reviewer 最可能问的问题：

> 既然 LoRA 在 Jetson 上，为什么不把 base model 也放在 Jetson 上跑？

baseline 三角关系应写成：

| system path | 放置方式 | 代表含义 | 预期优势 | 预期劣势 |
|---|---|---|---|---|
| all-cloud | base + LoRA 都在 5090 | 性能/吞吐上界 | TPOT/throughput 最强 | adapter privacy 最弱 |
| all-edge-full-model | base + LoRA 都在 Jetson | 隐私上界 | adapter 不离开边端，甚至 activation 也不出边端 | base decode 慢、batch/并发弱、KV cache 压力大 |
| hybrid edge-owned LoRA | base 在 5090，LoRA 在 Jetson | 本文目标 | 利用云端 base 算力，同时保留 LoRA edge ownership | 需要 remote block、precision、cache、scheduler |

需要测试的模型：

| model | all-edge 目的 |
|---|---|
| Qwen3-0.6B + animal LoRA | sanity check，确认 pipeline |
| Qwen2.5-1.5B + CSC LoRA | small model edge-only 是否已经足够 |
| Qwen2.5-3B + GSM8K LoRA | medium model 的 latency/quality tradeoff |
| Qwen2.5-7B + CSC LoRA | 64GB Jetson 的关键 baseline |

每个模型至少测：

- base only on Jetson。
- base + full LoRA on Jetson。
- all-cloud base + LoRA on 5090。
- hybrid cloud-base + edge-LoRA blockwise。

指标：

| metric | 为什么重要 |
|---|---|
| TTFT | prefill、模型加载和 cache 对首 token 的影响 |
| TPOT / tokens/s | decode 性能，直接回答 Jetson 跑 base 是否慢 |
| max batch size / concurrency | 回答 all-edge 能否支持多用户 serving |
| peak memory / KV cache footprint | 64GB 是否只是权重够，还是 batch/seq 受限 |
| power | edge-only 的能耗边界 |
| quality | 确认 all-edge/full LoRA 质量上界 |

这会让论文主线更完整：

> all-cloud sacrifices adapter privacy; all-edge-full-model preserves the strongest privacy but can underuse cloud GPU resources and suffer on throughput/latency for larger models or multi-user workloads; hybrid edge-owned LoRA keeps adapter ownership at the edge while using cloud GPUs for the heavy shared base model.

### 9.4 对当前 topic 最有帮助的实验借鉴

优先借鉴这几类：

1. **Zipf adapter popularity**
   - 当前 cache benchmark 是 synthetic hot-set。
   - 后续应改成 Zipf popularity，参数可先用 1.2。
   - 指标：cache hit rate、adapter cold load p95、TTFT tail。

2. **Poisson request arrivals**
   - 当前通信/compute benchmark 是固定 batch。
   - 后续应加入到达过程，测试 scheduler 在动态 batch 下的效果。
   - 指标：P95 TTFT、average TPOT、SLO attainment。

3. **BurstGPT/ShareGPT length distribution**
   - 当前 request token 长度固定，不像真实 workload。
   - 后续应采样 prompt/output 长度，让 prefill/decode 比例更真实。
   - 指标：prefill latency、decode TPOT、queueing delay。

4. **SLO-driven provisioning**
   - 我们当前 Pareto simulation 已经有 100 ms / 500 ms budget。
   - 后续可以实现 scheduler，根据 SLO 自动选 remote layer count、block size、compression dtype。
   - 指标：SLO attainment improvement over fixed policy。

5. **MoE + LoRA large-model setting**
   - InfiniLoRA 使用 GPT-OSS-20B、Qwen3-30B-A3B、Mixtral-8x7B、DBRX 等模型。
   - 我们短期不一定复现这些大模型，但可以先用 Qwen2.5 1.5B/3B/7B 建立方法，再把 Qwen3-30B-A3B 或 Mixtral-8x7B 作为最终扩展实验。

### 9.5 与 InfiniLoRA 的关键差异

这个差异很重要，能帮助我们避免 topic 撞车：

| dimension | InfiniLoRA | 当前 topic |
|---|---|---|
| LoRA ownership | 主要是服务端资源管理问题 | LoRA 由用户/边端持有，强调 privacy |
| deployment | disaggregated LoRA Server, likely data-center oriented | cloud 5090 + edge Jetson, high RTT/low bandwidth |
| bottleneck | LoRA server sharing、cache、SLO provisioning | remote activation/delta RTT、payload、edge cache、quality placement |
| placement | LoRA execution disaggregated from LLM instances | layer/block-level cloud-edge placement |
| quality | 更偏 serving latency/SLO | 必须考虑 partial LoRA 对任务质量的影响 |

因此我们的 novelty 可以放在：

> InfiniLoRA shows disaggregating LoRA execution is useful inside large-scale serving systems;
> our work asks how to make LoRA disaggregation viable when adapters are edge-owned and
> cannot be fully uploaded to the cloud.

## 10. 结合 InfiniLoRA 后的下一步实验计划

### 10.1 Workload generator

新增一个 serving workload generator：

- adapter id 按 Zipf 分布采样。
- request arrival 按 Poisson process。
- prompt/output length 采样 BurstGPT 或 ShareGPT 分布。
- 支持 adapter count：100、1K、10K。
- 支持 request rate sweep。

输出 trace：

```text
timestamp, adapter_id, prompt_len, output_len, slo_ms, priority
```

### 10.2 End-to-end serving prototype

在 persistent Jetson worker 上做端到端：

- 5090 负责 base model decode mock 或真实 decode loop。
- Jetson 负责 LoRA block compute。
- 支持 FP16/INT8/INT4 activation transport。
- 支持 per-layer/per-block precision selection。
- 支持 adapter cache。
- 支持 batching。

先做 mock decode 也可以，因为当前要验证的是 LoRA remote path 的 scheduler。

### 10.3 Baselines

最终 evaluation 应围绕一个问题：

> 在 LoRA 私有、边端持有 adapter 的条件下，我们的方法是否能在低延迟、低隐私暴露、可接受质量和高吞吐之间取得比固定策略更好的 tradeoff？

baseline 不建议只写成一个平铺列表。更清楚的组织方式是三层：end-to-end 主对比、设计点消融、已有系统参考。

第一层：end-to-end 主对比。它直接支撑最终系统 claim。

| baseline | 对应设计点 | 作用 |
|---|---|---|
| no_lora | quality lower bound | 不使用 LoRA，延迟最好、隐私最好、质量下界 |
| all_cloud_full_lora | privacy upper-risk bound | base + full LoRA 都在云端，质量和延迟上界，但隐私最差 |
| all_edge_full_model | privacy upper bound | base + LoRA 都在 64GB Jetson，回答为什么不全放边端 |
| edge_lora_remote_per_layer | block-wise execution | base 在 5090，LoRA 每层远程调用 Jetson，negative baseline，证明 naive 不可行 |
| edge_lora_remote_block_fp16 | block-wise execution | base 在 5090，全部 LoRA 层在边端执行，合成一个或多个 FP16 block，证明 block-wise 的必要性 |
| fixed_int8_block | precision-aware transport | 全部 remote activation 使用 INT8，作为强压缩 baseline |
| fixed_int4_block | precision-aware transport | 全部 remote activation 使用 INT4，作为激进压缩和质量风险 baseline |
| static_hot_prefetch_int8_batch4 | cache + batching | 固定 cache/prefetch/batching 策略，用来证明单点优化仍不够 |
| ours_full_scheduler | unified scheduler | latency/cache/payload/quality-aware scheduler |

第二层：设计点消融。它解释 ours 为什么需要这些模块。

| ablation baseline | 去掉或固定的部分 | 要回答的问题 |
|---|---|---|
| no_blocking / block=1 | 不做 block-wise RPC | 细粒度远程 LoRA 是否被 RTT 拖垮 |
| edge_lora_remote_block_fp16 | 不做 activation compression | 只减少 RPC 次数是否足够 |
| all INT8 / all INT4 | 不做动态精度选择 | 单一精度能否同时满足质量和 SLO |
| random_mixed_precision | 不使用 sensitivity signal | 随机混合是否不可靠 |
| cache_unaware / LRU_only | 不使用 hot adapter prefetch | cache state 是否影响 TTFT tail |
| batching_unaware / batch1 | 不做 multi-LoRA batching | 边端小 GEMM 是否需要合批 |
| fixed_edge_k | quality-aware placement | 固定远程 k 层，例如 edge4/edge8/edge16 |
| fixed_early8 / fixed_middle8 / fixed_late8 | quality-aware placement | 固定层段 placement，用来对比 quality-aware placement |
| random_edge_k | quality-aware placement | 随机选择远程层，证明 layer-aware selection 的必要性 |
| no_slo_rescue | 不根据 queue/cold-load 临时降精度 | 逐请求动态策略是否能改善 SLO attainment |

第三层：已有系统参考。它主要帮助定位相关工作，不应该被解释成完全同场景替代方案。

| system baseline | 用法 |
|---|---|
| vLLM / S-LoRA style all-cloud | 标准云端 multi-LoRA serving baseline；用于吞吐/质量上界，但 privacy exposure=1 |
| InfiniLoRA-like disaggregated LoRA server | datacenter disaggregation 参考；可借鉴 cache/SLO 指标，但需要说明它不解决 edge-owned adapter privacy |

### 10.4 Metrics

参考 InfiniLoRA，并结合当前 topic 的 privacy 和 quality placement 特点，正式指标应分四类。

Latency / serving 指标：

| metric | 含义 |
|---|---|
| P50/P95 TTFT | 首 token 延迟，受 adapter cold load、prefetch、remote worker startup 和 queueing 影响 |
| Average TPOT | 平均每 token decode 延迟 |
| P95/P99 TPOT | 尾延迟，验证 scheduler 是否稳定 |
| SLO attainment | 满足 100 ms / 250 ms / 500 ms token budget 的请求比例 |
| Throughput under SLO | 在满足 SLO 前提下的最大 req/s 或 token/s |
| Queueing delay | batching、cache admission 和 workload burst 是否引入额外等待 |

Quality 指标：

| metric | 含义 |
|---|---|
| task accuracy / hit rate | 当前小实验使用 target hit rate，正式实验应换 benchmark accuracy |
| quality retention | `quality(policy) / quality(full_lora)`，衡量 partial/mixed policy 保留多少 full LoRA 质量 |
| delta relative error | FP16 vs INT8/INT4 LoRA residual 的相对误差 |
| cosine similarity to FP16 delta | LoRA residual 方向保真度 |
| per-layer sensitivity score | 解释哪些 layer/block 必须保留高精度或优先放在边端 |

Privacy / exposure 指标：

| metric | 含义 |
|---|---|
| cloud LoRA exposure ratio | 上传到云端的 LoRA 层比例 |
| cloud LoRA parameter ratio | 上传到云端的 LoRA 参数比例 |
| edge-owned ratio | 仍保留在边端的 adapter 或 LoRA 参数比例 |
| privacy budget | 允许云端看到多少 LoRA 权重，用于约束 placement |
| privacy budget violation rate | scheduler 是否稳定满足隐私约束 |

System resource 指标：

| metric | 含义 |
|---|---|
| network bytes/token | FP16/INT8/INT4 和 block size 的直接效果 |
| adapter cache hit rate | cache-aware scheduler 是否有效 |
| adapter cold-load p95 | 大 adapter 引入的尾延迟 |
| edge GPU utilization | multi-LoRA batching 是否提升 Jetson 利用率 |
| batch size / adapters per batch | scheduler 实际合批效果 |
| precision mix | FP16/INT8/INT4 层数或 block 数占比 |
| cache residency / eviction rate | hot adapter pinning 和 eviction 策略是否有效 |

这些指标可以组成最终主结论：

> ours 不一定在单个维度上绝对最优，但应在 latency-quality-privacy Pareto 上整体优于固定策略。

推荐主图：

- latency-quality-privacy Pareto frontier：x 轴为 P95 TPOT/TTFT，y 轴为 quality retention，颜色表示 privacy exposure，点大小表示 network bytes/token。
- workload SLO curve：x 轴为 request rate 或 adapter cache slots，y 轴为 SLO attainment，对比 cache_unaware、LRU、hot-prefetch、ours。
- precision-quality curve：x 轴为 bytes/token，y 轴为 task accuracy 或 quality retention，对比 FP16、INT8、INT4、random mixed、ours。
- placement ablation bar chart：对比 early/middle/late/random/top-k/ours 的 quality retention 和 privacy exposure。
- resource breakdown：拆分 network bytes、cold-load penalty、queueing delay、edge GPU utilization，解释 scheduler 的收益来自哪里。

每个指标和 claim 的对应关系建议固定如下：

| claim | 主指标 | 必要 baseline |
|---|---|---|
| 为什么不全放 Jetson | TTFT、TPOT、tokens/s、max batch、memory | all_edge_full_model vs all_cloud_full_lora vs hybrid |
| per-layer remote LoRA 不可行 | P95 TPOT | edge_lora_remote_per_layer |
| block-wise remote execution 必要 | P95 TPOT、RPC calls/token | edge_lora_remote_per_layer vs edge_lora_remote_block_fp16 |
| precision-aware transport 有价值 | bytes/token、quality retention | FP16、INT8、INT4、random mixed |
| cache-aware scheduling 必要 | P95 TTFT、cache hit、SLO attainment | cache_unaware、LRU、hot_prefetch |
| batching 提升资源效率 | edge GPU utilization、throughput under SLO | batch1 vs batch4/8 |
| quality-aware placement 必要 | task accuracy、quality retention | fixed early/middle/late/random |
| unified scheduler 优于固定策略 | Pareto frontier、SLO attainment | fixed_int8、fixed_int4、hot_prefetch_int8、ours |

### 10.5 推荐补的模型和 benchmark

短期可做：

- Qwen2.5-1.5B/3B/7B + 当前 PEFT adapters。
- Qwen3-0.6B animal-noise adapters，用作 controllable sanity check。
- 中文纠错更难 benchmark，替换当前 10 条 easy prompts。
- GSM8K/数学 prompts 扩到 50-100 条。

中期可做：

- Mixtral-8x7B + LoRA adapters。
- Qwen3-30B-A3B + LoRA adapters。
- 如果显存和模型准备允许，再考虑 GPT-OSS-20B 或 DBRX。

重点不是一开始就复刻 InfiniLoRA 的所有大模型，而是先复刻它的 workload/metric 方法，
再把模型规模逐步推大。

### 10.6 推荐主图和主表

建议最终 paper 至少包含这些图：

1. Latency-Quality-Privacy Pareto 图：
   - x 轴 latency 或 TPOT。
   - y 轴 quality retention。
   - 颜色或点大小表示 privacy exposure。

2. SLO attainment vs request rate：
   - 对比 all-cloud、all-edge、fixed-int8、fixed-k、ours。
   - 证明 scheduler 在高负载下保持更多请求满足 SLO。

3. TPOT breakdown：
   - 分解 compute、network、cache load、queueing。
   - 证明主要瓶颈从 per-layer RTT 转移到 payload/cache/scheduling。

4. Network bytes/token vs quality retention：
   - 对比 all FP16、all INT8、all INT4、random mixed、precision-aware。
   - 证明 precision-aware 比固定精度有更好的 tradeoff。

5. Cache hit rate / cold-load tail：
   - 对比 cache-unaware 和 cache-aware。
   - 证明 adapter repository/cache 必须进入 scheduler。

6. Placement / precision ablation：
   - no scheduler。
   - + block-wise。
   - + batching。
   - + cache-aware。
   - + quality-aware placement。
   - + precision-aware transport。

最终主表可以采用：

| method | latency | quality | privacy | bytes | SLO |
|---|---:|---:|---:|---:|---:|
| no_lora | lowest | worst | best | lowest | high |
| all_cloud_full_lora | low | best | worst | low | high |
| all_edge_full_model | model-size dependent | best | best | none | low-to-medium |
| edge_lora_remote_per_layer | extremely high | good | high | medium | low |
| edge_lora_remote_block_fp16 | medium-high | good | high | high | medium |
| fixed_edge8_int8 | medium | medium | high | medium | medium |
| quality-aware placement | medium | high | high | medium | high |
| precision-aware transport | lower | high | high | lower | higher |
| ours_full_scheduler | best tradeoff | close to full | high | low | highest |

## 11. 当前最适合写进 Proposal 的主线

可以按下面逻辑写：

1. LoRA personalization 正在变成 multi-user LLM serving 的常态，但 adapter 可能包含私有信息。
2. 一个隐私友好的方案是 edge-owned LoRA：base model 在云端，adapter 留在用户边端。
3. 直接把每层 LoRA remote execution 会失败：实测 32 层约 1.8 s/token。
4. 失败原因不是边端算力：Jetson LoRA residual compute 只有 0.02-0.06 ms。
5. 因此需要改变系统粒度：block-wise remote execution 将多层合并为一次 RPC，可把 32 层远程成本降到约 60 ms/token。
6. 但 multi-user、大模型、大 batch 下 payload 和 cache 成为新瓶颈：batch=8/block32 的 FP16 RPC 可达 4-5 MB，512 MB adapter cold load p95 约 126 ms。
7. 高负载下 cache miss 会变成 queue tail；512 MB/128 slots/8 req/s proxy 显示 hot-prefetch+batch4 可把 TTFT SLO 从 46.4% 提到 73.3%。
8. Workload-level Pareto proxy 显示，固定 INT8 和 mixed precision 分别构成质量优先与字节优先的私有 LoRA frontier 点。
9. Trace-level scheduler proxy 显示，逐请求 SLO-aware precision rescue 可以把 balanced policy 的 SLO 从 73.3% 提到 77.1%，同时保持 quality retention 1.013。
10. Precision-aware activation transport、multi-LoRA batching、cache-aware scheduling 是必要组件。
11. 质量侧不能只按延迟切层：真实 LoRA ablation 显示不同层段对任务行为影响不同。
12. 因此本文要设计一个 latency-, cache-, precision-, and quality-aware scheduler for edge-owned multi-LoRA serving。

## 12. 当前最谨慎的结论表述

建议使用这些表述：

- “我们的实验表明，边端 LoRA residual compute 不是主要瓶颈；通信粒度和 payload 才是主要瓶颈。”
- “naive per-layer remote LoRA 在高 RTT cloud-edge path 下不可行。”
- “block-wise execution 将 remote LoRA 从 negative case 转化为可调度的设计空间。”
- “FP16/INT8/INT4 activation transport 构成了不同的 latency-quality tradeoff，值得进行 sensitivity-aware dynamic selection。”
- “多 LoRA batching 可以显著降低 per-request LoRA compute，并提高边端 GPU 利用率。”
- “真实 LoRA 消融表明层选择会影响任务行为，因此 placement 需要 quality awareness。”

不建议现在使用这些过强表述：

- “partial LoRA 总能保持 full LoRA 质量。”
- “late layers 总是最重要。”
- “INT8 或 INT4 一定不影响任务质量。”
- “动态精度选择一定优于固定 INT8。”
- “我们已经实现了完整可部署系统。”
- “当前简化 prompts 的命中率可以代表正式 accuracy。”

## 13. 当前 Motivation 实验 Step-by-step 总结

这一阶段的目标是为每个设计点补足 motivation evidence，而不是直接证明完整系统最优。已经完成的实验链条如下。

| step | 实验测试 | 如何测试 | 支撑目标 | 当前结论 |
|---:|---|---|---|---|
| 1 | naive per-layer remote LoRA negative case | 5090 到 Jetson 每层远程调用 LoRA residual，测 overlay RTT 和 token-level projection | 证明不能逐层 RPC | 单次 overlay RPC 约 56 ms，32 层约 1.8 s/token，必须 block-wise |
| 2 | block-wise remote execution | 把多个 LoRA layers 合成一个 remote block，比较 block=1 和 block=all | 证明通信粒度要变粗 | Qwen3 proxy 28 层从约 1571.52 ms 降到约 58.41 ms |
| 3 | Jetson LoRA compute microbenchmark | 在 Jetson 上用 cuBLAS sweep hidden/rank/batch | 证明边端算力不是第一瓶颈 | 7B/8B proxy hidden 下 LoRA residual 多数为 0.02-0.06 ms |
| 4 | activation/delta precision compression | FP16/INT8/INT4 对真实 LoRA activation/delta 计算 error 和 bytes | 证明 precision 是 tradeoff knob | INT8 error 可控，INT4 error 大，不能全局固定 dtype |
| 5 | task-level precision quality | Qwen2.5-3B GSM8K-50 上测 FP16、INT8、INT4、random mixed、sensitivity-balanced | 证明 precision 会影响任务效用 | FP16/INT8 18/50，INT4 16/50，balanced 19/50 |
| 6 | NumPy vs CUDA low-bit codec | 比较 NumPy unpack/dequant、CUDA decode、fused xA、fused xA + cuBLAS B | 证明 low-bit backend 必须 fused | batch=8 INT4 decode 3.152 ms -> 0.0104 ms，完整 residual 0.0583 ms |
| 7 | persistent CUDA worker replay | 把 CUDA fused path 接入 Jetson TCP worker，5090 发 trace replay | 证明 backend 优化能转化为系统 RTT | INT4 compute 7.93 ms -> 0.60 ms，RTT 72.19 ms -> 64.44 ms |
| 8 | mixed wire replay and grouped backend | 修复 mixed dtype id；对比 naive per-segment 与 grouped xA + single B | 证明 mixed precision 依赖 backend implementation | batch=8 mean RTT 185.03 ms -> 71.45 ms；batch=16 143.50 ms -> 101.01 ms |
| 9 | quality-aware layer ablation | 对 Meow/Oink/Woof、1.5B CSC、3B GSM8K、7B CSC 做 none/full/early/middle/late/random | 证明 placement 需要质量感知 | 不同层段质量差异明显，random-k8 不稳定，7B CSC 有 ceiling effect |
| 10 | random-k8 stability | 3B GSM8K-50 对 random keep-8 跑 seeds 1-5 | 证明 partial LoRA 不能靠随机策略 | random-k8 为 16-18/50，mean 17.4/50，middle8 仅 15/50 |
| 11 | adapter cache/cold load | Jetson 上测 128MB-512MB adapter load，结合 workload cache simulation | 证明 cache-aware scheduling 必要 | 512MB p95 cold load 约 126.64 ms，batch4/hot-prefetch 明显改善 SLO |
| 12 | multi-LoRA batching | Jetson cuBLAS grouped multi-LoRA microbenchmark 和 workload proxy | 证明小 GEMM 需要 batching | grouped batching 将 per-request compute 降到微秒级，batch4 提升高负载 SLO |
| 13 | trace-level unified scheduler proxy | 输入 Zipf popularity、Poisson arrivals、cache、quality、backend cost，比较 fixed 与 dynamic policies | 证明需要联合调度 | dynamic INT8-wire 比 fixed INT8 少约 23.6% bytes，SLO 基本持平 |
| 14 | network/profile-aware cost model | 用 overlay-vs-localhost replay 拟合 RTT = base + transfer + worker cost | 证明 scheduler 要看 network 和 implementation | localhost/10GbE 偏 INT8，WiFi/overlay 偏 INT4 |

这些实验共同支持的 topic 结论是：

> edge-owned multi-LoRA serving 的主要挑战不是单个 LoRA GEMM，而是 remote execution granularity、activation/delta payload、adapter cache tail、mixed precision runtime、multi-LoRA batching 和 quality-aware placement 的联合调度问题。

当前可以比较稳地 claim：

- naive per-layer remote LoRA 不可行。
- block-wise remote execution 是必要条件。
- Jetson 可以承担 LoRA residual compute。
- FP16/INT8/INT4 构成 latency-quality-payload tradeoff，不能固定单一 precision。
- low-bit wire precision 需要 CUDA/C++ fused codec + LoRA compute backend。
- quality-aware placement 有必要，但还需要更正式 benchmark。
- cache-aware scheduling 和 multi-LoRA batching 是高负载场景的必要组件。
- unified scheduler 应该把 `dtype`、`implementation`、cache、batch、quality sensitivity 和 network profile 一起建模。

当前还剩的关键实验：

1. **Grouped/fused mixed CUDA backend**：消掉 mixed wire naive segment overhead，对比 dynamic INT8-wire、dynamic mixed naive、dynamic mixed grouped。
2. **Persistent CUDA worker 扩展**：batch=1/4/16、concurrent requests、request-rate sweep、真实 adapter weights。
3. **Per-layer/per-block mixed wire**：把 sensitivity-balanced 从 proxy 推到真实 layer/block encoding。
4. **更强 quality benchmark**：GSM8K/math 扩样本，中文纠错换难集，增加 adapters，做 top-k/leave-one-out。
5. **真实 runtime scheduler**：从 trace proxy 进入 vLLM decode loop 或最小 runtime prototype。
6. **Native hardware low-bit upper bound**：adapter A/B 权重量化后，再测 CUTLASS/cuBLASLt INT4/INT8 baseline。
