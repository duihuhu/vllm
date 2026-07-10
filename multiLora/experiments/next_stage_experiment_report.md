# Larger-Model Multi-LoRA 下一阶段实验记录

日期：2026-06-25

## 1. 实验目标

在前一阶段 motivation 中，已经证明单个 LoRA residual compute 远小于 5090 -> Jetson overlay RTT。因此下一步需要回答两个问题：

1. 当模型/LoRA 规模变大时，LoRA compute 是否仍然不是瓶颈。
2. 当系统同时服务多个请求、多个私有 LoRA 时，如何通过 block-wise 和 multi-LoRA batching 提升边端 GPU 利用率，同时避免网络 payload 变成新瓶颈。

本轮实验围绕 larger-model proxy 和 multi-LoRA batching 展开，覆盖：

- hidden size: 1024/2048/4096/5120
- LoRA rank: 8/16/32/64
- request batch: 1/8/32
- adapter count: 1/4/8/16
- requests per adapter: 1/2/4/8
- communication dtype: FP16/INT8
- block size: 1/8/32
- adapter size: 128/256/512 MB

## 2. 结果文件

```text
multiLora/experiments/cublas_lora_compute_scaling_jetson_20260625.jsonl
multiLora/experiments/cublas_multi_lora_batch_jetson_20260625.jsonl
multiLora/experiments/comm_bench_overlay_scaling_h2048_5120_b1_20260625.json
multiLora/experiments/comm_bench_localhost_scaling_h2048_5120_b1_20260625.json
multiLora/experiments/comm_bench_overlay_scaling_h4096_5120_b8_20260625.json
multiLora/experiments/cache_bench_jetson_128mb_20260625.json
multiLora/experiments/cache_bench_jetson_256mb_20260625.json
multiLora/experiments/cache_bench_jetson_512mb_20260625.json
multiLora/experiments/cublas_multi_lora_batch_bench.cu
multiLora/experiments/run_lora_manifest_suite.py
multiLora/experiments/lora_manifest_medium_large_template.json
multiLora/experiments/lora_manifest_smoke_qwen3_0p6b.json
multiLora/experiments/manifest_smoke_results_20260625.json
```

## 3. 大模型 LoRA Compute Scaling

Jetson AGX Orin MAXN + `jetson_clocks`，cuBLAS FP16，计算：

```text
delta = (x A) B
```

关键结果：

| hidden | rank | batch | mean compute | p95 compute |
|---:|---:|---:|---:|---:|
| 1024 | 16 | 1 | 0.0250 ms | 0.0259 ms |
| 4096 | 64 | 1 | 0.0262 ms | 0.0272 ms |
| 4096 | 64 | 32 | 0.0652 ms | 0.0678 ms |
| 5120 | 64 | 1 | 0.0264 ms | 0.0273 ms |
| 5120 | 64 | 32 | 0.0587 ms | 0.0600 ms |

本轮 48 个配置中，最大 mean compute 为：

```text
hidden=4096, rank=64, batch=32 -> 0.0652 ms
```

结论：

> 即使扩大到 7B/8B proxy hidden size 和 rank=64，Jetson LoRA residual compute 仍是亚 0.1 ms 量级。相对 56 ms overlay RTT，compute 仍不是主要瓶颈。

## 4. Multi-LoRA / Multi-Request Batching

新增 benchmark：

```text
multiLora/experiments/cublas_multi_lora_batch_bench.cu
```

该 benchmark 在一次 decode step 中执行多个 adapter、每个 adapter 多个 requests 的 LoRA residual，用来估计边端 GPU 在 multi-LoRA batching 下的摊销收益。

关键结果：

| hidden | rank | adapters | reqs / adapter | total reqs | mean step | per-request |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 64 | 1 | 1 | 1 | 0.0264 ms | 26.40 us |
| 4096 | 64 | 16 | 8 | 128 | 0.7401 ms | 5.78 us |
| 5120 | 64 | 1 | 1 | 1 | 0.0267 ms | 26.67 us |
| 5120 | 64 | 16 | 8 | 128 | 0.7426 ms | 5.80 us |
| 5120 | 32 | 1 | 1 | 1 | 0.0247 ms | 24.74 us |
| 5120 | 32 | 16 | 8 | 128 | 0.3629 ms | 2.83 us |

分析：

- 单请求/单 adapter 时，kernel 太小，per-request compute 约 25 us。
- 合并到 16 adapters x 8 requests 后，单 step 仍小于 1 ms，但 per-request compute 降到约 5.8 us。
- rank=32 时，128 个请求的 per-request compute 可降到约 2.8 us。
- 这说明“计算不是瓶颈”并不意味着忽略计算，而是说明应该通过 multi-request/multi-LoRA batching 把碎片化小 GEMM 合并，提升边端 GPU 利用效率。

结论：

> Multi-LoRA batching 可以把单请求 LoRA compute 摊薄 4-9 倍，同时总 step latency 仍保持亚毫秒量级。下一步系统应设计 adapter-aware/rank-bucket scheduler，而不是逐请求独立 offload。

## 5. 大 Hidden / 大 Payload 通信 Scaling

### 5.1 batch=1 overlay

5090 -> Jetson overlay，remote layers = 32。

| hidden | dtype | block size | bytes / RPC | mean RTT | estimated remote cost |
|---:|---|---:|---:|---:|---:|
| 2048 | FP16 | 32 | 256 KB | 60.43 ms | 60.43 ms/token |
| 4096 | FP16 | 32 | 512 KB | 63.97 ms | 63.97 ms/token |
| 4096 | INT8 | 32 | 256 KB | 60.61 ms | 60.61 ms/token |
| 5120 | FP16 | 32 | 640 KB | 68.22 ms | 68.22 ms/token |
| 5120 | INT8 | 32 | 320 KB | 60.48 ms | 60.48 ms/token |
| 5120 | FP16 | 1 | 20 KB | 56.33 ms | 1802.53 ms/token |

分析：

- block_size=1 时，仍是 32 次 RTT，约 1.8 s/token。
- block_size=32 后，远程成本压缩为一次 RPC。
- hidden 变大后，FP16 block payload 会让 RTT 从 56 ms 涨到 64-68 ms。
- INT8 可以把 5120 hidden / block32 从 68.22 ms 降到 60.48 ms，说明大 payload 下 compression 不只是质量问题，也是网络延迟问题。

### 5.2 batch=1 localhost lower-bound

5090 localhost，remote layers = 32。

| hidden | dtype | block size | bytes / RPC | mean RTT | estimated remote cost |
|---:|---|---:|---:|---:|---:|
| 2048 | FP16 | 32 | 256 KB | 0.146 ms | 0.146 ms/token |
| 4096 | FP16 | 32 | 512 KB | 0.487 ms | 0.487 ms/token |
| 4096 | INT8 | 32 | 256 KB | 0.148 ms | 0.148 ms/token |
| 5120 | FP16 | 32 | 640 KB | 0.318 ms | 0.318 ms/token |
| 5120 | INT8 | 32 | 320 KB | 0.163 ms | 0.163 ms/token |
| 5120 | FP16 | 1 | 20 KB | 0.039 ms | 1.261 ms/token |

分析：

- 本机低 RTT 下，Python/socket framing 本身不是瓶颈。
- 大 payload 在 localhost 也能看到差异，但仍是亚毫秒级。
- overlay 上的几十到几百 ms 主要来自网络路径和带宽。

### 5.3 batch=8 overlay

batch=8 模拟一次 RPC 中合并多个请求的 activation/delta。remote layers = 32。

| hidden | dtype | block size | bytes / RPC | mean RTT | estimated remote cost |
|---:|---|---:|---:|---:|---:|
| 4096 | FP16 | 32 | 4.0 MB | 376.56 ms | 376.56 ms/token |
| 4096 | INT8 | 32 | 2.0 MB | 185.18 ms | 185.18 ms/token |
| 5120 | FP16 | 8 | 1.25 MB | 124.91 ms | 499.65 ms/token |
| 5120 | INT8 | 8 | 640 KB | 68.27 ms | 273.06 ms/token |
| 5120 | FP16 | 32 | 5.0 MB | 482.25 ms | 482.25 ms/token |
| 5120 | INT8 | 32 | 2.5 MB | 252.18 ms | 252.18 ms/token |

分析：

- batch=8 时，payload 已经成为明显瓶颈。
- 对 5120 hidden / block32，FP16 5 MB RPC 达到 482 ms，INT8 2.5 MB 约 252 ms。
- 这说明 multi-request batching 不能只追求“大 block”。系统需要在 block size、batch size、compression 和 latency budget 之间做联合调度。

结论：

> 单请求时 RTT 是主瓶颈；多请求、大模型、大 block 后，payload/bandwidth 会成为新瓶颈。INT8 compression 和 block-size 控制是 multi-LoRA serving 的必要机制。

## 6. 大 Adapter Cache 压力

Jetson NVMe synthetic adapter cache benchmark：

| adapter size | adapters | CPU cache | hit rate | p50 load | p95 load | max load |
|---:|---:|---:|---:|---:|---:|---:|
| 128 MB | 16 | 2 | 40.0% | 26.90 ms | 32.27 ms | 32.89 ms |
| 256 MB | 8 | 2 | 48.4% | 52.86 ms | 63.73 ms | 64.46 ms |
| 512 MB | 4 | 1 | 40.0% | 105.33 ms | 126.64 ms | 127.47 ms |

分析：

- 大 adapter 冷加载会显著放大 tail latency。
- 512 MB adapter 的 p95 load 已到 126.64 ms，不能进入 decode critical path。
- 这进一步支撑 edge LoRA repository/cache 的必要性，但也说明必须有 prefetch、warm cache、eviction policy。

结论：

> 大 LoRA 场景下，cache-aware scheduling 从优化项变成必要项。系统需要避免 cold adapter load 与 token decode 同步发生。

## 7. 对 Topic 的支撑

当前数据把 topic 从单请求 motivation 推进到 multi-LoRA serving 设计：

1. 大模型下 compute 仍不是瓶颈：hidden=5120/rank=64/batch=32 仍只有约 0.059 ms。
2. 多 LoRA batching 有实际收益：128 个请求合并后，per-request compute 可从约 25 us 降到 3-6 us。
3. block-wise 仍是必要机制：逐层 RPC 在任何 hidden 下都会接近 1.8 s/token。
4. 大 payload 暴露新瓶颈：batch=8 + block32 时，FP16 RPC 可达 4-5 MB，overlay RTT 升到 376-482 ms。
5. INT8 compression 价值更强：在 batch=8/block32 下，INT8 将 5120 hidden 的 RTT 从 482 ms 降到 252 ms。
6. 大 adapter cache tail 明显：512 MB adapter p95 load 约 126 ms，需要 cache-aware scheduling。

可以形成新的系统表述：

> Edge-owned multi-LoRA serving 的瓶颈不是单个 LoRA residual compute，而是远程调用粒度、payload size、并发 batching 和 adapter cache 的联合调度。系统需要用 block-wise execution 降低 RTT 次数，用 multi-LoRA batching 提高边端 GPU 利用率，用 INT8 activation transport 控制 payload，并用 cache-aware scheduler 避免大 adapter cold-load tail。

## 8. Medium/Large 真实 LoRA 质量消融

在完成模型下载后，新增运行了 Qwen2.5 系列 1.5B、3B、7B 的真实 PEFT
adapter 消融。实验仍使用 `none/full/early/middle/late/random` 六种策略，
`keep=8` 表示 partial 策略只保留 8 个 transformer layers 的 LoRA。

新增输入与 manifest：

```text
multiLora/experiments/chinese_text_correction_prompts.jsonl
multiLora/experiments/gsm8k_math_prompts.jsonl
multiLora/experiments/lora_manifest_medium_large_qwen2p5_csc_20260625.json
multiLora/experiments/lora_manifest_3b_7b_qwen2p5_20260625.json
```

新增结果：

```text
multiLora/experiments/medium_large_manifest_results_20260625
multiLora/experiments/medium_large_manifest_results_3b7b_20260625
multiLora/experiments/medium_large_manifest_results_20260625.json
multiLora/experiments/medium_large_manifest_results_3b7b_20260625.json
```

### 8.1 模型与 Adapter

| group | base | adapter | task | note |
|---|---|---|---|---|
| 1.5B | `/root/.cache/modelscope/hub/models/Qwen/Qwen2.5-1.5B-Instruct` | `shibing624/chinese-text-correction-1.5b-lora` | 中文纠错 | rank=8 |
| 3B | `/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-3B-Instruct` | `ybian-umd/Qwen2.5-3B-Instruct-gsm8k-3` | GSM8K-style math | rank=64 |
| 7B | `/root/.cache/modelscope/hub/models/Qwen/Qwen2.5-7B-Instruct` | `shibing624/chinese-text-correction-7b-lora` | 中文纠错 | rank=8 |

3B adapter 的原始 safetensors 中 `embed_tokens/lm_head` 相关权重存在
`torch.Size([0])`，导致 PEFT 加载时报 size mismatch。本轮生成了 sanitized
adapter，删除坏掉的 `embed_tokens/lm_head` LoRA，只保留层内
`q/k/v/o/gate/up/down` 投影 LoRA：

```text
multiLora/experiments/sanitize_peft_adapter.py
/home/hucc/vllm/multiLora/experiments/adapters/qwen2p5_3b_gsm8k_sanitized_lora
```

### 8.2 消融结果

| experiment | strategy | correct / total | hit rate | target count |
|---|---:|---:|---:|---:|
| qwen2p5_1p5b_csc_lora_k8 | none | 8 / 10 | 0.80 | 8 |
| qwen2p5_1p5b_csc_lora_k8 | full | 8 / 10 | 0.80 | 8 |
| qwen2p5_1p5b_csc_lora_k8 | early | 8 / 10 | 0.80 | 8 |
| qwen2p5_1p5b_csc_lora_k8 | middle | 10 / 10 | 1.00 | 10 |
| qwen2p5_1p5b_csc_lora_k8 | late | 8 / 10 | 0.80 | 8 |
| qwen2p5_1p5b_csc_lora_k8 | random | 9 / 10 | 0.90 | 9 |
| qwen2p5_3b_gsm8k_lora_k8 | none | 4 / 10 | 0.40 | 4 |
| qwen2p5_3b_gsm8k_lora_k8 | full | 5 / 10 | 0.50 | 5 |
| qwen2p5_3b_gsm8k_lora_k8 | early | 5 / 10 | 0.50 | 5 |
| qwen2p5_3b_gsm8k_lora_k8 | middle | 3 / 10 | 0.30 | 3 |
| qwen2p5_3b_gsm8k_lora_k8 | late | 5 / 10 | 0.50 | 5 |
| qwen2p5_3b_gsm8k_lora_k8 | random | 5 / 10 | 0.50 | 5 |
| qwen2p5_7b_csc_lora_k8 | none | 10 / 10 | 1.00 | 10 |
| qwen2p5_7b_csc_lora_k8 | full | 10 / 10 | 1.00 | 10 |
| qwen2p5_7b_csc_lora_k8 | early | 10 / 10 | 1.00 | 10 |
| qwen2p5_7b_csc_lora_k8 | middle | 9 / 10 | 0.90 | 9 |
| qwen2p5_7b_csc_lora_k8 | late | 10 / 10 | 1.00 | 10 |
| qwen2p5_7b_csc_lora_k8 | random | 10 / 10 | 1.00 | 10 |

观察：

1. 1.5B 与 7B 中文纠错 prompts 偏容易，base 已经达到 0.80 和 1.00，
   因此 full LoRA 没有显著增益。这说明当前中文纠错 prompt set 更适合作 smoke，
   不足以支撑强模型上的质量退化曲线。
2. 3B GSM8K LoRA 更能体现 adapter 影响：`none` 为 0.40，`full` 提升到
   0.50。保留 early/late/random 8 层可以达到 full 的 0.50，而 middle 只有
   0.30，说明 LoRA 层位置会影响质量。
3. 真实 medium/large 结果没有否定“可只保留部分 LoRA 层”的方向，但也暴露了
   当前自动判分样本太少、任务难度不均、adapter 质量和保存格式会影响结论。
4. 7B base 在这 10 个中文纠错样本上已经满分，后续需要更难的纠错集或其它任务
   adapter 才能观察 LoRA 对强 base 的实际贡献。

### 8.3 对 Topic 的新增支撑

这一轮补齐了之前缺失的真实 medium/large LoRA 证据：

- compute 侧：大 hidden/rank 的 LoRA residual 仍然是亚毫秒级。
- communication 侧：远程 block granularity 与 activation payload 主导 latency。
- quality 侧：3B rank=64 adapter 表明 partial layer placement 会改变任务质量，
  不能只根据计算量决定 offload/保留策略。

因此系统设计应加入 quality-aware placement：在满足 latency budget 的同时，
优先保留对目标 adapter 质量更敏感的层段。

## 9. 暴露的新问题

1. 不能无限增大 block/batch：batch=8/block32 的 payload 已经让 overlay RTT 到 185-482 ms。
2. INT8 是必要但不充分：它能减半 payload，但大 batch 下仍可能超过 100 ms latency budget。
3. 当前 multi-LoRA compute benchmark 仍是顺序 cuBLAS GEMM；后续可尝试 grouped GEMM 或 custom fused kernel。
4. 真实 quality 已扩展到 1.5B/3B/7B，但 prompt set 规模仍小，1.5B/7B 中文纠错
   存在天花板效应，需要更难样本或正式 benchmark。
5. 3B adapter 暴露了 PEFT checkpoint 兼容问题，系统实验需要对 adapter
   snapshot 做加载前校验。
6. 还没有 persistent remote worker，因此目前仍是 microbenchmark，而不是完整 serving system。

为避免后续重复搭建流程，本轮已补 manifest runner：

```text
multiLora/experiments/run_lora_manifest_suite.py
multiLora/experiments/lora_manifest_medium_large_template.json
```

并用已有 Qwen3-0.6B Meow-LoRA 做了 smoke 验证：

```text
multiLora/experiments/lora_manifest_smoke_qwen3_0p6b.json
multiLora/experiments/manifest_smoke_results_20260625
```

smoke 结果：

| strategy | correct / total | hit rate | target count |
|---|---:|---:|---:|
| none | 0 / 3 | 0.000 | 0 |
| full | 3 / 3 | 1.000 | 15 |
| early8 | 0 / 3 | 0.000 | 0 |
| middle8 | 2 / 3 | 0.667 | 10 |
| late8 | 3 / 3 | 1.000 | 25 |
| random8 | 3 / 3 | 1.000 | 15 |

该 smoke 不是 medium/large 质量实验的替代品，只证明 manifest runner 可以正确驱动真实 PEFT adapter 的 no/full/early/middle/late/random ablation。后续只需要把 manifest 中的 `model`、`adapter`、`prompts` 和 `target` 换成 1.5B/3B/7B 真实任务路径即可继续运行。

## 10. 下一步目标

建议下一阶段按优先级推进：

1. 实现 persistent Jetson worker：
   - 常驻 TCP/gRPC server。
   - 预初始化 CUDA/cuBLAS。
   - 支持一个 request frame 中包含多个 adapter、多个 requests、多个 layer block。

2. 实现 scheduler prototype：
   - 按 adapter id、rank、hidden size 分桶。
   - 根据 latency budget 选择 block size 和 batch size。
   - 根据 payload budget 选择 FP16/INT8。

3. 扩大真实 quality benchmark：
   - 中文纠错换成更难样本或正式 CSC benchmark，避免 7B base 满分。
   - 3B/7B 各补至少 50-100 条 prompts。
   - 增加 top-k、per-layer leave-one-out 或二分搜索，找质量敏感层。
   - 对 adapter snapshot 做自动 shape 校验，发现零尺寸或不匹配权重时提前报告。

4. 画 paper-ready 图：
   - compute scaling vs RTT。
   - block size vs overlay latency。
   - batch size/payload vs latency。
   - multi-LoRA batching per-request compute。
   - adapter size vs cache p95。

5. 如有网络条件，补 1GbE/10GbE LAN baseline：
   - localhost 是下界。
   - overlay 是 WAN-style negative case。
   - LAN baseline 能补足现实部署中间点。
