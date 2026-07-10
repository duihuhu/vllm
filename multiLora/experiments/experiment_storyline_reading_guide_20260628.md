# Edge-owned Multi-LoRA 实验主线速读

日期：2026-06-28

这份文档是 `experiment_storyline_step_by_step_20260626.md` 的精简阅读版，只回答四件事：

1. 最初想解决什么问题。
2. 每一步为什么要测。
3. 具体怎么测。
4. 当前结果支持了什么结论，以及还不能过度 claim 什么。

## 0. 最初目标

目标不是单纯加速 LoRA GEMM，而是研究一个 edge-owned LoRA serving 场景：

> base model 跑在云端强 GPU，例如 5090；LoRA adapter 属于边端用户或组织，希望留在 Jetson。系统要在 latency、quality、privacy、cache 和 resource 之间做联合调度。

最终性能目标也不是说 Jetson 比 5090 更快，而是：

> 通过 partial placement、mixed precision wire、adapter cache、multi-request batching 和 scheduler，逼近 all-cloud hot-cache 的性能；当 all-cloud 在多 adapter、多租户、cache 受限和 hot/cold switching 下需要频繁 load/evict adapter 时，our hybrid edge-owned LoRA 可以超过 cache-limited all-cloud，同时保留 adapter 不上云的隐私和部署优势。

所以后续所有性能对比都要保留两个 cloud baseline：`all-cloud unlimited hot cache` 是理想上界，`all-cloud cache-limited LRU` 才是多 adapter 弱点场景。

所以 topic 的核心问题是：

| 问题 | 要回答什么 |
|---|---|
| 远程粒度 | LoRA 每层远程调用是否可行，还是必须合成 block |
| 精度传输 | FP16、INT8、INT4 是固定选择，还是动态选择 |
| 质量放置 | 哪些 LoRA layer/block 对质量更重要 |
| 边端计算 | Jetson 算 LoRA residual 是否是瓶颈 |
| cache/batching | 多 adapter、多请求时如何提高利用率并控制 tail |
| baseline | 为什么不直接 all-cloud 或 all-edge |
| runtime | trace replay 之外，如何接入真实 vLLM decode loop |

当前机器：

| 机器 | 角色 |
|---|---|
| 5090 | cloud/base side，跑 base model 和发 activation trace |
| Jetson 64GB | edge/LoRA side，持有 adapter，执行 remote LoRA residual |

注意：因为 Jetson 是 64GB，不能直接说“放不下 7B”。最终 baseline 必须补 `all_edge_full_model`。
目前已经补了 1.5B、3B 和 7B all-edge/full-LoRA 对照：Qwen2.5-1.5B + CSC
LoRA 在 Jetson 64GB 上峰值 reserved 约 3.12 GiB；Qwen2.5-3B + GSM8K
LoRA 约 6.59 GiB；Qwen2.5-7B + CSC LoRA 约 14.51 GiB。去掉 warmup 后，
Jetson 1.5B/3B/7B full LoRA steady TPOT 分别约 128.56/159.11/130.25 ms；
同一 `Transformers + PEFT` 脚本在 5090 上分别约 50.61/65.58/52.30 ms。
结论是：1.5B/3B/7B 不是容量问题，而是 Jetson 本地 full-model
decode/throughput 明显弱于 5090。7B 在 Jetson FP16 Transformers 路径下的
输出文本异常，但切到 BF16 后同 prompt 输出恢复正常；因此 7B 质量可信
all-edge baseline 应使用 BF16 或 vLLM 路径。batch、concurrency、KV cache 和
功耗还需要继续补。

新增 `cloud_weakness_vs_ours_scheduler_sim.py` 做了这个最终目标的 trace-level proxy：adapter 数量 10/50/100，Zipf hot/cold switching，arrival rate 2/4/8/16 req/s，cloud cache 8 slots，edge cache 128 slots。保守看 cloud workers=4 时，optimized target 在 cloud miss 100 ms 下 p95 TTFT 比 cache-limited cloud 低 28.55 ms，12/12 场景 p95 更好，但 SLO 只赢 3/12；在 cloud miss 500 ms 下 p95 低 428.55 ms，p95 和 SLO 都是 12/12 更好。current measured 在 cloud miss 100 ms 下仍比 cache-limited cloud 慢 62.66 ms，说明当前原型还必须继续优化 fused codec、persistent worker、grouped/fused encode 和 request-rate serving path。

## 1. 第一步：逐层 remote LoRA 是否可行

**问题。** 如果每个 transformer layer 都向 Jetson 调一次 LoRA residual，一次 token decode 会产生几十次 RPC。这是否直接不可用？

**测试。** 5090 作为 base side，Jetson 作为 LoRA side，对比逐层 remote 和 block remote。hidden 覆盖 2048 到 5120。

**结果。**

| 设置 | 结果 |
|---|---:|
| 单次 overlay RPC | 约 56-57 ms |
| hidden=5120，32 层逐层 remote | 约 1802.53 ms/token |
| Qwen3 proxy，28 层逐层 remote | 约 1571.52 ms/token |

**结论。** 逐层 remote LoRA 不可行。瓶颈不是 LoRA GEMM，而是 RTT 被乘了几十次。

## 2. 第二步：block-wise remote 能不能救回来

**问题。** 如果把多个 LoRA layer 合成一次 remote block，是否能把延迟拉回一次 RTT 量级？

**测试。** 对比 block=1 和 block=all；persistent worker 中做 block size sweep。

**结果。**

| 设置 | 结果 |
|---|---:|
| hidden=5120，block=1 | 约 1802.53 ms/token |
| hidden=5120，block=32 | 约 68.22 ms/token |
| Qwen3 proxy，block=28 | 约 58.41 ms/token |

**结论。** block-wise execution 是必要条件。它把系统从完全不可用拉回一次 overlay RTT 量级。

## 3. 第三步：Jetson 算 LoRA residual 是不是瓶颈

**问题。** 如果 Jetson 自己算 LoRA residual 很慢，remote LoRA 就没有意义。

**测试。** 在 Jetson 上做 cuBLAS LoRA microbenchmark，扫 hidden、rank、batch 和 multi-LoRA batching。

**结果。**

| 测试 | 结果 |
|---|---:|
| 单个 LoRA residual | 微秒到亚毫秒级 |
| 16 adapters x 8 requests | 约 2.83 us/request |

**结论。** Jetson LoRA GEMM 不是第一瓶颈。后续优化重点应该是 RTT、payload、codec、cache、batching 和 scheduler。

## 4. 第四步：FP16、INT8、INT4 不能固定选一个

**问题。** 低比特能减少 payload，但可能损失质量。应该固定 INT8/INT4，还是动态选择？

**测试。**

1. 做 activation/delta compression profile。
2. 用 Qwen2.5-3B-Instruct + GSM8K LoRA 跑 50 prompts。
3. 比较 none、FP16、INT8、INT4、random mixed 和 sensitivity-aware mixed。

**结果。**

| policy | GSM8K-50 correct |
|---|---:|
| none | 16/50 |
| FP16 | 18/50 |
| INT8 | 18/50 |
| INT4 | 16/50 |
| random mixed | 17/50 |
| sensitivity balanced | 19/50 |

compression 侧：Qwen2.5-3B GSM8K 中 INT8 delta error mean 约 0.0119，INT4 约 0.2776。

随后把同一套 manifest runner 扩展到 200 条 deterministic generated GSM8K-style arithmetic prompts（不是官方 GSM8K）：

| policy | correct | vs FP16 |
|---|---:|---:|
| none | 57/200 | -1 |
| FP16 | 58/200 | 0 |
| INT8 | 57/200 | -1 |
| INT4 | 51/200 | -7 |
| random mixed | 61/200 | +3 |
| sensitivity strict | 58/200 | 0 |
| sensitivity balanced | 59/200 | +1 |
| sensitivity aggressive | 60/200 | +2 |

source: `quality_expansion_qwen2p5_3b_gsm8k_200_compact_20260628.json`

**结论。** INT8 仍接近 FP16；全局 INT4 在 200 条样本上损失更明显；mixed precision 在该生成题集上可以保留或略超过 FP16 hit count，但 random mixed 偶然性也提醒我们不能只看单次得分。更稳的 claim 是：precision 需要由 quality sensitivity、backend cost 和 network profile 联合决定，下一步需要官方/更难 benchmark 来校准 placement。

## 5. 第五步：为什么 naive INT4 反而慢

**问题。** localhost 下 INT4 明显比 INT8 慢，这和“低比特 payload 更小”的直觉冲突。

**测试。** 对比 NumPy unpack/dequant 和 CUDA fused backend。

**结果。**

| 项目 | 结果 |
|---|---:|
| batch=8 INT4 decode，NumPy | 约 3.152 ms |
| batch=8 INT4 decode，CUDA | 约 0.0104 ms |
| batch=8 INT4 full residual，CUDA fused xA + cuBLAS B | 约 0.0583 ms |
| 相比 NumPy worker | 约 103.6x 加速 |
| provider-side INT4 encode，Python vs CUDA | rows7_hidden6144：Python mean 17.95 ms / p95 50.05 ms；CUDA fixed-scale encode+d2h mean 0.0093 ms |
| opt-in torch_cuda provider codec | loopback FP16/INT8/INT4 pass；真实 Jetson qkv INT4 provider smoke pass；真实 vLLM forward layer0 qkv INT4 pass，provider calls=4；scheduler-owned layer0 四模块 mixed wire + torch_cuda 组合 pass，provider calls=16 |

**结论。** INT4 慢不是 INT4 本身的问题，而是 CPU/NumPy unpack/decode 太慢。低比特要在 CUDA/C++ fused kernel 里直接消费，避免先完整解码成 FP16 再算。当前 `torch_cuda` 是一个可插拔原型，已经能和真实 vLLM scheduler-owned mixed-wire forward 同时工作，但还不是最终 C++/CUDA extension。

## 6. 第六步：CUDA backend 能否带来端到端收益

**问题。** microbenchmark 快，不代表真实 5090 到 Jetson TCP 路径也快。

**测试。** 把 CUDA fused path 接到 Jetson persistent TCP worker，用 5090 client 做 trace replay。

**结果。**

| policy | NumPy compute | CUDA compute | NumPy RTT | CUDA RTT |
|---|---:|---:|---:|---:|
| fixed INT8 | 5.38 ms | 0.65 ms | 72.59 ms | 66.74 ms |
| fixed INT4 | 7.93 ms | 0.60 ms | 72.19 ms | 64.44 ms |
| dynamic | 6.51 ms | 0.63 ms | 74.95 ms | 65.29 ms |

**结论。** CUDA backend 的 compute/codec 收益能转化为端到端 RTT 收益。但 compute 优化后，主要瓶颈又回到网络、payload、cache 和 scheduler。

## 7. 第七步：mixed precision 为什么会增加 RTT

**问题。** mixed precision 减少 bytes，但 naive segment 执行会把不同 dtype 分段处理，增加 kernel launch、pack/encode、GEMM 和同步开销。

**测试。**

1. 修复 mixed payload dtype id bug。
2. 对比 naive per-segment mixed execution 和 grouped xA + single cuBLAS B。

**结果。**

| batch | naive mean RTT | grouped mean RTT | naive p95 | grouped p95 |
|---:|---:|---:|---:|---:|
| 8 | 185.03 ms | 71.45 ms | 288.52 ms | 115.90 ms |
| 16 | 143.50 ms | 101.01 ms | 185.96 ms | 131.26 ms |

**结论。** precision policy 只是策略的一半；backend implementation 同样关键。mixed precision 必须配合 grouped/fused execution。

## 8. 第八步：direct encode 优化效果

**问题。** grouped xA + single B 后，delta 仍按 segment 分别 pack/encode。能否减少 encode overhead？

**测试。** 在稳定网络窗口中比较 grouped-current encode 和 direct-body encode。该窗口 ping 平均 56.15 ms，mdev 0.50 ms。

**结果。**

| batch | grouped mean RTT | direct mean RTT | grouped p95 | direct p95 |
|---:|---:|---:|---:|---:|
| 8 | 112.20 ms | 71.02 ms | 119.27 ms | 65.30 ms |
| 16 | 151.96 ms | 166.31 ms | 176.65 ms | 231.95 ms |

**结论。** direct encode 降低了 server-side encode，batch=8 端到端也受益；但 batch=16 tail 变差，说明高 batch 下还受 payload、串行 worker、网络 tail 或 batching 策略影响。

## 9. 第九步：per-block mixed wire 从 proxy 变成真实 wire

**问题。** 之前 mixed precision 有一部分还是 proxy，需要证明真实 wire payload 能按 layer/block dtype plan 被 worker 消费。

**测试。**

1. 从真实 activation profile 生成 block4/block8 mixed plan。
2. client 发送 `mixed_plan` payload。
3. Jetson CUDA worker 消费 mixed segments。

**结果。**

| plan | segments | dtype mix | bytes factor | mean RTT | p95 RTT |
|---|---:|---|---:|---:|---:|
| block4 | 9 | fp16=4, int8=5 | 0.722 | 151.03 ms | 187.22 ms |
| block8 | 5 | fp16=3, int8=2 | 0.778 | 163.66 ms | 229.95 ms |

**结论。** per-block mixed wire 已经不只是 row-level proxy。block4 segment 更多，但 payload 更小，本轮 RTT/tail 更好。

## 10. 第十步：LoRA 哪些层更重要

**问题。** 如果要 partial LoRA 或 mixed precision，就必须知道哪些 layer/block 对质量更重要。

**测试。** 对真实 LoRA 做 none、full、early、middle、late、random ablation，覆盖 Qwen3 animal LoRA、Qwen2.5-1.5B CSC、Qwen2.5-3B GSM8K、Qwen2.5-7B CSC。

**结果。**

| 任务 | 结果 |
|---|---|
| 1.5B 中文纠错 | base/full 8/10，middle8 10/10 |
| 3B GSM8K-10 | base 4/10，full 5/10，middle 3/10 |
| 3B GSM8K-50 | none 16/50，full 18/50，middle 15/50，random 18/50 |
| random-k8 多 seed | 16-18/50，mean 17.4/50 |
| 7B 中文纠错 | base already 10/10，有 ceiling effect |

**结论。** 层重要性存在，而且和任务相关；不能用固定 early/middle/late 规则概括，必须 profiling。

## 11. 第十一步：真实 adapter weights 是否改变结论

**问题。** 之前 CUDA worker 多数使用 synthetic LoRA weights。真实 PEFT adapter 接入后，compute/RTT 是否变化？

**测试。**

1. 从 Qwen2.5-3B GSM8K LoRA safetensors 导出真实 A/B fp16 权重。
2. Jetson persistent CUDA worker 加载真实 q_proj/o_proj。
3. 扩展 protocol 支持非方阵 module，例如 down_proj 11008 -> 2048。
4. 跑 layer0 七个真实 module 的 200-request manifest sequencing suite。

**结果。**

| 测试 | 结果 |
|---|---:|
| real q_proj mean RTT | 57.54 ms |
| synthetic same-shape q_proj mean RTT | 57.60 ms |
| real down_proj mean RTT | 59.81 ms |
| layer0 七 module 独立 RPC mean RTT 合计 | 约 410.86 ms |
| layer0 七 module server compute 合计 | 约 4.30 ms |

真实 module cost 聚合后：

| dtype | layer separate RPC | layer aggregated RPC | aggregation gain |
|---|---:|---:|---:|
| FP16 | 429.38 ms | 87.38 ms | 4.91x |
| INT8 | 416.34 ms | 74.34 ms | 5.60x |
| INT4 projected | 409.82 ms | 67.82 ms | 6.04x |

**结论。** 真实权重没有推翻 CUDA backend 结论；same-shape synthetic 和 real weight 性能基本一致。但真实 adapter 的 module shape 差异很重要，scheduler 不能把所有 module 都当成 hidden -> hidden。

## 12. 第十二步：真实 block cost 接入 scheduler 后发生什么

**问题。** 如果用真实 module-shape cost，而不是理想 proxy，完整 adapter remote block 是否还能满足 SLO？

**测试。** 用 layer0 七 module suite 生成 layer/block cost model，再接入 trace-level scheduler。

**结果。**

| policy | mean TTFT | p95 TTFT | SLO hit | quality retention |
|---|---:|---:|---:|---:|
| full INT8 b36 | 998.65 ms | 1659.70 ms | 0.0% | 1.000 |
| full INT4 b36 | 558.34 ms | 775.69 ms | 0.0% | 0.889 |
| partial INT8 k8 b12 | 240.99 ms | 348.49 ms | 0.0% | 1.000 |
| dynamic SLO-quality | 184.95 ms | 286.56 ms | 0.0% | 0.889 |

**结论。** 这是一个重要的 negative result：完整 36-layer adapter 全 remote 在当前 overlay 下太重。下一步不能只做 full-adapter block remote，必须结合 partial placement、quality sensitivity、precision、cache 和 batching。

## 13. 第十三步：cache 和 batching 为什么必须进入系统

**问题。** edge-owned LoRA 意味着很多 adapter。如果每次冷加载，tail 会很差；如果单请求执行，小 GEMM 又无法充分利用 Jetson。

**测试。**

1. Jetson 上构造不同大小 adapter payload，测 cold load。
2. 用 Zipf popularity 和 Poisson arrivals 做 workload cache simulation。
3. 做 cuBLAS multi-LoRA batching microbenchmark。

**结果。**

| 测试 | 结果 |
|---|---:|
| 512MB adapter cold load p95 | 约 126.64 ms |
| no-cache TTFT SLO attainment | 0% |
| 16 adapters x 8 requests | 约 2.83 us/request |

**结论。** cache state 必须进入 scheduler，cold load 不能发生在 decode critical path；多请求/多 adapter batching 是提高边端 GPU 利用率的必要手段。

## 14. 第十四步：从 trace replay 走向 vLLM runtime

**问题。** trace replay 能证明方向，但最终要接真实 vLLM decode loop。

**测试。**

1. 实现 runtime-style scheduler prototype，逐请求维护 cache、worker queue 和 policy candidates。
2. 实现 vLLM decode-loop integration probe，映射到 `SchedulerOutput`、`InputBatch.make_lora_inputs()` 和 LoRA layer hook。
3. 在 vLLM core 中加入 optional metadata plumbing 和 provider hook。
4. 实现 socket-backed provider loopback，验证外部 residual 可以加回 output。
5. 将 provider 指向真实 Jetson CUDA worker，分别跑 synthetic 小矩阵和真实 q_proj adapter weight smoke。
6. 新增 metadata-driven provider resolver：scheduler metadata 明确带 `edge_lora_provider` 或 `edge_worker_host/port/rank` 时，Punica wrapper 可以自动创建或复用 socket provider。
7. 新增 layer/module targeting：只有 metadata 命中的 LoRA layer/module 才触发 remote residual，避免 provider 一启用就所有 LoRA linear 都走 RPC。
8. 新增 runtime metadata materializer：把 scheduler 的 `active_layers/block_layers/chosen_placement/chosen_precision` 展开成 hook 可消费的 `layers/module_names/layer_names/edge_lora_provider`。

**结果。**

| 项目 | 结果 |
|---|---|
| runtime prototype | mean TTFT 184.95 ms，chosen policy 为 partial_int4_k8_b12 |
| decode-loop probe | 4 个 decode steps，19 个 scheduled request events，4 组 remote block calls |
| metadata plumbing verifier | 本地/5090 通过 |
| runtime metadata pytest | 5090 CPU platform shim 下 8 个相关 pytest 通过：`GPUModelRunner._update_states` 将 scheduler edge metadata 写入 `InputBatch`，`set_active_loras()` 将 metadata 送入 `LoRAMapping`，`PunicaWrapperBase._update_base_metadata()` 保存 metadata 并解析 provider，LoRA hook target/no-op/add/skipping 行为正确 |
| socket provider loopback | residual shape 2 x 4，hooked output sum 24.0 |
| Jetson CUDA provider smoke | synthetic 3 -> 4，rank=2，status pass |
| Jetson real q_proj provider smoke | 2048 -> 2048，rank=64，backend=`cuda_real_weight_fused_xa_cublas_b`，status pass |
| metadata-driven resolver verify | 创建、复用、切换关闭旧 provider、多 endpoint 拒绝，全部 pass |
| layer/module filter verify | `module_names`、完整 `layer_names`、`layer_ids`、`layer_start/layer_end`、`module_suffixes`、`apply_all_layers` 语义全部 pass |
| runtime metadata materializer verify | `partial_int4_k8_b12` 展开为 28-35 层 x 7 modules，inactive layer 不匹配，balanced k8 展开为 early4+late4，status pass |
| decode-loop probe materialized metadata | 19 个 request events，每个 materialized 56 个 layer/module targets，policy 均为 `partial_int4_k8_b12` |
| targeted metadata-driven Jetson q_proj smoke | metadata 指定 `module_names=["q_proj"]`，解析 provider 后连 Jetson 真实 q_proj，backend=`cuda_real_weight_fused_xa_cublas_b`，status pass |
| runtime bridge Jetson real q_proj verify | scheduler decision materialize 后得到 `layer_names=["model.layers.0.self_attn.q_proj"]` 和 `edge_lora_provider`，再解析 provider 连接 Jetson 真实 q_proj worker，backend=`cuda_real_weight_fused_xa_cublas_b`，elapsed 119.67 ms，status pass |
| runtime-path Jetson real q_proj verify | 真实 `InputBatch` 保存 metadata，`set_active_loras()` 生成 `LoRAMapping`，Punica base 解析 provider，LoRA hook 调 Jetson 真实 q_proj，backend=`cuda_real_weight_fused_xa_cublas_b`，elapsed 117.45 ms，status pass |
| 5090 vLLM runtime import | `vllm._C` import pass；runtime metadata pytest 8 passed |
| 5090 real vLLM forward smoke | Qwen3-0.6B 真实 V1 engine forward pass；禁用 FlashInfer sampler 后生成成功，elapsed 146.62s |
| 5090 real vLLM LoRA forward smoke | Qwen3-0.6B + Meow LoRA，`enable_lora=True`，PunicaWrapperGPU 路径启动，LoRA Triton expand/shrink kernels JIT，generate pass，elapsed 32.81s |
| real vLLM V2 LoRA forward metadata hook | Qwen3-0.6B + Meow LoRA 真实 forward 中注入 scheduler metadata，Punica/LoRA hook 触发 fake zero residual provider；provider calls=112，`qkv_proj` calls=112，status pass |
| Qwen3 fused-qkv real-weight export | Meow LoRA layer0 `q_proj/k_proj/v_proj` 合成为 runtime `qkv_proj` block-diagonal LoRA，A/B=`[1024,24]`/`[4096,24]`，scaling=2.0 |
| Jetson fused-qkv provider smoke | Jetson CUDA worker 加载 Qwen3 Meow layer0 fused-qkv 真实权重，返回 residual `[7,4096]`，backend=`cuda_real_weight_fused_xa_cublas_b` |
| real vLLM V2 LoRA forward -> Jetson fused qkv | 真实 forward 只 target `model.layers.0.self_attn.qkv_proj`，provider calls=4，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，输出 `A. Meow`，status pass |
| layer-routed edge provider | metadata 可用 `edge_lora_providers` 按完整 layer name 路由到不同 worker，相关 pytest 7 pass |
| real vLLM V2 LoRA forward -> two Jetson qkv workers | 真实 forward 同时 target layer0/1 `qkv_proj`，分别路由到 9160/9161，两层各 4 calls，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` |
| worker-layout single module export | Qwen3 Meow layer0 `o_proj` 导出为 worker layout A/B=`[2048,8]`/`[1024,8]`，scaling=2.0 |
| real vLLM V2 LoRA forward -> Jetson qkv+o_proj | 真实 forward 同时 target layer0 `qkv_proj/o_proj`，分别路由到 9170/9171，两 module 各 4 calls，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` |
| real vLLM V2 LoRA forward -> Jetson layer0 full runtime modules | 真实 forward 同时 target layer0 `qkv_proj/o_proj/gate_up_proj/down_proj`，分别路由到 9180/9181/9182/9183，四个 module 各 4 calls，总 16 calls，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` |
| scheduler-materialized real vLLM forward -> Jetson layer0 full runtime modules | scheduler decision 先由 materializer 展开成四个 `layer_names` 和 module-specific `edge_lora_providers`，再注入真实 V2 `SchedulerOutput`；真实 forward 仍为四个 module 各 4 calls，总 16 calls |
| scheduler-owned metadata hook real vLLM forward -> Jetson layer0 full runtime modules | policy 从 `SamplingParams.extra_args` 进入 `Request`，由 `Scheduler.schedule()` 物化成 `SchedulerOutput.edge_lora_execution_metadata`；真实 forward 不再 monkeypatch `execute_model()` 注入 metadata，仍为四个 module 各 4 calls，总 16 calls |
| auto scheduler candidate real vLLM forward -> Jetson layer0 full runtime modules | policy envelope 携带 `auto_candidates`；scheduler 在 latency budget 240ms 和 min quality 0.9 下选择 `layer0_full_runtime_balanced_int8`，真实 forward 观测到 `auto_policy_selected` 和 `chosen_precision=int8`，四个 module 各 4 calls，总 16 calls |
| chosen precision -> real provider wire dtype | provider 从 matched metadata 读取 `chosen_precision`；loopback 验证 FP16/INT8/INT4 对应 dtype_id 0/1/2，真实 auto forward 验证 selected INT8 对应 `request_wire_dtype=int8`、`request_dtype_id=1` |
| real vLLM per-layer mixed wire | 同一个 request 里 layer0 `qkv_proj` 使用 INT8/dtype_id=1，layer1 `qkv_proj` 使用 INT4/dtype_id=2；两个 Jetson workers 加载真实 fused-qkv 权重，各 4 calls |
| scheduler-owned real vLLM per-layer mixed wire | 同一个 request 的 `wire_dtypes_by_layer` 从 `SamplingParams.extra_args` 进入 `Request`，由 `Scheduler.schedule()` 物化；无 `execute_model()` metadata monkeypatch；layer0 `qkv_proj` 使用 INT8/dtype_id=1，layer1 `qkv_proj` 使用 INT4/dtype_id=2，provider calls=8 |
| scheduler-owned layer0 multi-module mixed wire | `wire_dtypes_by_module` 由 scheduler policy 展开到 layer0 `qkv/o/gate_up/down`；qkv/gate_up 为 INT8，o_proj 为 INT4，down_proj 为 FP16；四个真实权重 Jetson workers 各 4 calls，总 16 calls |
| scheduler-owned layer0 multi-module mixed wire + torch_cuda codec | 同一个 scheduler policy 同时指定四个 module 的 mixed wire 和 provider `codec_backend=torch_cuda`；qkv/gate_up 为 INT8，o_proj 为 INT4，down_proj 为 FP16；四个真实权重 Jetson workers 各 4 calls，总 16 calls，provider meta 均记录 torch_cuda activation/delta codec |
| scheduler-owned multi-request mixed wire + torch_cuda codec | 3 个 prompts 共享同一 scheduler policy；vLLM 将请求 batch 到每步 hidden-state 调用，provider calls=16 而不是 48；首步 qkv activation bytes 23556，后续 decode step 为 3076 |

**结论。** 现在已经明确并部分打通了 vLLM 接入边界：scheduler decision 可以进入 `SchedulerOutput`，再进入 `InputBatch`、`LoRAMapping`、Punica wrapper；runtime materializer 可以把 block policy 展开成具体 layer/module targets，并能生成 module-specific `edge_lora_providers`；metadata 中的 edge endpoint/rank 可以解析成 socket provider；最后在 LoRA linear residual hook 处加回 remote residual。新增 pytest/verify 证据覆盖了 `EngineCoreRequest`/`Request` policy preservation、`Scheduler.schedule()` materialization、`GPUModelRunner._update_states` 到 `InputBatch` 的真实方法调用、`set_active_loras()` 到 `LoRAMapping` 的 metadata 传递、Punica base metadata/provider resolver、materializer routed providers，以及 LoRA hook 的 no-op、add residual、target skip 行为。5090 环境已从缺 `vllm._C` 推进到 `vllm._C` 可 import，并进一步跑通真实 base forward、本地 LoRA forward、真实 V2 LoRA forward fake-provider hook、真实 V2 LoRA forward 调 Jetson CUDA worker 的 layer0 fused-qkv 闭环、layer0/1 多 worker routed fused-qkv 闭环、layer0 qkv+o_proj 多 module 闭环、layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 全 runtime module 闭环、scheduler-materialized layer0 全 runtime module 闭环、scheduler-owned metadata hook 的 layer0 全 runtime module 闭环、auto candidate 选择进入真实 forward 的闭环、`chosen_precision` 驱动真实 provider wire dtype 的闭环，同一 request 内由 scheduler-owned metadata 驱动 per-layer INT8/INT4 mixed wire 的闭环，同层多 runtime module INT8/INT4/FP16 mixed wire 的闭环，mixed wire 与 `torch_cuda` provider codec 组合工作的闭环，以及多请求 batched forward 中 scheduler policy 仍能稳定生效的闭环。多请求结果说明，vLLM 会把 prompts batch 成每步 hidden-state 调用，所以提高利用率应重点看 batched rows、payload、worker 并发和 request-rate tail，而不是把请求数误解成 RPC 数线性放大。

**限制。** 这还不是完整 vLLM runtime integration。当前已经从 loopback 推进到真实 Jetson CUDA worker smoke，并且 vLLM-like runtime path 能用真实 `InputBatch`、`set_active_loras()`、`LoRAMapping`、Punica base 和 LoRA hook 调用真实 q_proj adapter weight 返回 residual；真实 vLLM V2 LoRA forward 也已能用 scheduler-owned metadata 和 auto candidate selection 触发 Jetson CUDA worker，并能让 `chosen_precision=int8` 控制 provider 发出 INT8 wire；scheduler-owned per-layer/per-module mixed wire 已在 layer0/1 qkv 和 layer0 四 module 上通过，且 layer0 四 module mixed wire 已经和 opt-in `torch_cuda` provider codec 组合验证，多请求 batched forward 也已跑通。但为了绕开 5090 SM12/CUDA12.8 下 FlashInfer sampler 兼容问题，仍使用了 `VLLM_USE_FLASHINFER_SAMPLER=0`，并用 in-process mode + monkeypatch 跳过无关 MiniMax/torchvision warmup。更重要的是，真实 forward 目前只验证了 layer0 的完整 runtime LoRA modules 和 layer0/1 qkv mixed wire；auto 候选仍来自离线实验/外部策略，provider-side codec 还不是 C++/CUDA extension；当前 Jetson worker 是 smoke 友好的单连接原型，还没有 persistent multi-connection serving、全层 remote LoRA、provider 分组复用、cache/batch/network-aware 在线决策。

## 15. 当前主线结论

到现在为止，实验支持的主线是：

> Edge-owned Multi-LoRA serving 的主要挑战不是 LoRA residual compute，而是 cloud-edge remote execution 中 communication granularity、low-bit wire codec、quality-sensitive placement、adapter cache、multi-LoRA batching 和 runtime scheduler 的联合优化。

最终目标应表述为：接近 all-cloud hot-cache 上界，并在多 adapter/cache-limited 的 cloud 弱点场景中，通过 edge-owned adapter cache、partial/mixed/cache/batch scheduler 超过 cache-limited all-cloud。

可以较稳 claim：

1. 逐层 remote LoRA 不可行，block-wise 是必要条件。
2. Jetson 可以承担 LoRA residual compute，单个 LoRA GEMM 不是主要瓶颈。
3. FP16/INT8/INT4 是 latency-quality-payload tradeoff，不能固定单一 precision。
4. naive INT4 慢主要是 CPU/NumPy unpack/decode 问题，低比特需要 CUDA/C++ fused codec + compute。
5. mixed precision 必须和 grouped/fused backend 一起设计，否则 segment overhead 会吃掉收益。
6. 真实 adapter weights 没有推翻 CUDA backend 结论，但真实 module shape 会显著影响 wire cost。
7. 完整 36-layer adapter 全 remote 在当前 overlay 下太重，必须做 partial placement 和 unified scheduler
8. cache 和 batching 不是附加优化，而是 high-load serving 的必要组件。
9. vLLM runtime 接入边界已经打通到 materialized metadata-driven provider hook，并已用 pytest 验证 `GPUModelRunner._update_states` 可把 scheduler edge metadata 写入 `InputBatch`，`set_active_loras()` 会把 metadata 送入 `LoRAMapping`，Punica base 会保存 metadata 并解析 provider；也已验证 scheduler block decision 可展开为 per-layer/per-module targets、解析 provider、连接真实 Jetson CUDA worker 和真实 q_proj adapter weight；最新 runtime-path verifier 覆盖 InputBatch -> set_active_loras -> LoRAMapping -> Punica provider resolver -> LoRA hook -> Jetson real q_proj residual。5090 已修复到 `vllm._C` 可 import，并已跑通真实 base forward、本地 LoRA forward、真实 V2 LoRA forward fake-provider hook、真实 V2 LoRA forward -> Jetson layer0 fused-qkv real-weight residual、layer0/1 routed Jetson fused-qkv residual、layer0 qkv+o_proj routed residual、layer0 full runtime modules、scheduler-owned metadata hook、auto candidate 选择进入真实 forward、selected INT8 进入真实 provider wire、scheduler-owned layer0/1 qkv per-layer INT8/INT4 mixed wire、scheduler-owned layer0 multi-module INT8/INT4/FP16 mixed wire，以及多请求 batched forward。
10. trace-level all-cloud weakness proxy 支持最终实验路线：hot-cache cloud 仍是 raw latency 上界；cache-limited cloud 在多 adapter 和 hot/cold switching 下会暴露 adapter load tail；optimized target 能在 p95 上超过 cache-limited cloud，current measured 则还需要继续优化。

## 16. 当前不能过度 claim 的地方

1. 还不能说已经完成 vLLM 真实 decode-loop integration；当前真实 forward 已能调用 Jetson CUDA workers，并已验证 layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 四个 runtime modules、auto candidate selection、selected INT8 wire、layer0/1 qkv mixed wire 和多请求 batched forward，但还没有全层、多 adapter、persistent multi-connection worker、C++/CUDA fused provider codec、request-rate sweep 和完整在线 scheduler policy。
2. 不能把 `all_edge_full_model` 简化成“放不下”；1.5B/3B/7B 已在 Jetson 64GB 跑通，7B FP16 输出异常也已由 BF16 修复，但 vLLM/batch/concurrency、KV cache 和功耗仍需实测。
3. 还不能说 INT4 一定优于 INT8；它依赖网络、codec、quality sensitivity 和 backend。
4. 还不能说 quality-aware placement 已完全证明；200 条 generated GSM8K-style 已补强 precision 证据，但仍缺官方/更难 benchmark 和 per-layer sensitivity。
5. 还不能把当前 per-block mixed plan 等同于最终 scheduler；它还没有接真实 top-k/leave-one-out quality sensitivity。
6. 还不能说 current measured 系统已经生产级超过 all-cloud；当前只证明 optimized target 的路线，以及 cache-limited cloud 弱点场景下的 proxy 优势。最终还需要真实 vLLM request-rate/concurrency benchmark。

## 17. 下一步最小目标

阶段收束版摘要见 `current_goal_stage_summary_20260629.md`。

| 优先级 | 目标 | 为什么 |
|---|---|---|
| P0 | 把 provider-side Python low-bit pack/decode 换成 fused CUDA/C++ encode/decode | 已有 opt-in `torch_cuda` provider fast path；下一步把 Torch 原型升级为 C++/CUDA extension/fused codec |
| P1 | 扩展 all-edge full model baseline | 1.5B/3B/7B base+LoRA 已在 Jetson 64GB 跑通；7B BF16 修复 FP16 输出异常；继续补 vLLM、batch/concurrency、KV cache 和功耗 |
| P2 | 跑官方/更难 quality benchmark 和更难 CSC | 校准 generated GSM8K-style 200 条结果 |
| P3 | 做 top-k/leave-one-out per-layer sensitivity | 让 partial placement 有真实质量依据 |
| P4 | persistent worker 加 dynamic batching/cache admission | 支撑多 adapter serving |
| P5 | 扩展真实 mixed wire + real adapter + scheduler | 从 scheduler-owned 两层 qkv、layer0 四 module mixed wire 和多请求 batched forward 扩到更多层，再接 persistent worker 的 request-rate sweep |
