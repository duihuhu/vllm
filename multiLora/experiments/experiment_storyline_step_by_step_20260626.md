# Edge-owned Multi-LoRA 实验逐步梳理

日期：2026-06-28

这份文档只做一件事：把当前 topic 从最初目标、遇到的问题、实验方法、结果和下一步串成一条可读主线。更细的 claim/evidence 索引见 `claim_evidence_matrix_20260626.md`。

## 0. 最初目标

我们不是单纯做 LoRA GEMM 加速，而是在研究一个 edge-owned LoRA serving 场景：

> base model 可以在云端强 GPU 上运行，但 LoRA adapter 属于边端用户或组织，希望留在 Jetson 侧；系统需要在 latency、quality、privacy、cache 和 resource 之间做联合调度。

因此核心问题是：

| 问题 | 需要实验回答什么 |
|---|---|
| remote granularity | base 在 5090、LoRA 在 Jetson 时，逐层远程调用是否可行 |
| precision transport | FP16、INT8、INT4 应该固定选择，还是动态选择 |
| quality placement | 哪些 LoRA layer/block 对质量更重要 |
| edge compute | Jetson 是否真的算不动 LoRA，还是瓶颈在通信和 codec |
| cache/batching | 多 adapter、多请求时，cache 和 batching 是否必须进入 scheduler |
| baseline | 为什么不直接 all-cloud 或 all-edge |
| runtime | trace replay 之外，最终如何走向真实 vLLM/runtime scheduler |

## 1. 硬件和 baseline 先定清楚

当前实验环境：

| 机器 | 角色 | 用途 |
|---|---|---|
| 5090 | cloud/base side | 跑 base model、发 activation trace、作为云端强算力端 |
| Jetson 64GB | edge/LoRA side | 持有 LoRA adapter，执行 remote LoRA residual，测 edge compute、codec、cache |

这里有一个重要修正：Jetson 是 64GB，不能直接假设“放不下 7B base + LoRA”。所以最终 evaluation 需要三类 placement baseline：

| baseline | 含义 | 作用 |
|---|---|---|
| `all_cloud_full_lora` | base + LoRA 都在 5090 | 性能/质量上界，但 LoRA 隐私弱 |
| `all_edge_full_model` | base + LoRA 都在 Jetson | 隐私上界，回答“为什么不全放边端” |
| `hybrid_edge_owned_lora` | base 在 5090，LoRA 在 Jetson | 本 topic 的目标路径 |

**2026-06-29 补测。** 已补 `all_edge_full_model` baseline：
使用同一个 `Transformers + PEFT` 脚本，在 Jetson 64GB 和 5090 上分别跑
Qwen2.5-1.5B-Instruct base-only/base+CSC LoRA，以及 Qwen2.5-3B-Instruct
base-only/base+GSM8K LoRA、Qwen2.5-7B-Instruct base-only/base+CSC LoRA。
统计时去掉每个配置的第一条 warmup request。

| path | model/adaptor | steady TTFT | steady TPOT | tokens/s | peak reserved |
|---|---|---:|---:|---:|---:|
| Jetson all-edge | 1.5B base | 68.67 ms | 65.13 ms | 15.30 | 3.06 GiB |
| Jetson all-edge | 1.5B + CSC LoRA | 131.88 ms | 128.56 ms | 7.77 | 3.12 GiB |
| 5090 all-cloud | 1.5B base | 29.39 ms | 25.16 ms | 39.71 | 2.93 GiB |
| 5090 all-cloud | 1.5B + CSC LoRA | 53.92 ms | 50.61 ms | 19.68 | 2.99 GiB |
| Jetson all-edge | 3B base | 86.41 ms | 83.23 ms | 11.99 | 6.00 GiB |
| Jetson all-edge | 3B + GSM8K LoRA* | 170.59 ms | 159.11 ms | 6.26 | 6.59 GiB |
| 5090 all-cloud | 3B base | 39.83 ms | 33.28 ms | 29.79 | 5.82 GiB |
| 5090 all-cloud | 3B + GSM8K LoRA* | 73.56 ms | 65.58 ms | 15.13 | 6.45 GiB |
| Jetson all-edge | 7B base | 98.91 ms | 95.62 ms | 10.44 | 14.35 GiB |
| Jetson all-edge | 7B + CSC LoRA | 133.36 ms | 130.25 ms | 7.67 | 14.51 GiB |
| 5090 all-cloud | 7B base | 40.87 ms | 34.71 ms | 28.50 | 14.21 GiB |
| 5090 all-cloud | 7B + CSC LoRA | 56.20 ms | 52.30 ms | 19.03 | 14.36 GiB |
| Jetson all-edge | 7B base BF16 | 154.12 ms | 174.68 ms | 6.28 | 14.35 GiB |
| Jetson all-edge | 7B + CSC LoRA BF16 | 190.11 ms | 156.44 ms | 6.50 | 14.51 GiB |
| 5090 all-cloud | 7B base BF16 | 26.30 ms | 22.38 ms | 44.20 | 14.21 GiB |
| 5090 all-cloud | 7B + CSC LoRA BF16 | 62.89 ms | 56.35 ms | 18.00 | 14.36 GiB |

source: `all_edge_vs_cloud_qwen2p5_1p5b_csc_summary_20260629.json`,
`all_edge_vs_cloud_qwen2p5_3b_gsm8k_summary_20260629.json`,
`all_edge_vs_cloud_qwen2p5_7b_csc_summary_20260629.json`,
`all_edge_jetson_qwen2p5_1p5b_base_20260629.json`,
`all_edge_jetson_qwen2p5_1p5b_csc_lora_20260629.json`,
`all_cloud_5090_qwen2p5_1p5b_base_20260629.json`,
`all_cloud_5090_qwen2p5_1p5b_csc_lora_20260629.json`,
`all_edge_jetson_qwen2p5_3b_base_20260629.json`,
`all_edge_jetson_qwen2p5_3b_gsm8k_lora_sanitized_20260629.json`,
`all_cloud_5090_qwen2p5_3b_base_20260629.json`,
`all_cloud_5090_qwen2p5_3b_gsm8k_lora_sanitized_20260629.json`,
`all_edge_jetson_qwen2p5_7b_base_20260629.json`,
`all_edge_jetson_qwen2p5_7b_csc_lora_20260629.json`,
`all_cloud_5090_qwen2p5_7b_base_20260629.json`,
`all_cloud_5090_qwen2p5_7b_csc_lora_20260629.json`,
`all_edge_qwen2p5_7b_fp16_vs_bf16_summary_20260629.json`

`*` 3B GSM8K adapter 原始 checkpoint 含有 0-size 的 `embed_tokens/lm_head`
tensor，`Transformers + PEFT` baseline 使用 sanitized copy 去掉这两个 target
modules；原始 adapter 加载失败记录在
`all_edge_jetson_qwen2p5_3b_gsm8k_lora_20260629.json`。

**说明什么。** 64GB Jetson 对 1.5B/3B/7B base+LoRA 都不是容量瓶颈：
1.5B+LoRA 峰值 reserved 约 3.12 GiB，3B+LoRA 约 6.59 GiB，7B+LoRA 约
14.51 GiB，均能本地生成。真正的问题转移到 decode latency/吞吐：同一脚本下
Jetson full-LoRA 稳态 TPOT 约为 5090 的 2.4-2.5x。这个 baseline 支持三角
关系：all-edge 是隐私上界，all-cloud 是性能上界，hybrid 的意义不是
“Jetson 放不下”，而是在 adapter 留在 edge 的同时利用 cloud base 算力，
追求更好的 latency/resource Pareto。

**限制。** 这还只是 `Transformers + PEFT` 的 serving baseline，不是 vLLM
all-edge 优化上限，也还没有覆盖 batch/concurrency、KV cache 压力和功耗。
另外，7B 在 Jetson FP16 Transformers 路径下虽然能生成，但输出文本异常；
切到 BF16 后同 prompt 输出恢复正常。因此 7B all-edge 的质量可信 baseline
应使用 BF16 或 vLLM 路径；FP16 数据主要证明容量和 latency 边界。

## 2. 第一步：逐层 remote LoRA 是否可行

**为什么做。** 如果每个 transformer layer 都向 Jetson 调一次 LoRA residual，一次 token decode 会产生几十次 RPC。直觉上会被 RTT 拖垮，但需要实测形成 negative baseline。

**怎么测。** 用 5090 -> Jetson remote LoRA path，比较 `block=1` 逐层调用和 `block=all` 合并调用；hidden size 覆盖 2048 到 5120。

**结果。**

| 设置 | 结果 |
|---|---:|
| 单次 overlay RPC | 约 56-57 ms |
| hidden=5120、32 层、block=1 | 约 1802.53 ms/token |
| Qwen3 proxy 28 层、block=1 | 约 1571.52 ms/token |

**说明什么。** 逐层远程 LoRA 明确不可行。瓶颈不是单个 LoRA compute，而是把 RTT 乘了几十次。

**下一步。** 必须做 block-wise remote execution。

## 3. 第二步：block-wise 能不能把系统救回来

**为什么做。** 如果把多个 LoRA layer 合成一次 remote block，每个 token 只需一次或少数几次 RPC，系统才可能进入可讨论范围。

**怎么测。** 对比 per-layer remote 和 block-wise remote。persistent worker 中用 block size sweep 估算 token latency。

**结果。**

| 设置 | 结果 |
|---|---:|
| hidden=5120、block=1 | 约 1802.53 ms/token |
| hidden=5120、block=32 | 约 68.22 ms/token |
| Qwen3 proxy 28 层、block=28 | 约 58.41 ms/token |

**说明什么。** block-wise 是必要条件。它把系统从完全不可用拉回到一次 overlay RTT 量级。

**下一步。** block 之后，主要瓶颈转为 payload、codec、cache、batching 和 scheduler。

## 4. 第三步：Jetson 算 LoRA residual 是不是瓶颈

**为什么做。** 如果 Jetson 自己算 LoRA residual 都很慢，remote LoRA 没有意义。

**怎么测。** 在 Jetson 上做 cuBLAS LoRA microbenchmark，扫 hidden size、rank、batch size 和 multi-LoRA batching。

**结果。**

- 单个 LoRA residual 是微秒到亚毫秒级。
- multi-LoRA batching 中，16 adapters x 8 requests 可到约 2.83 us/request。

**说明什么。** Jetson 的 LoRA GEMM 不是当前第一瓶颈。真正困难是 remote path 的 RTT、payload、codec、cache 和调度。

**下一步。** 不能只优化 GEMM；要优化 wire format、precision、cache 和 batching。

## 5. 第四步：FP16、INT8、INT4 不能只固定选一个

**为什么做。** block-wise 后，每次 remote call 要传 activation 到 Jetson，再传 delta 回 5090。低比特可以减少 payload，但可能损失质量。

**怎么测。**

1. 做 activation/delta compression profile：FP16、INT8、INT4。
2. 做任务级 quality：Qwen2.5-3B-Instruct + GSM8K LoRA，50 条 prompts。
3. 比较 none、FP16、INT8、INT4、random mixed、sensitivity-aware mixed。

**结果。**

| policy | GSM8K-50 correct | 观察 |
|---|---:|---|
| none | 16/50 | base without LoRA |
| FP16 | 18/50 | LoRA 收益出现 |
| INT8 | 18/50 | 接近 FP16 |
| INT4 | 16/50 | 全局 INT4 抹掉部分收益 |
| random mixed | 17/50 | 不稳定 |
| sensitivity balanced | 19/50 | 当前 50 样本最好 |

compression 侧：

- Qwen3 Meow 中 INT8 bytes 减半，mean error 约 2.09%；INT4 mean error 约 31.11%。
- Qwen2.5-3B GSM8K 中 INT8 delta error mean 约 0.0119；INT4 约 0.2776。

**说明什么。** INT8 是强 baseline；INT4 不是不能用，但不能全局粗暴使用。mixed precision 有潜力，但必须由 quality sensitivity 和 backend cost 共同决定。

**下一步。** 做真正 per-layer/per-block mixed wire，而不是只在 proxy 里模拟 dtype。

## 6. 第五步：为什么 INT4 在 naive 实现里反而慢

**为什么做。** localhost 下看到 INT4 比 INT8 慢，这和“低比特更省 payload”的直觉冲突，需要定位原因。

**怎么测。** 对比 NumPy unpack/dequant 和 CUDA fused backend：

- NumPy unpack/dequant。
- CUDA decode-only。
- CUDA fused xA。
- CUDA fused xA + cuBLAS B。

**结果。**

| 项目 | 结果 |
|---|---:|
| batch=8 INT4 decode，NumPy | 约 3.152 ms |
| batch=8 INT4 decode，CUDA | 约 0.0104 ms |
| batch=8 INT4 full residual，CUDA fused xA + cuBLAS B | 约 0.0583 ms |
| 相比 NumPy worker | 约 103.6x 加速 |

**说明什么。** INT4 慢不是 INT4 本身的问题，而是 naive CPU/NumPy unpack/decode 的问题。低比特数据必须在 CUDA/C++ fused kernel 里直接消费，避免 CPU unpack 和完整 dequantized activation 物化。

**补充：provider 侧 codec。** 真实 vLLM provider 当前仍在 5090 侧用 Python/Torch 完成 activation pack 和 delta unpack。新增 `python_provider_codec_bench.py` 与 `cuda_provider_codec_bench.cu` 做独立对照：在 rows7_hidden6144 上，当前 Python INT4 encode mean 约 17.95 ms、p95 约 50.05 ms；CUDA fixed-scale encode+d2h mean 约 0.0093 ms、p95 约 0.0100 ms。INT8 encode 也从 Python mean 约 0.456 ms 降到 CUDA 约 0.010 ms。这个结果说明真实 runtime path 的下一段优化应该把 provider/client 侧 pack/decode 从 Python/CPU 换成 CUDA/C++，否则 INT4/mixed wire 的收益会被 client-side codec 长尾吃掉。

**进一步接入。** 随后给 `EdgeLoRAResidualProvider` 增加 opt-in `codec_backend="torch_cuda"`，默认仍保持 Python codec。5090 targeted pytest 通过 4 项；loopback smoke 验证 FP16/INT8/INT4 三种 wire 都记录 `activation_codec_backend=torch_cuda` 与 `delta_codec_backend=torch_cuda`；真实 Jetson qkv provider smoke 在 INT4 wire 下通过，activation bytes=3588、delta bytes=14340；真实 vLLM V2 forward 也通过 layer0 qkv INT4 wire，provider calls=4，backend=`cuda_real_weight_fused_xa_cublas_b`，codec_backends=`["torch_cuda"]`。

**下一步。** persistent worker 需要接 CUDA fused codec + compute。若要 claim 原生硬件 INT4/INT8 GEMM，还要补 adapter weight quantization + CUTLASS/cuBLASLt baseline。

## 7. 第六步：CUDA backend 是否能带来端到端收益

**为什么做。** microbenchmark 快，不等于真实 5090 -> Jetson TCP 路径会快。

**怎么测。** 把 CUDA fused path 接到 Jetson persistent TCP worker，用 5090 client 做 trace replay，对比 NumPy worker。

**结果。**

| policy | NumPy compute | CUDA compute | NumPy RTT | CUDA RTT |
|---|---:|---:|---:|---:|
| fixed INT8 | 5.38 ms | 0.65 ms | 72.59 ms | 66.74 ms |
| fixed INT4 | 7.93 ms | 0.60 ms | 72.19 ms | 64.44 ms |
| dynamic | 6.51 ms | 0.63 ms | 74.95 ms | 65.29 ms |

**说明什么。** CUDA backend 的 worker compute 收益能转化为端到端 RTT 收益，但优化 compute 后，RTT 仍主要受网络、payload、cache 和 scheduler 影响。

**下一步。** 继续优化 mixed wire layout 和 encode path，而不是只看 GEMM。

## 8. 第七步：mixed precision 为什么会增加 RTT

**为什么做。** mixed precision 本来是为了减小 bytes，但 naive segment 执行会把不同 dtype 分成多段，增加 kernel launch、pack/encode、GEMM 和同步开销。

**怎么测。**

1. 修复 `mixed_balanced` dtype id 被误标为 INT4 的 correctness bug。
2. 比较 naive per-segment mixed execution 与 grouped xA + single cuBLAS B。

**结果。**

| batch | naive mean RTT | grouped mean RTT | naive p95 | grouped p95 |
|---:|---:|---:|---:|---:|
| 8 | 185.03 ms | 71.45 ms | 288.52 ms | 115.90 ms |
| 16 | 143.50 ms | 101.01 ms | 185.96 ms | 131.26 ms |

server-side compute 也下降：

- batch=8：0.969 ms -> 0.758 ms。
- batch=16：1.125 ms -> 0.918 ms。

**说明什么。** 选择 dtype 只是策略的一半；backend implementation 同样重要。mixed precision 必须和 grouped/fused execution 一起设计。

**下一步。** 继续减少 segment 数，做真正 per-layer/per-block mixed wire。

## 9. 第八步：direct encode 优化是否有效

**为什么做。** grouped xA + single B 后，delta 仍按 segment 分别 pack/encode。direct-body encode 试图减少 encode overhead。

**怎么测。** 在稳定网络窗口中比较 grouped-current encode 与 direct-body encode。网络窗口：5090 -> Jetson ping 平均 56.15 ms，mdev 0.50 ms。

**结果。**

| batch | grouped-current mean RTT | direct-body mean RTT | grouped p95 | direct p95 |
|---:|---:|---:|---:|---:|
| 8 | 112.20 ms | 71.02 ms | 119.27 ms | 65.30 ms |
| 16 | 151.96 ms | 166.31 ms | 176.65 ms | 231.95 ms |

source: `p0_stable_grouped_direct_encode_summary_20260626.json`

**说明什么。** direct encode 的 server-side encode/compute 指标更好，batch=8 端到端也受益。但 batch=16 tail 变差，说明高 batch 下还有 payload、网络 tail、串行 worker 响应或 batching 策略问题。

**下一步。** 不再只抠 encode；要进入 per-block mixed wire、dynamic batching 和 runtime scheduler。

## 10. 第九步：per-block mixed wire 从 proxy 变成真实 wire

**为什么做。** 之前 mixed precision 有一部分还是 row-level/proxy，需要证明真实 wire payload 能按 layer/block dtype plan 被 worker 消费。

**怎么测。**

- 新增 `build_mixed_wire_plan.py`。
- 从真实 activation compression profile 生成 block4/block8 mixed plan。
- `remote_lora_trace_replay_client.py` 支持 `--balanced-wire-dtype mixed_plan`。
- Jetson CUDA worker 消费 mixed segments。

**结果。**

| plan | segments | dtype mix | bytes factor | mean RTT | p95 RTT |
|---|---:|---|---:|---:|---:|
| block4 | 9 | fp16=4, int8=5 | 0.722 | 151.03 ms | 187.22 ms |
| block8 | 5 | fp16=3, int8=2 | 0.778 | 163.66 ms | 229.95 ms |

source: `p1_per_block_mixed_wire_plan_summary_20260626.json`

**说明什么。** per-block mixed wire 已经不只是 proxy。block4 虽然 segment 更多，但 payload 更小，本轮 RTT/tail 更好。

**下一步。** 补 fixed INT8/INT4 同窗口对照，并把 dtype plan 从 compression error 升级为真实 quality sensitivity/top-k/leave-one-out。

## 11. 第十步：LoRA 哪些层更重要

**为什么做。** 如果要 partial LoRA 或 mixed precision，就必须知道不同 layer/block 对质量的贡献。

**怎么测。** 对真实 LoRA 做 ablation：none、full、early、middle、late、random；覆盖 Qwen3 animal LoRA、Qwen2.5-1.5B CSC、Qwen2.5-3B GSM8K、Qwen2.5-7B CSC。

**结果。**

| 任务 | 结果 | 解释 |
|---|---|---|
| 1.5B 中文纠错 | base/full 8/10，middle8 10/10 | 当前小样本里 middle 层更有用 |
| 3B GSM8K-10 | base 4/10，full 5/10；early/late/random8 也可到 5/10，middle 3/10 | 层重要性和任务相关 |
| 3B GSM8K-50 | none 16/50，full 18/50，middle 15/50，random 18/50 | partial 有机会接近 full，但不稳定 |
| random-k8 多 seed | 16-18/50，mean 17.4/50 | random 不是可靠策略 |
| 7B 中文纠错 | base already 10/10 | 当前 CSC 样本对 7B 太简单，有 ceiling effect |

**说明什么。** 层重要性存在，但不能用固定 early/middle/late 规则概括；必须 profiling。

**下一步。** 扩大 benchmark，做 top-k、leave-one-out、per-layer sensitivity。

## 12. 第十一步：质量 benchmark 扩展到 manifest 化

**为什么做。** 手工跑少量 policy 很容易漏项，也不利于后续扩到更多 prompts/adapters。

**怎么测。**

- 新增 `run_precision_quality_manifest.py`。
- 新增 `quality_expansion_manifest_qwen2p5_3b_gsm8k_20260628.json`。
- 在 5090 上一次性跑 8 个 policy：none、fp16、int8、int4、random_mixed、sensitivity_strict、sensitivity_balanced、sensitivity_aggressive。

**结果。**

| policy | correct | precision mix |
|---|---:|---|
| none | 16/50 | - |
| fp16 | 18/50 | fp16=252 |
| int8 | 18/50 | int8=252 |
| int4 | 16/50 | int4=252 |
| random_mixed | 17/50 | fp16=79, int8=82, int4=91 |
| sensitivity_strict | 18/50 | fp16=13, int8=239 |
| sensitivity_balanced | 19/50 | fp16=5, int8=202, int4=45 |
| sensitivity_aggressive | 16/50 | fp16=2, int8=113, int4=137 |

source: `quality_expansion_qwen2p5_3b_gsm8k_summary_20260628.json`

**说明什么。** 这个 50 条 manifest 结果再次支持：INT8 接近 FP16；全局 INT4 风险较大；balanced mixed 在当前 50 样本上最好。但这一步本身还不是“真正扩大样本”的最终结果，因为 prompt 文件仍是 50 条。

随后生成 200 条 deterministic GSM8K-style arithmetic prompts，并用同一个 manifest runner 重跑 8 个 policy。注意：这一步是可控生成题集，不是官方 GSM8K。

| policy | correct | vs FP16 | precision mix |
|---|---:|---:|---|
| none | 57/200 | -1 | - |
| fp16 | 58/200 | 0 | fp16=252 |
| int8 | 57/200 | -1 | int8=252 |
| int4 | 51/200 | -7 | int4=252 |
| random_mixed | 61/200 | +3 | fp16=79, int8=82, int4=91 |
| sensitivity_strict | 58/200 | 0 | fp16=13, int8=239 |
| sensitivity_balanced | 59/200 | +1 | fp16=5, int8=202, int4=45 |
| sensitivity_aggressive | 60/200 | +2 | fp16=2, int8=113, int4=137 |

source: `quality_expansion_qwen2p5_3b_gsm8k_200_compact_20260628.json`

**更新后的说明。** 200 条结果强化了三个点：INT8 仍是强 baseline；全局 INT4 的质量损失更稳定地出现；mixed precision 可以保留大部分质量，但单次 random_mixed 得分较高说明当前数据还不能把“随机混合”当成策略胜利。真正的 placement 还需要 per-layer/top-k/leave-one-out sensitivity，而不是只看全局 policy。

**下一步。** 换官方/更难 GSM8K/math prompts，并给 CSC 换更难样本。

## 13. 第十二步：adapter cache 是否会成为 tail 问题

**为什么做。** edge-owned LoRA 往往意味着很多 adapter。如果冷加载进入 decode critical path，会破坏 TTFT tail。

**怎么测。** Jetson 上构造不同大小 adapter payload，测 cold load；再用 Zipf popularity 和 Poisson arrivals 做 workload cache simulation。

**结果。**

- 512MB adapter cold load p95 约 126.64 ms。
- no-cache TTFT SLO attainment 为 0%。
- LRU/static hot prefetch 能显著改善。

**说明什么。** cache state 必须进入 scheduler，cold load 不能临时发生在 decode critical path。

**下一步。** 接真实 cache admission、prefetch、eviction 到 persistent worker。

## 14. 第十三步：计算不是瓶颈时，如何提高 Jetson 利用率

**为什么做。** 单请求 LoRA residual 太小，Jetson GPU 可能利用率低；服务多个 adapter/request 时需要 batching。

**怎么测。** cuBLAS multi-LoRA batching microbenchmark + workload queue proxy。

**结果。**

- 16 adapters x 8 requests 可把 per-request compute 降到微秒级。
- batch4 在 workload proxy 中改善 queue tail 和 SLO。

**说明什么。** “计算不是瓶颈”不等于可以忽略计算路径。要把小 GEMM 合批，提高边端 GPU 使用效率，并减少 per-request overhead。

**下一步。** 把 dynamic batching 接入 persistent CUDA worker。

## 15. 第十四步：真实 adapter weights 是否改变结论

**为什么做。** 之前 CUDA worker 多数用 synthetic LoRA weights。需要验证真实 PEFT adapter 权重接入后，compute/RTT 结论是否仍成立。

**怎么测。**

- 新增 `export_real_lora_weights.py`，从 5090 上的 Qwen2.5-3B GSM8K LoRA safetensors 导出真实 A/B fp16 权重。
- Jetson persistent CUDA worker 支持 `--weight-a/--weight-b/--weight-hidden/--weight-rank/--weight-scaling`。
- 先接 `q_proj/o_proj` 这类 2048 -> 2048 方阵 module。
- 再新增 `cuda_real_lora_module_bench.cu`，单独测非方阵 module。
- 之后扩展 persistent worker protocol：request header 可携带 `out_features`，server CLI 支持 `--weight-in/--weight-out`，从而可以真实 replay `down_proj` 这类 11008 -> 2048 module。

**结果。**

真实 layer0 `q_proj` replay：

| 设置 | mean RTT | p95 RTT | mean compute |
|---|---:|---:|---:|
| real q_proj weight | 57.54 ms | 57.50 ms | 0.558 ms |
| synthetic same shape | 57.60 ms | 57.52 ms | 0.555 ms |

真实 layer0 `down_proj` 非方阵 persistent worker replay：

| module | shape | mean RTT | p95 RTT | mean compute | activation bytes | delta bytes |
|---|---|---:|---:|---:|---:|---:|
| down_proj | 11008 -> 2048 | 59.81 ms | 59.49 ms | 0.846 ms | 88068 | 16388 |

真实 layer0 七个 module standalone CUDA bench：

| module | shape | mean compute |
|---|---|---:|
| q_proj | 2048 -> 2048 | 0.078 ms |
| k_proj | 2048 -> 256 | 0.075 ms |
| v_proj | 2048 -> 256 | 0.075 ms |
| o_proj | 2048 -> 2048 | 0.078 ms |
| gate_proj | 2048 -> 11008 | 0.087 ms |
| up_proj | 2048 -> 11008 | 0.087 ms |
| down_proj | 11008 -> 2048 | 0.336 ms |

七个 module mean compute 总和约 0.816 ms。

source: `p2_real_adapter_weight_cuda_replay_summary_20260628.json`, `p2_real_adapter_module_protocol_summary_20260628.json`, `cuda_real_lora_module_layer0_summary_20260628.json`

随后补了 layer0 manifest sequencing suite：

| module | shape | requests | mean RTT | p95 RTT | mean compute | activation bytes | delta bytes |
|---|---|---:|---:|---:|---:|---:|
| down_proj | 11008 -> 2048 | 200 | 60.21 ms | 60.65 ms | 0.849 ms | 88068 | 16388 |
| gate_proj | 2048 -> 11008 | 200 | 59.85 ms | 59.78 ms | 0.622 ms | 16388 | 88068 |
| k_proj | 2048 -> 256 | 200 | 57.47 ms | 57.57 ms | 0.549 ms | 16388 | 2052 |
| o_proj | 2048 -> 2048 | 200 | 58.18 ms | 58.68 ms | 0.555 ms | 16388 | 16388 |
| q_proj | 2048 -> 2048 | 200 | 58.13 ms | 58.01 ms | 0.557 ms | 16388 | 16388 |
| up_proj | 2048 -> 11008 | 200 | 59.52 ms | 59.74 ms | 0.619 ms | 16388 | 88068 |
| v_proj | 2048 -> 256 | 200 | 57.51 ms | 57.63 ms | 0.546 ms | 16388 | 2052 |

若把 layer0 七个 module 当作七次独立 RPC，mean RTT 之和约 410.86 ms，而 server compute 之和约 4.30 ms，wire bytes 约 415800。

source: `real_lora_module_protocol_suite_full200_compact_20260628.json`

**说明什么。** 对 q/o-style 方阵 module，真实权重和 synthetic same-shape 的 compute/RTT 基本一致；真实权重没有推翻 CUDA backend 结论。非方阵 module 不再只是 standalone microbench，`down_proj` 已经能走 persistent worker remote replay。manifest suite 进一步说明真实 adapter 的不同 module shape 会明显改变 wire cost：`gate/up` 返回大 delta，`down` 消费大 activation，`k/v` 返回小 delta。后续 scheduler 不能再假设每个 LoRA module 都是统一 hidden->hidden，也不能把每个 module 都做成独立 RPC。

随后用真实 module full200 结果生成了 layer/block 级聚合 cost model：

| dtype | layer separate RPC | layer aggregated RPC | layer wire bytes | layer compute | aggregation gain |
|---|---:|---:|---:|---:|---:|
| FP16 | 429.38 ms | 87.38 ms | 831488 | 4.30 ms | 4.91x |
| INT8 | 416.34 ms | 74.34 ms | 415800 | 4.30 ms | 5.60x |
| INT4 projected | 409.82 ms | 67.82 ms | 207928 | 4.30 ms | 6.04x |

基于 36 层、INT8、overlay-fit 网络的 block projection：

| block layers | blocks/token | projected token remote |
|---:|---:|---:|
| 1 | 36 | 2676.21 ms |
| 4 | 9 | 1137.21 ms |
| 8 | 5 | 909.21 ms |
| 12 | 3 | 795.21 ms |
| 18 | 2 | 738.21 ms |
| 36 | 1 | 681.21 ms |

source: `real_adapter_block_cost_model_qwen2p5_3b_layer0_proxy_20260628.json`

**进一步说明。** module/layer 聚合能显著减少 RTT 次数，但“完整 36 层真实 adapter 全 remote”在当前 overlay 下仍然很重。这个结果把下一步方向收窄了：runtime scheduler 不能只做 full-adapter remote block，还要结合 partial layer/block、quality sensitivity、precision、cache 和 batching。

**下一步。** 把这个 block-level cost model 接进 trace-level scheduler，让 scheduler 基于真实 module shape cost 选择 full/partial block、precision 和 cache/batch policy；随后再接 runtime scheduler/vLLM decode loop。

随后新增了真实 block-cost-aware trace scheduler：

| policy | mean TTFT | p95 TTFT | SLO hit | quality retention | mean wire bytes | decision |
|---|---:|---:|---:|---:|---:|---|
| full INT8 b36 | 998.65 ms | 1659.70 ms | 0.0% | 1.000 | 14968800 | full_int8_b36 |
| full INT4 b36 | 558.34 ms | 775.69 ms | 0.0% | 0.889 | 7485408 | full_int4_b36 |
| partial INT8 k8 b12 | 240.99 ms | 348.49 ms | 0.0% | 1.000 | 3326400 | partial_int8_k8_b12 |
| balanced b12 | 240.99 ms | 348.49 ms | 0.0% | 1.056 | 3326400 | balanced_b12 |
| dynamic SLO-quality | 184.95 ms | 286.56 ms | 0.0% | 0.889 | 1663424 | partial_int4_k8_b12 |

source: `trace_level_real_block_cost_scheduler_summary_20260628.json`

这个结果不是好看的正结果，但很重要：当 scheduler 使用真实 module-shape block cost 后，完整 adapter remote block 明显不可接受；partial block 能降很多，但在当前 overlay、cold-load/queue 设定和 120ms TTFT SLO 下仍然不够。dynamic policy 在没有候选满足 SLO 时会退到低延迟 partial INT4，牺牲质量来降低 TTFT。这说明下一步需要更强的 quality-aware partial placement、更少 remote 层、更好的 cache/batching，或者补 all-edge/all-cloud baseline 来确定真正可行边界。

**下一步。** 从 trace-level proxy 继续往 runtime prototype 走：最小版本先把真实 block-cost scheduler 接到请求循环，输出每个请求的 chosen block/precision/cache decision；再接 vLLM decode loop。

接着新增了最小 runtime-style scheduler prototype：

- `RuntimeScheduler` 维护 cache state、worker queue、candidate block policies。
- 每个请求输入 `arrival_ms` 和 `adapter_id`。
- 每个请求输出 `chosen_policy`、`chosen_precision`、`chosen_placement`、`active_layers`、`block_layers`、`cache_hit`、`remote_ms`、`ttft_ms`、`slo_hit`。
- 这还不是 vLLM decode loop，但接口已经接近后续 runtime scheduler/decode-loop boundary。

同一 workload 下 runtime prototype summary：

| metric | value |
|---|---:|
| mean TTFT | 184.95 ms |
| p95 TTFT | 286.56 ms |
| SLO hit | 0.0% |
| cache hit | 85.32% |
| mean quality retention | 0.889 |
| mean wire bytes | 1663424 |
| chosen policy | partial_int4_k8_b12 |

source: `real_block_runtime_scheduler_prototype_summary_20260628.json`

**进一步说明。** runtime prototype 与 trace-level real-block scheduler 得到一致结果，说明调度逻辑已经从离线汇总推进到逐请求状态机。但它还没有真正调用 vLLM decode loop，也没有把 chosen block/precision 转成真实 decode-time LoRA hook。

随后新增了 vLLM decode-loop integration probe：

- `vllm_decode_loop_integration_probe.py` 不修改 vLLM 核心代码，而是镜像真实数据流。
- 它生成 `SchedulerOutput` 风格的 scheduled req/token 信息。
- 它模拟 `InputBatch.make_lora_inputs()` 的 prompt/token LoRA mapping。
- 它把 runtime scheduler 的 chosen policy/precision/block/cache decision 附到每个 req 上。
- 它进一步把同一 decode step 中的请求按 policy、precision、placement、block range 分组为 remote block calls。

probe 输出显示：

| metric | value |
|---|---:|
| decode steps | 4 |
| scheduled request events | 19 |
| active LoRA counts by step | 3, 3, 3, 3 |
| remote block call groups | 4 |
| cache hit | 63.16% |
| mean policy remote ms | 124.55 ms |
| p95 policy TTFT | 484.39 ms |
| chosen policy | partial_int4_k8_b12 |

source: `vllm_decode_loop_integration_probe_summary_20260628.json`

这个 probe 明确了真实 vLLM 接入点：

| 接入点 | 作用 |
|---|---|
| `Scheduler.schedule()` | 生成 scheduler output，是加入 per-request LoRA execution metadata 的入口 |
| `SchedulerOutput` | 从 scheduler 传到 worker 的 metadata carrier |
| `GPUModelRunner._update_states()` | worker 接收 scheduler output，并缓存 req/LoRA state |
| `GPUModelRunner._prepare_inputs()` | 调用 `set_active_loras()` 前后，是 metadata 对齐 token batch 的位置 |
| `InputBatch.make_lora_inputs()` | 给出 prompt/token LoRA mapping，remote calls 需要遵守这个 ordering |
| `LoRAModelRunnerMixin.set_active_loras()` | 当前本地 Punica LoRA 激活入口 |
| `BaseLinearLayerWithLoRA._apply_lora_to_output()` | layer-level residual 应用边界，后续 remote residual hook 应该在这里替换或增强 Punica 调用 |

**进一步说明。** 这一步比 trace/runtime prototype 更接近 vLLM，但仍然不是完整 runtime integration。它证明的是 metadata 形状和 hook boundary 可行；还没有在真实 vLLM forward 中替换 LoRA layer，也没有把 Jetson remote residual 注入实际 token decode。

随后把 probe 中定义的 metadata boundary 推进到 vLLM core plumbing：

- `SchedulerOutput` 新增可选字段 `edge_lora_execution_metadata`。
- `InputBatch` 新增 `edge_lora_execution_metadata` 字典，按 `req_id` 保存每步 decision，因此不会被 batch reorder 破坏。
- `GPUModelRunner._update_states()` 在每个 scheduler step 后把 metadata 写入 `InputBatch`。
- `remove_request()` 会清理对应 req 的 metadata，避免 finished request 留下 stale decision。
- `LoRAMapping` 新增同名可选字段。
- `LoRAModelRunnerMixin.set_active_loras()` 会把 `InputBatch` 中的 metadata 传入 `LoRAMapping`。
- `PunicaWrapperBase/GPU/XPU.update_metadata()` 会保存该 metadata，后续 LoRA layer remote residual hook 可以从 wrapper 读取。
- `PunicaWrapperBase` 新增可选 `edge_lora_residual_provider`，默认 `None`。
- `PunicaWrapperBase._update_base_metadata()` 会在 metadata 明确声明 edge provider endpoint 时创建或复用 socket provider；普通 metadata 不触发 remote backend。
- `BaseLinearLayerWithLoRA` 新增 `maybe_apply_edge_lora_remote_residual()`；provider 为空时 no-op，provider 返回 residual tensor 时执行 `output + residual`。
- `edge_lora_metadata.py` 新增 layer/module targeting helper；只有 metadata 明确命中的 `module_names`、`layer_names`、`layer_ids`、`layer_start/layer_end` 或 `module_suffixes` 才触发 remote residual，除非显式 `apply_all_layers=True`。
- `edge_lora_metadata.py` 新增 runtime metadata materializer，把 scheduler 的 `active_layers/block_layers/chosen_placement/chosen_precision` 展开成 hook 可消费的 `layers/module_names/layer_names/edge_lora_provider`。
- base linear、column parallel linear、row parallel linear 三条 LoRA residual 路径都会调用该 hook。
- 默认字段为 `None`，不改变现有 vLLM 调度和本地 Punica LoRA 行为。

验证结果：

| check | result |
|---|---|
| py_compile | pass |
| `SchedulerOutput` 字段存在 | pass |
| `InputBatch` metadata 字典存在 | pass |
| `GPUModelRunner` 写入 metadata | pass |
| `LoRAMapping` 字段存在 | pass |
| LoRA runner 传递 metadata | pass |
| Punica wrappers 保存 metadata | pass |
| remote residual provider hook 存在 | pass |
| metadata-driven provider resolver | pass |
| layer/module targeting helper | pass |
| runtime metadata materializer | pass |
| fake provider residual injection | pass |
| base/column/row LoRA linear 路径调用 hook | pass |
| remove request 清理 metadata | pass |
| 生命周期模拟 | pass |

source: `edge_lora_metadata_plumbing_verify_20260628.json`

**验证限制更新。** 早期本地 `.venv` 缺 `torch/pytest`，Jetson `.venv` 是 Python 3.8，不能解析当前 vLLM `gpu_model_runner.py` 的新式多 context-manager 语法，因此 Jetson 侧 verifier 的 `py_compile` 会在既有源码处失败。后续已在 5090 上补齐 runtime 依赖并修复 `vllm._C` 动态库路径：`LD_LIBRARY_PATH` 指向 torch libs 和 CUDA13 runtime 后，`import vllm._C` 通过；相关 runtime metadata pytest 仍然通过。现阶段证据证明 metadata plumbing 已经到 LoRA mapping/Punica wrapper/layer hook boundary，并且 provider 可以连真实 Jetson CUDA q_proj worker；但还没有在完整 vLLM forward/decode 中按真实层执行顺序调用 Jetson backend。

随后新增了 socket-backed provider 原型：

- `vllm/lora/edge_lora_provider.py` 定义 `EdgeLoRAResidualProvider`。
- provider 复用 motivation 实验中的 persistent worker frame protocol：`request_id/payload_size` frame，payload 携带 `in_features/rank/rows/block_size/dtype_id/out_features + activation`。
- 当前 provider 只支持 FP16 activation/delta，是为了先验证 vLLM hook 到 remote residual backend 的最小闭环。
- `edge_lora_provider_loopback_verify.py` 在 5090 上启动本地 loopback fake worker，返回固定 residual。
- 修正 provider payload 中的 batch/block_size 协议：worker 第三个字段语义是 `batch`，真实 rows 为 `batch * block_size`。provider 现在要求 `rows % block_size == 0`，发送 `batch = rows / block_size`；loopback 回归使用 `block_size=2` 覆盖该路径。

loopback 验证结果：

| check | result |
|---|---:|
| provider status | pass |
| residual shape | 2 x 4 |
| hooked output sum | 24.0 |
| fake backend | loopback_fake |

source: `edge_lora_provider_loopback_verify_20260628.json`

随后把 provider 指向真实 Jetson persistent CUDA worker，做了两级 smoke：

| smoke | shape | backend | elapsed | result |
|---|---|---|---:|---|
| synthetic provider -> Jetson CUDA | rows=2, 3 -> 4, rank=2, block_size=2 | `cuda_fused_xa_cublas_b` | 118.84 ms | pass |
| real q_proj provider -> Jetson CUDA | rows=1, 2048 -> 2048, rank=64, block_size=1 | `cuda_real_weight_fused_xa_cublas_b` | 121.08 ms | pass |

source: `edge_lora_provider_jetson_smoke_20260628.json`, `edge_lora_provider_jetson_real_qproj_smoke_20260628.json`

随后补了 metadata-driven provider resolver：

- scheduler metadata 可以显式携带 `edge_lora_provider`，例如 `type/host/port/rank/block_size`。
- 也可以用 flat 字段：`edge_worker_host/edge_worker_port/rank/block_size`。
- 如果 metadata 没有显式 provider 配置，保持 no-op，不改变普通 LoRA 行为。
- 同一批次若出现多个不同 provider endpoint/rank/block，resolver 会拒绝，要求 scheduler 先按 endpoint/rank/block 分组。
- endpoint 不变时复用 provider；endpoint 改变时关闭旧 provider 并创建新 provider。

resolver 验证结果：

| check | result |
|---|---:|
| no explicit provider is noop | pass |
| nested provider created | pass |
| same provider reused | pass |
| old provider closed on switch | pass |
| flat provider created | pass |
| mixed endpoints rejected | pass |

source: `edge_lora_provider_resolver_verify_20260628.json`

随后补了 layer/module targeting verifier：

| check | result |
|---|---:|
| provider metadata without target does not apply all layers | pass |
| module name match/mismatch | pass |
| full layer name match | pass |
| module suffix match | pass |
| layer id match/mismatch | pass |
| layer range match/mismatch | pass |
| apply all layers override | pass |
| multi-request any-match | pass |

source: `edge_lora_layer_filter_verify_20260628.json`

随后补了 runtime metadata materializer：

- 对 `partial_int4_k8_b12`，从 36 层中选择最后 8 层，即 layer 28-35。
- 默认展开 7 个真实 LoRA modules：`q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`。
- 生成完整 layer/module path，例如 `model.layers.35.self_attn.q_proj`。
- 同时保留 scheduler policy 字段，如 `chosen_precision/block_layers/wire_bytes/remote_ms`。
- 附上 edge provider config，例如 Jetson host/port/rank/block size。
- 对 balanced k8，展开为 early4 + late4。

materializer 验证结果：

| check | result |
|---|---:|
| partial_k8 展开为最后 8 层 | pass |
| 默认 7 个 module 全部出现 | pass |
| 8 层 x 7 module = 56 个 layer names | pass |
| active q/k proj 命中 | pass |
| inactive layer 不命中 | pass |
| provider config/precision/block_layers 保留 | pass |
| balanced k8 展开为 early4+late4 | pass |

source: `edge_lora_runtime_metadata_materializer_verify_20260628.json`

更新后的 decode-loop probe 现在不只输出粗粒度 policy decision，还会输出 `materialized_edge_lora_execution_metadata`：

| metric | value |
|---|---:|
| scheduled request events | 19 |
| materialized request events | 19 |
| mean materialized layer names | 56 |
| remote block call groups | 4 |
| policy | `partial_int4_k8_b12` |

source: `vllm_decode_loop_integration_probe_summary_20260628.json`

随后把 runtime metadata plumbing 从独立 verifier 推到 pytest：

| pytest | 覆盖路径 | result |
|---|---|---:|
| `test_update_states_edge_lora_execution_metadata` | `SchedulerOutput.edge_lora_execution_metadata` -> `GPUModelRunner._update_states` -> `InputBatch.update_edge_lora_execution_metadata`，并过滤未调度 request | pass |
| `test_set_active_loras_forwards_edge_lora_execution_metadata` | `InputBatch.make_lora_inputs()` -> `LoRAModelRunnerMixin.set_active_loras()` -> `_set_active_loras(..., edge_lora_execution_metadata=...)` | pass |
| `test_edge_lora_execution_metadata_lifecycle` | `InputBatch` metadata 更新、置空、request remove 后清理 | pass |
| `tests/lora/test_layers.py -k "edge_lora or punica_base_metadata"` | `LoRAMapping` metadata preserve；Punica base 保存 metadata 并解析 provider；remote residual hook no-op/add residual/unmatched layer skip | 5 pass |

source: 5090 `LD_LIBRARY_PATH=.venv/lib/python3.10/site-packages/torch/lib:.venv/lib/python3.10/site-packages/nvidia/cu13/lib:.venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest tests/v1/worker/test_gpu_model_runner.py::test_update_states_edge_lora_execution_metadata tests/v1/worker/test_gpu_model_runner.py::test_set_active_loras_forwards_edge_lora_execution_metadata tests/v1/worker/test_gpu_input_batch.py::test_edge_lora_execution_metadata_lifecycle tests/lora/test_layers.py -k "edge_lora or punica_base_metadata" -q -rs`

5090 runtime 环境修复结果：

| check | result |
|---|---:|
| `torch` | 2.11.0+cu128, CUDA available |
| `vllm._C` | import pass |
| missing dynamic libs | resolved with torch lib path + `nvidia-cuda-runtime` CUDA13 runtime |
| runtime metadata pytest | 8 passed, 268 deselected |

随后尝试真实 vLLM forward smoke：

| check | result |
|---|---:|
| model | Qwen3-0.6B |
| engine init | 进入真实 V1 engine，模型权重加载完成 |
| KV cache init | GPU KV cache size 88,240 tokens |
| final status | pass |
| workaround | `VLLM_USE_FLASHINFER_SAMPLER=0` 禁用 FlashInfer sampler；in-process mode；monkeypatch 跳过无关 MiniMax/torchvision warmup |
| elapsed | 146.62 s |

source: `vllm_forward_smoke_qwen3_0p6b_5090_20260628.json`

随后尝试真实 vLLM forward + 本地 LoRA adapter：

| check | result |
|---|---:|
| base model | Qwen3-0.6B |
| adapter | Qwen3-0.6B Meow LoRA |
| `enable_lora` | true |
| LoRA backend | PunicaWrapperGPU |
| LoRA kernels | `_lora_expand_kernel` / `_lora_shrink_kernel` JIT during inference |
| final status | pass |
| elapsed | 32.81 s |

source: `vllm_forward_lora_smoke_qwen3_0p6b_meow_5090_20260628.json`

最后用 targeted metadata-driven resolver 再连一次真实 Jetson q_proj worker：

| smoke | shape | provider source | backend | elapsed | result |
|---|---|---|---|---:|---|
| targeted metadata-driven q_proj -> Jetson CUDA | rows=1, 2048 -> 2048, rank=64, block_size=1 | `edge_lora_provider` + `module_names=["q_proj"]` metadata | `cuda_real_weight_fused_xa_cublas_b` | 120.10 ms | pass |
| runtime bridge materializer -> Jetson CUDA q_proj | rows=1, 2048 -> 2048, rank=64, block_size=1 | scheduler decision materialized to `layer_names=["model.layers.0.self_attn.q_proj"]` + `edge_lora_provider` | `cuda_real_weight_fused_xa_cublas_b` | 119.67 ms | pass |
| runtime path InputBatch -> Punica -> Jetson CUDA q_proj | rows=1, 2048 -> 2048, rank=64, block_size=1 | `InputBatch.edge_lora_execution_metadata` -> `set_active_loras()` -> `LoRAMapping` -> Punica base provider resolver -> LoRA hook | `cuda_real_weight_fused_xa_cublas_b` | 117.45 ms | pass |
| real vLLM V2 LoRA forward -> fake edge provider | Qwen3-0.6B Meow LoRA, runtime-visible `qkv_proj` | `SchedulerOutput.edge_lora_execution_metadata` injected inside real V2 `execute_model()` -> `LoRAMapping` -> Punica -> LoRA hook | fake zero residual provider | 14.94 s, provider 112 calls | pass |
| fused QKV real-weight provider smoke | Qwen3-0.6B Meow layer0 `q_proj/k_proj/v_proj` fused to runtime `qkv_proj` | block-diagonal fused A/B exported as worker layout `[1024,24]` and `[4096,24]` | `cuda_real_weight_fused_xa_cublas_b` | 290.80 ms wall, residual `[7,4096]` | pass |
| real vLLM V2 LoRA forward -> Jetson CUDA qkv | Qwen3-0.6B Meow LoRA, only `model.layers.0.self_attn.qkv_proj` remote | real forward `SchedulerOutput.edge_lora_execution_metadata` -> Punica -> LoRA hook -> Jetson worker with fused qkv real weights | `cuda_real_weight_fused_xa_cublas_b` | 17.15 s, provider 4 calls | pass |
| layer-routed provider pytest | `edge_lora_providers` by full layer name | metadata resolver creates `LayerRoutedEdgeLoRAResidualProvider`; hook dispatches by `base_layer.prefix` | dummy providers | 7 edge-lora tests pass | pass |
| real vLLM V2 LoRA forward -> two Jetson qkv workers | Qwen3-0.6B Meow LoRA, `model.layers.0/1.self_attn.qkv_proj` remote | `edge_lora_providers` maps layer0->9160 and layer1->9161, each worker loads layer-specific fused qkv real weights | `cuda_real_weight_fused_xa_cublas_b` | 13.75 s, provider 8 calls | pass |
| worker-layout single module export | Qwen3-0.6B Meow layer0 `o_proj` | PEFT A `[rank,in]` transposed to worker A `[in,rank]`; B kept `[out,rank]` | A `[2048,8]`, B `[1024,8]`, scaling=2.0 | manifest saved | pass |
| real vLLM V2 LoRA forward -> Jetson qkv + o_proj | Qwen3-0.6B Meow LoRA, layer0 attention qkv and output projection remote | `edge_lora_providers` maps `qkv_proj`->9170 and `o_proj`->9171, each worker loads real layer0 weights | `cuda_real_weight_fused_xa_cublas_b` | 15.16 s, provider 8 calls | pass |
| real vLLM V2 LoRA forward -> Jetson layer0 full runtime modules | Qwen3-0.6B Meow LoRA, layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` remote | `edge_lora_providers` maps four runtime module names to four Jetson workers 9180-9183; qkv/gate_up use fused PEFT exports, o/down use single-module exports | `cuda_real_weight_fused_xa_cublas_b` | 14.21 s, provider 16 calls | pass |
| real vLLM V2 LoRA forward -> scheduler-materialized Jetson layer0 full runtime modules | Qwen3-0.6B Meow LoRA, scheduler decision `layer_ids=[0]`, modules=`qkv/o/gate_up/down` | runtime materializer expands decision to layer names and module-specific `edge_lora_providers`, then injects materialized metadata into `SchedulerOutput` | `cuda_real_weight_fused_xa_cublas_b` | 13.92 s, provider 16 calls | pass |
| real vLLM V2 LoRA forward -> scheduler-owned metadata hook | Qwen3-0.6B Meow LoRA, `SamplingParams.extra_args["edge_lora_scheduler_policy"]` | `EngineCoreRequest`/`Request` preserve policy; `Scheduler.schedule()` materializes it into `SchedulerOutput.edge_lora_execution_metadata`; no `execute_model()` metadata monkeypatch | `cuda_real_weight_fused_xa_cublas_b` | 13.42 s, provider 16 calls | pass |
| real vLLM V2 LoRA forward -> auto scheduler candidate | Qwen3-0.6B Meow LoRA, policy envelope contains `auto_candidates` | scheduler-side chooser applies latency budget 240 ms and min quality 0.9, selects `layer0_full_runtime_balanced_int8`; materializer expands to layer0 `qkv/o/gate_up/down` providers; real forward calls Jetson real-weight workers | `cuda_real_weight_fused_xa_cublas_b` | 16.81 s, provider 16 calls | pass |
| auto scheduler precision -> real INT8 wire | Qwen3-0.6B Meow LoRA, selected candidate dtype=`int8` | provider reads matched `chosen_precision=int8` from scheduler metadata, encodes activation as INT8, sends dtype_id=1 to Jetson worker, receives INT8 delta and dequantizes back to model dtype; real forward observes `request_wire_dtype=["int8"]`, `request_dtype_id=[1]` | `cuda_real_weight_fused_xa_cublas_b` | 14.62 s, provider 16 calls | pass |
| provider opt-in torch_cuda codec -> loopback | socket provider only | `codec_backend=torch_cuda` sends FP16/INT8/INT4 wire and decodes delta on CUDA tensor; provider meta records `activation_codec_backend=delta_codec_backend=torch_cuda` | loopback fake | 3 requests | pass |
| provider opt-in torch_cuda codec -> Jetson qkv | Qwen3-0.6B Meow layer0 fused qkv real weights | provider input/output tensors are CUDA; INT4 wire goes through `codec_backend=torch_cuda`; Jetson worker returns real qkv residual | `cuda_real_weight_fused_xa_cublas_b` | 4059 ms single provider call, activation bytes 3588, delta bytes 14340 | pass |
| real vLLM V2 LoRA forward -> torch_cuda provider codec | Qwen3-0.6B Meow LoRA, layer0 `qkv_proj` remote | real forward targets layer0 qkv, provider config opts into `codec_backend=torch_cuda`, chosen precision INT4; provider meta records torch_cuda activation/delta codec | `cuda_real_weight_fused_xa_cublas_b` | 14.91 s, provider 4 calls | pass |
| provider wire dtype loopback | socket provider only | one provider connection sends FP16/INT8/INT4 requests from matched metadata; loopback records dtype_id 0/1/2 and activation bytes 12/10/7 | loopback fake | 3 requests | pass |
| real vLLM V2 LoRA forward -> per-layer mixed wire | Qwen3-0.6B Meow LoRA, layer0/1 `qkv_proj` remote | same request carries `wire_dtypes_by_layer`，layer0 qkv uses INT8 wire/dtype_id=1，layer1 qkv uses INT4 wire/dtype_id=2；两个 Jetson workers 分别加载 layer-specific fused-qkv 真实权重 | `cuda_real_weight_fused_xa_cublas_b` | 20.91 s, provider 8 calls | pass |
| real vLLM V2 LoRA forward -> scheduler-owned per-layer mixed wire | Qwen3-0.6B Meow LoRA, layer0/1 `qkv_proj` remote | `wire_dtypes_by_layer` 从 `SamplingParams.extra_args["edge_lora_scheduler_policy"]` 进入 `Request`，由 `Scheduler.schedule()` materialize；无 `execute_model()` metadata monkeypatch；layer0 qkv 使用 INT8/dtype_id=1，layer1 qkv 使用 INT4/dtype_id=2 | `cuda_real_weight_fused_xa_cublas_b` | 15.84 s, provider 8 calls | pass |
| real vLLM V2 LoRA forward -> scheduler-owned layer0 multi-module mixed wire | Qwen3-0.6B Meow LoRA, layer0 `qkv/o/gate_up/down` remote | `wire_dtypes_by_module` 从 scheduler policy 展开到四个 runtime layer names；同一 request 中 qkv/gate_up 使用 INT8，o_proj 使用 INT4，down_proj 使用 FP16；四个 Jetson workers 分别加载真实 layer0 module 权重 | `cuda_real_weight_fused_xa_cublas_b` | 19.59 s, provider 16 calls | pass |
| real vLLM V2 LoRA forward -> scheduler-owned multi-module mixed wire + torch_cuda codec | Qwen3-0.6B Meow LoRA, layer0 `qkv/o/gate_up/down` remote | 同一个 scheduler policy 同时给四个 module 指定 mixed wire 与 `codec_backend=torch_cuda`；qkv/gate_up INT8，o_proj INT4，down_proj FP16；四个真实权重 Jetson workers 各 4 calls，provider meta 均记录 torch_cuda activation/delta codec | `cuda_real_weight_fused_xa_cublas_b` | 16.94 s, provider 16 calls | pass |
| real vLLM V2 multi-request forward -> scheduler-owned mixed wire + torch_cuda codec | Qwen3-0.6B Meow LoRA, 3 prompts, layer0 `qkv/o/gate_up/down` remote | 同一个 scheduler policy 应用于多请求 `LLM.generate([...])`；vLLM 将 3 个 prompt batch 到每步 hidden-state 调用中，因此不是 3 倍 RPC，而是每 token 每 module 一次调用；首步 activation payload 明显大于 decode step | `cuda_real_weight_fused_xa_cublas_b` | 14.36 s, provider 16 calls, qkv activation bytes `[23556,3076,3076,3076]` | pass |

source: `edge_lora_metadata_driven_jetson_smoke_20260628.json`, `edge_lora_runtime_bridge_jetson_verify_20260628.json`, `edge_lora_runtime_path_jetson_verify_20260628.json`, `edge_lora_runtime_metadata_materializer_verify_20260628.json`, `edge_lora_scheduler_hook_verify_20260628.json`, `edge_lora_provider_loopback_verify_20260628.json`, `edge_lora_provider_torch_cuda_codec_loopback_verify_20260628.json`, `edge_lora_provider_jetson_torch_cuda_codec_int4_smoke_20260628.json`, `vllm_forward_jetson_qkv_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json`, `vllm_forward_edge_metadata_smoke_qwen3_0p6b_meow_5090_20260628.json`, `qwen3_meow_layer0_fused_qkv_manifest_20260628.json`, `qwen3_meow_layer1_fused_qkv_manifest_20260628.json`, `qwen3_meow_layer0_o_proj_manifest_20260628.json`, `qwen3_meow_layer0_gate_up_proj_manifest_20260628.json`, `qwen3_meow_layer0_down_proj_manifest_20260628.json`, `edge_lora_provider_jetson_qwen3_fused_qkv_smoke_20260628.json`, `vllm_forward_jetson_qkv_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_jetson_qkv_multilayer_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_jetson_qkv_multilayer_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_qkv_multilayer_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_jetson_qkv_o_proj_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_jetson_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_materialized_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_auto_scheduler_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`

**进一步说明。** 这一步证明 provider 不只可以连 loopback fake worker，也能由 scheduler-style metadata 自动解析出来，并且只在 materialized metadata 命中的 LoRA module 上连接真实 Jetson CUDA worker；真实 Qwen2.5-3B GSM8K layer0 q_proj adapter weight 能通过 targeted metadata-driven path 返回 residual。新增 runtime bridge verifier 覆盖 scheduler decision -> materializer -> layer/module targeting -> provider resolver -> Jetson real q_proj residual；新增 runtime-path verifier 进一步把真实 `InputBatch`、`set_active_loras()`、`LoRAMapping`、Punica base provider resolver 和 LoRA hook 串起来再调用 Jetson。新增 pytest 则证明 metadata plumbing 已经进入真实 `GPUModelRunner._update_states`、`LoRAModelRunnerMixin.set_active_loras()`、`LoRAMapping`、Punica base provider resolver 和 LoRA hook 单元边界。5090 现在已能 import `vllm._C`，真实 Qwen3-0.6B base forward 和本地 LoRA forward 已通过；随后 fake-provider smoke 证明在真实 vLLM V2 LoRA forward 内注入 scheduler metadata 后，metadata 能到 Punica/LoRA hook，并在 Qwen3 runtime-visible `qkv_proj` 层触发 provider。再往后把 provider 换成真实 Jetson CUDA worker：先把 PEFT 语义上的 `q_proj/k_proj/v_proj` 合成为 runtime `qkv_proj` 的 block-diagonal LoRA 权重，A/B 形状为 `[1024,24]` 和 `[4096,24]`，scaling=2.0；provider-level smoke 返回 `[7,4096]` residual；真实 vLLM V2 forward 可 target `model.layers.0.self_attn.qkv_proj` 并触发 4 次 Jetson CUDA RPC。随后新增 `LayerRoutedEdgeLoRAResidualProvider`，允许 metadata 用 `edge_lora_providers` 按完整 layer name 指向不同 worker；多层 smoke 中 layer0->9160、layer1->9161，两个 Jetson worker 分别加载 layer-specific fused qkv 权重，真实 forward 中两层各触发 4 次，backend 均为 `cuda_real_weight_fused_xa_cublas_b`。本轮继续补了 worker-layout 单 module 导出，把 PEFT A `[rank,in]` 转成 CUDA worker A `[in,rank]`，并用 layer0 `o_proj` 真实权重完成 forward：`qkv_proj` 走 9170，`o_proj` 走 9171，两者各 4 次 RPC，backend 仍为 `cuda_real_weight_fused_xa_cublas_b`。之后补上 MLP-side runtime modules：`gate_proj/up_proj` 合成为 runtime `gate_up_proj`，`down_proj` 走单 module export；真实 forward 中 layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 分别路由到 9180-9183，四个 module 各 4 次 RPC，总计 16 次 provider call，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`。再把这条链路从“手写最终 metadata”推进到“scheduler decision -> materializer -> SchedulerOutput”：materializer 支持 per-module/per-layer provider routing，能把 `layer_ids=[0]` 和四个 runtime module 展开成具体 `layer_names` 与 module-specific `edge_lora_providers`；真实 forward 再次触发 16 次 Jetson real-weight CUDA RPC。随后继续前移 metadata 生成点：`SamplingParams.extra_args["edge_lora_scheduler_policy"]` 进入 `EngineCoreRequest`/`Request`，由 `Scheduler.schedule()` 调用 materializer 写入 `SchedulerOutput.edge_lora_execution_metadata`，真实 forward 不再 monkeypatch `execute_model()` 做 metadata 注入，仍触发 16 次 Jetson real-weight CUDA RPC。随后在 scheduler hook 中加入 `auto_candidates` 选择：给定 latency budget、quality threshold 和候选 policy，scheduler 先选出 `layer0_full_runtime_balanced_int8`，再 materialize 到四个 Jetson real-weight worker；provider 根据命中的 `chosen_precision=int8` 把 activation 编码为 INT8 wire，向 worker 发送 dtype_id=1，并把 INT8 delta 反量化回模型 dtype。接着补上 scheduler-owned `wire_dtypes_by_layer`：同一个真实 vLLM request 里，policy 从 `SamplingParams.extra_args` 进入 `Request`，由 `Scheduler.schedule()` materialize；layer0 `qkv_proj` 发送 INT8 wire/dtype_id=1，layer1 `qkv_proj` 发送 INT4 wire/dtype_id=2；provider calls=8，backend 全为 `cuda_real_weight_fused_xa_cublas_b`，activation/delta bytes 按 INT8/INT4 如预期变化。最新一步把 mixed wire 从两层 qkv 扩到同一层多 runtime modules：`wire_dtypes_by_module` 由 scheduler policy 展开到 layer0 `qkv/o/gate_up/down`，其中 qkv/gate_up 为 INT8，o_proj 为 INT4，down_proj 为 FP16；四个 Jetson workers 分别加载真实 layer0 module 权重，provider calls=16，dtype_id 分别为 1/2/1/0，证明 mixed wire 已经不只是跨层 qkv，而能覆盖真实 adapter 的多 module shape。随后补充多请求真实 forward：同一个 scheduler policy 跑 3 个 prompts 时，vLLM 将请求合并成 batched hidden-state，因此 provider call 仍是 16 次，而不是 48 次；首步 qkv activation payload 为 23556 bytes，后续 decode step 为 3076 bytes，说明请求数主要体现在 batched rows/payload，而不是 RPC 数量线性放大。当前仍不是全层 remote LoRA，auto candidate 也还是由离线 cost/quality evidence 提供；provider 侧 FP16/INT8/INT4 pack/decode 已打通，但仍是 Python/CPU 原型，后续需要换成 fused CUDA/C++ encode/decode，并补 request-rate/concurrency sweep 与 persistent multi-connection worker。

## 16. 当前已经支持的结论

现在比较稳的结论是：

1. naive per-layer remote LoRA 在 cloud-edge RTT 下不可行。
2. block-wise remote execution 是必要条件。
3. Jetson 可以承担 LoRA residual compute，当前主瓶颈不是单个 LoRA GEMM。
4. FP16/INT8/INT4 是 latency-quality-payload tradeoff，不能固定单一 precision。
5. INT4 慢主要来自 naive unpack/decode，不是低比特本身必然慢。
6. low-bit wire precision 需要 CUDA/C++ fused codec + compute。
7. mixed precision 必须和 grouped/fused backend 一起设计，否则 segment overhead 会吃掉收益。
8. LoRA layer/block placement 影响质量；200 条 generated GSM8K-style 已补强 precision 证据，但官方/更难 benchmark 和 per-layer sensitivity 还需要补。
9. adapter cache 和 multi-LoRA batching 是高负载 serving 的必要组件。
10. 真实 q/o-style adapter weights 不改变当前 CUDA worker 性能结论；真实 `down_proj` 非方阵 module 已能通过 persistent worker replay。
11. 真实 adapter module cost 已能聚合成 layer/block-level cost model，说明 module 聚合必要，但 full 36-layer remote 仍然太重。
12. runtime scheduler 已从 trace-level 推进到逐请求状态机，并通过 vLLM decode-loop probe 明确了 scheduler output、input batch mapping 和 LoRA layer hook 的边界。
13. vLLM core 中已经有 optional `edge_lora_execution_metadata` plumbing，可以把每步 scheduler decision 传到 `InputBatch`、`LoRAMapping` 和 Punica wrapper；runtime materializer 可以把 block policy 展开成 per-layer/per-module hook metadata，并可生成 module-specific `edge_lora_providers`；LoRA linear residual 边界已有 provider hook，metadata-driven resolver 可以从 scheduler-style metadata 创建/复用 socket provider，layer/module targeting 能避免所有 LoRA linear 都触发 RPC；该链路已通过 pytest/verify 覆盖到 `EngineCoreRequest`/`Request` policy preservation、`Scheduler.schedule()` materialization、`GPUModelRunner._update_states`、`set_active_loras`、Punica base、materializer routed providers 和 LoRA hook，并已通过 runtime-path smoke 串起 `InputBatch`、`LoRAMapping`、Punica provider resolver、LoRA hook、真实 Jetson CUDA worker 和真实 q_proj adapter weight；最新真实 vLLM V2 LoRA forward smoke 已经能在真实 forward 中 target layer0/1 runtime `qkv_proj`，也能由 scheduler-owned policy materialize 后 target layer0 `qkv_proj/o_proj/gate_up_proj/down_proj`，并通过 layer-routed provider 调用多个 Jetson real-weight CUDA workers 返回 residual；auto candidate 选择也已进入 scheduler hook，能在真实 forward 中选择 `balanced_int8` 候选，并让 provider 按 `chosen_precision` 发出真实 INT8 wire；`wire_dtypes_by_layer` 已从 `SamplingParams.extra_args` 经 `Scheduler.schedule()` 进入真实 forward，支持同一 request 内 layer0 INT8、layer1 INT4 的 scheduler-owned per-layer mixed wire；`wire_dtypes_by_module` 也已在 layer0 四个 runtime modules 上验证 qkv/gate_up INT8、o INT4、down FP16；provider 侧新增 opt-in `codec_backend=torch_cuda`，已在 loopback、真实 Jetson qkv provider、真实 vLLM qkv forward，以及 scheduler-owned layer0 四 module mixed-wire forward 中通过验证；多请求真实 forward 已证明 vLLM 会把 prompt batch 聚合成每步每 module 一次 provider call，利用率优化应看 batched rows、payload、worker 并发和 request-rate tail。
14. 最终需要 unified scheduler，把 dtype、wire layout、cache、batching、quality sensitivity 和 network profile 联合建模。

## 16.5 最终目标：逼近 hot-cache cloud，超过 cache-limited cloud

**为什么重新定义目标。** 只说“比 cloud 快”不够精确，因为 cloud 有两种完全不同的状态：

- 如果所有 LoRA adapter 都已经常驻 5090 显存，并且请求一直命中热缓存，那么 all-cloud 是理想 raw latency 上界。
- 如果一个服务要面对 10/50/100 个甚至更多 adapter，而云侧只能缓存其中一部分，那么 all-cloud 会遇到 adapter load/unload、显存占用和多租户 tail latency 问题。

因此当前 topic 的最终目标应表述为：

> 通过 partial placement、mixed precision wire、edge adapter cache、multi-request batching 和 online scheduler，逼近 all-cloud hot-cache 性能；在 cloud cache-limited、多 adapter、hot/cold switching 的真实场景中，超过 cache-limited all-cloud，同时保留 edge-owned adapter 的隐私和部署优势。

**怎么测。** 本轮新增了 OpenAI-compatible vLLM serving benchmark：

- 在 5090 上启动真实 vLLM server，base model 为 Qwen3-0.6B，开启 dynamic LoRA。
- benchmark client 发送 streaming completions，记录 TTFT、TPOT、E2E latency、throughput、SLO、adapter load/unload path、cloud resident LoRA 数量、cloud adapter memory 和 privacy exposure。
- workload 使用 Zipf adapter sampling，先用 3 个真实 animal LoRA 做 smoke。
- `all_cloud_hot` 预加载所有 adapter，模拟热缓存云端。
- `all_cloud_cache_limited` 限制 cloud cache slots，并通过 `/v1/load_lora_adapter` 和 `/v1/unload_lora_adapter` 模拟云端 LRU。
- `ours_edge_owned_placeholder` 不把 adapter 常驻云端，用于先确认 cloud-side 指标口径；它还不是完整 hybrid compute。

**真实 smoke 结果。**

| mode | completed | p95 TTFT | p99 TTFT | p95 TPOT | adapter load events | cloud resident LoRAs | privacy exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache warm | 12/12 | 38.58 ms | 38.60 ms | 6.39 ms | 0 | 3 | 1.0 |
| all-cloud cache-limited, slots=1 | 12/12 | 215.25 ms | 217.57 ms | 6.41 ms | 5 | 1 | 1.0 |
| ours edge-owned placeholder | 12/12 | 39.55 ms | 41.97 ms | 5.95 ms | 0 | 0 | 0.0 |

source: `real_serving_smoke_hot_a3_r2_warm_20260629.json`,
`real_serving_smoke_cache_limited_a3_r2_20260629.json`,
`real_serving_smoke_ours_edge_owned_a3_r2_20260629.json`.

**结果说明什么。** hot-cache cloud 非常快，当前 warm p95 TTFT 约 38.6 ms；这说明最终系统至少要接近这个上界。另一方面，cloud cache 受限后，即使只有 3 个 adapter、cache slots=1，动态 load/unload 也把 p95 TTFT 拉到 215.3 ms，p95 adapter load path 约 183.6 ms。这支持了最终目标中的关键判断：our 的机会不是在理想热缓存 cloud 上凭空赢，而是在多 adapter/cache-limited 的真实 serving 压力下，通过 edge-owned cache、prefetch、partial/mixed placement 和 batching 避开 cloud adapter tail。

**继续扩大到 10 adapters。** 为了更贴近“多 adapter + request-rate sweep”的最终目标，本轮进一步跑了 10 个逻辑 adapter、Zipf alpha=1.1、request rate=2/6/10 req/s、每组 60 请求的真实 vLLM serving sweep。

| mode | req/s | p95 TTFT | p99 TTFT | p95 TPOT | SLO | load events | cloud LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 2 | 37.79 ms | 44.60 ms | 4.94 ms | 100.0% | 0 | 10 | 1.0 |
| all-cloud cache-limited | 2 | 371.29 ms | 383.85 ms | 5.52 ms | 48.3% | 42 | 2 | 1.0 |
| ours edge-owned placeholder | 2 | 33.95 ms | 41.21 ms | 4.30 ms | 100.0% | 0 | 0 | 0.0 |
| all-cloud hot-cache | 6 | 46.91 ms | 50.74 ms | 5.64 ms | 100.0% | 0 | 10 | 1.0 |
| all-cloud cache-limited | 6 | 376.37 ms | 379.17 ms | 5.99 ms | 28.3% | 44 | 2 | 1.0 |
| ours edge-owned placeholder | 6 | 43.14 ms | 44.57 ms | 4.58 ms | 100.0% | 0 | 0 | 0.0 |
| all-cloud hot-cache | 10 | 46.34 ms | 50.03 ms | 6.28 ms | 100.0% | 0 | 10 | 1.0 |
| all-cloud cache-limited | 10 | 375.30 ms | 378.29 ms | 5.08 ms | 48.3% | 42 | 2 | 1.0 |
| ours edge-owned placeholder | 10 | 44.58 ms | 49.01 ms | 5.78 ms | 100.0% | 0 | 0 | 0.0 |

source: `real_serving_a10_request_rate_sweep_summary_20260629.md`.

这一步的关键信息更明确：hot-cache cloud 在 10 adapter 下仍然保持 38-47 ms p95 TTFT，是强上界；cache-limited cloud 在 slots=2 时 cache hit 只有 26.7%-30.0%，触发 42-44 次 adapter load，p95 TTFT 稳定被拉到 371-376 ms，SLO 降到 28.3%-48.3%；edge-owned placeholder 的 cloud-side path 则接近 hot-cache cloud，同时 cloud resident LoRAs=0。这个结果已经是最终目标的第一组真实 serving evidence，但还不是最终系统 evidence，因为 placeholder 尚未执行真实 edge LoRA residual。

**继续扩大到 50/100 adapters。** 随后把 adapter catalog 扩展到 50/100，request rate=6/10 req/s，每组 80 请求。当前 50/100 adapters 是逻辑 alias，底层复用三个已下载 Qwen3 animal LoRA 路径；它可以压测 vLLM dynamic LoRA serving/cache/catalog 行为，但不是 distinct-adapter 质量 benchmark。

| adapters | mode | req/s | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cloud LoRAs | privacy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | all-cloud hot-cache | 6 | 235.67 ms | 252.34 ms | 4.81 ms | 88.8% | 50 | 1.0 |
| 50 | all-cloud cache-limited | 6 | 384.37 ms | 547.84 ms | 23.01 ms | 61.3% | 8 | 1.0 |
| 50 | ours edge-owned placeholder | 6 | 43.12 ms | 46.71 ms | 4.52 ms | 100.0% | 0 | 0.0 |
| 50 | all-cloud hot-cache | 10 | 233.44 ms | 308.68 ms | 11.84 ms | 93.8% | 50 | 1.0 |
| 50 | all-cloud cache-limited | 10 | 358.23 ms | 397.77 ms | 29.40 ms | 63.7% | 8 | 1.0 |
| 50 | ours edge-owned placeholder | 10 | 43.82 ms | 47.68 ms | 5.18 ms | 100.0% | 0 | 0.0 |
| 100 | all-cloud hot-cache | 6 | 523.06 ms | 532.28 ms | 19.44 ms | 50.0% | 100 | 1.0 |
| 100 | all-cloud cache-limited | 6 | 275.13 ms | 417.65 ms | 16.06 ms | 71.2% | 8 | 1.0 |
| 100 | ours edge-owned placeholder | 6 | 40.00 ms | 45.54 ms | 4.30 ms | 100.0% | 0 | 0.0 |
| 100 | all-cloud hot-cache | 10 | 541.51 ms | 665.12 ms | 52.10 ms | 38.8% | 100 | 1.0 |
| 100 | all-cloud cache-limited | 10 | 366.52 ms | 393.68 ms | 33.31 ms | 60.0% | 8 | 1.0 |
| 100 | ours edge-owned placeholder | 10 | 45.15 ms | 46.94 ms | 5.17 ms | 100.0% | 0 | 0.0 |

source: `real_serving_a50_a100_request_rate_sweep_summary_20260629.md`.

这一步出现了新的系统现象：adapter catalog 变大后，all-cloud hot-cache 本身也不再保持 10-adapter 时的 40 ms 级 p95。50 adapters 下 hot-cache p95 TTFT 已到 233-236 ms，100 adapters 下到 523-542 ms；cache-limited all-cloud 仍有 adapter miss tail；而 edge-owned placeholder 的 cloud-side path 仍保持 40-45 ms p95、SLO 100%、cloud resident LoRAs=0。这个结果说明 large-catalog all-cloud 不只是有隐私和显存问题，也可能有 serving tail；但最终 claim 仍必须等真实 edge LoRA residual path 接入后再下结论。

**补充 hot/cold switching。** 为了不只依赖 Zipf 分布，本轮给 benchmark client 增加了 `--workload hot_cold`，并跑了 100 adapters、request rate=10 req/s 的热点迁移：10% adapters 为当前 hot set，85% 请求打到 hot set，每 20 个请求切换一次 hot set。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | SLO | cache hit | cloud LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 51.2% | 100.0% | 100 | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 46.2% | 47.5% | 8 | 1.0 |
| ours edge-owned placeholder | 42.56 ms | 45.05 ms | 4.43 ms | 5.13 ms | 100.0% | 100.0% | 0 | 0.0 |

source: `real_serving_hotcold_a100_r10_summary_20260629.md`.

这一步补齐了目标里的“hot/cold 切换”请求分布。结果说明 large-catalog all-cloud 在热点迁移下 tail 更明显：hot-cache cloud p95 TTFT 到 749.92 ms，cache-limited cloud p95 TTFT 到 480.75 ms，而 edge-owned placeholder 仍维持约 42.56 ms p95 和 100% SLO。这里仍然不能过度解释为“load path 是唯一原因”，因为 hot-cache cloud 也慢；更稳的解释是 large-catalog multi-LoRA serving 在热点迁移下会产生明显 tail，edge-owned adapter 设计可以绕开云侧 adapter catalog/cache 压力。

**从 placeholder 推进到 edge-cost ours。** 为了减少 `ours placeholder` 的乐观性，本轮在同一 hot/cold 100-adapter workload 上给 ours 注入 edge LoRA residual 成本。`current measured` 使用 162.66 ms TTFT cost，来自 cloud-weakness proxy 中 current measured 相对 hot cloud 的 remote overhead；`optimized target` 使用 71.45 ms TTFT cost，来自 grouped CUDA mixed replay 的 mean RTT。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | SLO | edge TTFT cost | cloud LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 51.2% | 0.00 ms | 100 | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 46.2% | 0.00 ms | 8 | 1.0 |
| ours edge-cost current | 207.30 ms | 217.16 ms | 4.56 ms | 5.24 ms | 75.0% | 162.66 ms | 0 | 0.0 |
| ours edge-cost optimized | 118.64 ms | 124.82 ms | 5.14 ms | 5.95 ms | 100.0% | 71.45 ms | 0 | 0.0 |

source: `real_serving_hotcold_a100_r10_ours_edgecost_summary_20260629.md`.

这个结果说明：即使把 edge residual 成本计入，hot/cold large-catalog 场景下 ours 仍然明显低于 all-cloud tail。current measured 版本 p95 TTFT 比 hot-cache cloud 低 542.62 ms，比 cache-limited cloud 低 273.44 ms；optimized target 版本 p95 TTFT 为 118.64 ms，SLO 100%。但这仍是 cost-injection benchmark，不是完整在线 Jetson residual serving；下一步要把成本注入替换为真实 online edge residual path。

**补上 edge cache/prefetch 口径。** 为了覆盖目标中的 `our edge cache/prefetch`，benchmark client 继续增加 `--simulate-edge-cache`、`--edge-prefetch-all` 和 `--edge-adapter-load-ms`。同一 hot/cold 100-adapter workload 下，edge residual 使用 optimized target 71.45 ms，edge cache miss 使用 Jetson 128MB adapter cache bench 的 p95 load 32.27 ms。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cache hit | cloud loads | edge loads | cloud LoRAs | edge LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 51.2% | 100.0% | 0 | 0 | 100 | 0 | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 46.2% | 47.5% | 42 | 0 | 8 | 0 | 1.0 |
| ours edge prefetch-all | 118.00 ms | 125.41 ms | 4.55 ms | 100.0% | 100.0% | 0 | 0 | 0 | 100 | 0.0 |
| ours edge cache-limited | 143.22 ms | 145.46 ms | 4.32 ms | 100.0% | 46.2% | 0 | 43 | 0 | 8 | 0.0 |

source: `real_serving_hotcold_a100_r10_edge_cache_summary_20260629.md`.

这一步的意义是把“edge-owned adapter 常驻或本地缓存”变成可重复指标：prefetch-all 代表用户本地 100 个 adapters 常驻 Jetson；edge-cache-limited 代表 Jetson 只缓存 8 个 adapters，miss 时按实测 p95 load 加惩罚。结果显示即使 edge cache hit rate 只有 46.2%，ours p95 TTFT 也只有 143.22 ms，仍低于 all-cloud hot/cold tail，并且 cloud LoRAs=0、privacy exposure=0。限制同样明确：这仍是 measured-cost simulation，还不是完整在线 Jetson residual serving。

**还缺什么。** 这仍然只是 smoke，不是最终结论。下一步要把 `ours_edge_owned_placeholder` 替换为真实 hybrid residual path，跑 10/50/100 adapters、Zipf/hot-cold 分布、request-rate sweep、Jetson adapter cache/prefetch，并和 all-cloud hot-cache、all-cloud cache-limited、all-edge full-model 同时比较 p95/p99、SLO、throughput、GPU memory、adapter transfer/load cost、privacy exposure 和能耗。

## 17. 当前不能过度 claim 的地方

需要谨慎的地方：

- 还不能说系统已经完整集成 vLLM decode loop；当前真实 vLLM V2 LoRA forward 已能用 scheduler-owned metadata 调用 Jetson CUDA workers，并已覆盖 layer0 的 `qkv_proj/o_proj/gate_up_proj/down_proj` 四个 runtime LoRA modules，也能从 `auto_candidates` 中选择一个满足约束的候选 policy，让 provider 按 `chosen_precision` 发出 INT8 wire，并在 layer0/1 qkv 上验证 scheduler-owned per-layer INT8/INT4 mixed wire，在 layer0 四 module 上验证 INT8/INT4/FP16 per-module mixed wire；provider-side codec 已有独立 CUDA 上限 benchmark，并已接入 opt-in `torch_cuda` provider fast path，且能和 scheduler-owned multi-module mixed wire 及多请求 batched forward 同时工作；但它还不是 C++/CUDA extension 或 production fused path，另外还没有全层 remote LoRA、在线候选生成、request-rate/concurrency sweep，以及按 precision/block/batch/cache 的完整动态 scheduler。
- 不能把 `all_edge_full_model` 简化成“放不下”；1.5B/3B/7B base+LoRA 已在 64GB Jetson 上跑通；但 7B Jetson 输出质量、batch/concurrency、KV cache 和功耗还需要继续实测。
- 还不能说 INT4 一定优于 INT8；它取决于网络、codec、quality sensitivity 和 backend。
- 还不能说 quality-aware placement 已经完全证明；目前支持“需要 profiling”，200 条 generated GSM8K-style 已补强 precision 证据，但还缺官方/更难 benchmark 和 per-layer sensitivity。
- 还不能把当前 per-block mixed plan 等同于最终 scheduler；它还没有接真实 top-k/leave-one-out quality sensitivity。
- 还不能说完整真实 adapter 已经在 persistent worker 中跑通；目前 q/o-style 方阵和 `down_proj` 非方阵已接入，但还没按完整 adapter manifest 串起所有 module。

## 18. 下一步最小闭环

阶段收束版摘要见 `current_goal_stage_summary_20260629.md`。

按优先级建议这样推进：

| 优先级 | 目标 | 当前状态 | 下一步 |
|---|---|---|---|
| P0 | 稳定 grouped/direct encode RTT | 已完成稳定窗口重跑 | 作为证据保留，不继续单独深挖 |
| P1 | per-layer/per-block mixed wire | block4/block8 replay 已完成；真实 vLLM scheduler-owned path 已验证 layer0/1 qkv INT8/INT4，以及 layer0 多 module INT8/INT4/FP16 mixed wire；provider-side CUDA codec 上限已完成独立 bench，并已有 opt-in `torch_cuda` provider fast path；两者已在同一真实 forward 中组合通过 | 扩展到更多层，并把 `torch_cuda` 原型升级为 C++/CUDA extension 或 fused production codec |
| P2 | 真实 adapter weights | q_proj/down_proj remote replay 完成，layer0 七 module full suite 完成，block cost model 完成 | 接入 scheduler 的真实 module-shape cost |
| P3 | quality benchmark 扩大 | manifest runner 已完成 8 policy/50 prompts，并完成 200 条 generated GSM8K-style 扩展 | 换官方/更难 GSM8K/math prompts 和更难 CSC |
| P4 | all-edge baseline | 1.5B/3B/7B base/base+LoRA 已完成 Jetson all-edge vs 5090 all-cloud 对照；证明容量不是主要瓶颈，Jetson 本地 full LoRA TPOT/吞吐明显弱于 5090 | 继续补 7B BF16/vLLM/质量复核、batch/concurrency、KV cache 和功耗 |
| P5 | runtime scheduler | metadata plumbing、provider hook、scheduler-owned policy、auto candidate 选择、`chosen_precision` -> INT8 wire、真实 vLLM V2 forward -> Jetson layer0 full runtime modules、多请求 batched forward 已完成 | 扩展到更多层/全层，把 provider-side Python pack/decode 换成 fused CUDA/C++ encode/decode，再接入 batch/cache/network-aware scheduler、persistent multi-connection worker 并做 request-rate sweep |

## 19. 一句话主线

当前所有实验收敛成一句话：

> Edge-owned Multi-LoRA serving 的主要挑战不是 LoRA residual compute，而是 cloud-edge remote execution 中 communication granularity、low-bit wire codec、quality-sensitive placement、adapter cache、multi-LoRA batching 和 runtime scheduler 的联合优化。

## 20. 最终目标重新收束

用户最新确认的最终目标是：

> 通过 partial/mixed/cache/batch scheduler 去逼近 cloud 性能，同时保留 edge-owned adapter 的隐私和部署优势；性能要和 cloud 差不多，或者在真实弱点场景里比 cloud 更好。

这个目标需要把 cloud baseline 分成两种来看：

| cloud baseline | 含义 | 我们的目标 |
|---|---|---|
| all-cloud hot-cache | base 和所有 adapters 都常驻云端，理想性能上界 | 尽量逼近 |
| all-cloud cache-limited / large-catalog / hot-cold switching | 多 adapter、多租户、云侧显存/adapter catalog 管理受限的真实场景 | 在 p95/p99、SLO、cloud memory、adapter privacy 上超过 |

按这个口径，当前实验链条可以这样理解：

1. all-edge baseline 已补：Jetson 64GB 能放下 1.5B/3B/7B base+LoRA，所以 hybrid 的动机不是“边端放不下”，而是“adapter 留在 edge，同时借 cloud base 算力提升性能”。
2. all-cloud hot-cache 很强：10-adapter Zipf 下 p95 TTFT 仍约 38-47 ms，所以它是 raw latency 上界。
3. all-cloud 在多 adapter/large catalog/hot-cold 下会出现 tail：100-adapter hot/cold 下 hot-cache p95 TTFT 749.92 ms，cache-limited p95 TTFT 480.75 ms。
4. ours placeholder/cost-injection/edge-cache simulation 显示方向可行：计入 optimized edge residual cost 与 edge cache 后，100-adapter hot/cold 下 ours p95 TTFT 约 118-143 ms，SLO 100%，cloud LoRAs=0，privacy exposure=0。
5. 真实 online residual path 已最小闭环跑通：真实 vLLM V2 forward 通过 scheduler policy 调用 Jetson 4 个 CUDA real-weight workers，layer0 四个 module 使用 INT8/INT4/FP16 mixed wire，provider-side trace 记录 20 次调用，覆盖 batched prefill + 4 decode steps。

最新真实 online residual smoke 的关键结果：

| 指标 | 数值 |
|---|---:|
| result file | `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json` |
| status | pass |
| prompts | 3 |
| decode tokens | 4 |
| modules | qkv/o/gate_up/down |
| provider calls | 20 |
| calls per module | 5 |
| wire dtype | qkv INT8, o INT4, gate_up INT8, down FP16 |
| backend | `cuda_real_weight_fused_xa_cublas_b` |
| codec backend | `torch_cuda` |

这里 20 次调用来自 `(1 prefill + 4 decode) * 4 modules`。这个结果很重要，因为它说明多请求不是简单地按请求数重复 RPC，而是由 vLLM batch 成 hidden-state provider call；后续优化要围绕 batched rows、payload、worker 并发和 tail 展开。

所以当前最准确的阶段结论是：

> 我们已经证明了最终系统的最小真实路径：scheduler-owned policy 可以在真实 vLLM forward 中把 edge-owned LoRA residual 以 mixed precision wire 路由到 Jetson CUDA worker；同时，真实 serving/simulation 结果说明 all-cloud 在多 adapter、cache-limited、large-catalog 和 hot/cold switching 下有明显 tail，our 的 partial/mixed/cache/batch scheduler 有机会接近 hot-cache cloud，并超过这些更真实的 all-cloud 弱点 baseline。

但还不能把最终目标说成完全完成。剩余关键一步是把当前 online residual smoke 扩展成 persistent multi-connection request-rate serving：同样跑 10/50/100 adapters、Zipf/hot-cold、不同 request rate，并把 `ours placeholder/cost-injection` 替换成真实 Jetson residual path。

为了让这一步的证据更容易阅读，新增了一个短桥接摘要：

- `real_serving_hotcold_a100_r10_online_residual_evidence_20260629.md`
- `real_serving_hotcold_a100_r10_online_residual_evidence_20260629.json`

它把 100-adapter hot/cold serving baseline、ours edge cache/cost simulation 和真实 online residual smoke 放在一起。关键数字是：真实 online trace 有 20 条 provider-side 调用记录，总 server compute 16.85 ms；prefill 四模块 compute 8.28 ms；decode 四模块 compute 均值 2.14 ms、p95 2.33 ms。这个数字进一步支撑“Jetson LoRA residual compute 不是主要瓶颈”，但桥接摘要也明确标注：full our request-rate benchmark with real residual 仍是 remaining。

随后又补了一个工程闭环：`remote_lora_block_persistent_cuda_server.cu` 增加 `--max-connections`，并在 Jetson 编译出 `remote_lora_block_persistent_cuda_server_multiaccept`。`remote_lora_cuda_worker_multiaccept_summary_20260629.md/json` 显示 synthetic protocol smoke 能连续服务 2 个连接、6 个请求；真实 Meow layer0 的 qkv/o/gate_up/down 四个 worker 也都连续接受 2 次连接，并且第二轮 vLLM real-weight residual smoke 仍然 pass。这个结果解决的是 worker 生命周期问题，不是最终 request-rate；它把下一步从“每轮重启 worker 的 smoke”推进到“可以做 persistent multi-connection request-rate harness”。

再往前推进一步，新增 `vllm_edge_residual_repeated_generate_summary_20260629.md/json`：只初始化一次 vLLM engine，连续 6 轮调用 `generate`，每轮 3 prompts、4 decode tokens，同一组 Jetson real-weight CUDA workers 产生 120 条 provider trace。结果是 status=pass，每轮 provider calls=20；但 mean generate 仍为 5732.50 ms、p95 generate 为 6123.29 ms，而 excluding first 的 steady server compute 只有 10.40 ms/round。这个结果很关键：它进一步证明真实 residual path 可重复运行且 Jetson compute 很小，同时也阻止我们过度 claim 当前真实 hybrid 已经接近 cloud serving。要真正证明最终目标，还需要把这个路径做成 serving/request-rate harness，并解决 vLLM eager path、remote synchronization、provider/client codec 和 batching 的尾延迟。

随后补了 `vllm_local_vs_edge_repeated_diagnosis_20260629.md/json` 来定位秒级问题。local-LoRA repeated baseline 在同样 6 rounds、3 prompts、4 decode tokens、eager mode 下 mean generate 只有 370.51 ms、p95 523.79 ms；edge residual repeated generate mean 6276.36 ms、p95 8715.88 ms。新增的 provider client-side roundtrip trace 显示：120 次 provider call 的 roundtrip total 为 29646.73 ms，mean 247.06 ms，p95 960.58 ms，而 edge total server compute 只有 67.94 ms。这个诊断把瓶颈指向串行细粒度 RPC，而不是 Jetson compute。所以下一步不能直接用当前真实 path 跑 100-adapter request-rate 然后得出悲观结论，而应该先减少 provider roundtrip 次数，再进入 serving-level request-rate harness。

接着专门验证了“直接并行四个 module RPC 是否足够”。新增 `remote_lora_module_parallelism_probe.py`，从 5090 直接打 Jetson 9210-9213 四个 CUDA worker，使用 synthetic weights 但保持 Qwen3-0.6B Meow layer0 的真实 module shape 和 mixed wire dtype：`qkv_proj=INT8`、`o_proj=INT4`、`gate_up_proj=INT8`、`down_proj=FP16`。结果见 `remote_lora_module_parallelism_probe_summary_20260629.md/json`：decode-like rows=3 时 sequential mean wall 为 438.85 ms，parallel 为 555.62 ms，speedup 只有 0.790x；prefill-like rows=23 时 sequential mean wall 为 4051.10 ms，parallel 为 4203.50 ms，speedup 0.964x。这个负向结果说明，当前 socket/overlay/worker 模型下 naive module-level parallel dispatch 不是主优化路径；真正要做的是 grouped/coalesced RPC，把多个 module segment 打包到一次 provider operation 中，减少请求头、socket 往返、encode/decode 和 response handling 的重复开销。

为了把 grouped/coalesced 这条路量化，又新增 `build_coalesced_rpc_projection.py`。它读取真实 repeated-generate trace，把当前每轮 20 次 provider call 视为 5 个 step × 4 个 module，并投影成每个 step 1 次 coalesced provider operation。结果见 `coalesced_rpc_projection_20260629.md/json`：当前 edge residual repeated generate mean 为 6276.36 ms、p95 为 8715.88 ms；如果只按每 step 最大 RTT 合并，mean 约 2510.78 ms；如果用已有 CUDA grouped replay 的 batch=8 mean RTT 71.45 ms 作为 anchor，mean 约 727.76 ms、p95 约 881.05 ms；如果用 batch=8 p95 anchor，则 mean 约 949.99 ms、p95 约 1103.28 ms。这个结果不是实现完成，而是说明：把 20 次 provider roundtrip 降到 5 次，理论上足够把真实 edge path 从多秒级拉回接近 local/cloud 的区间。

随后做了一个最小协议 probe：`remote_lora_coalesced_proxy_probe.py`。5090 只发一帧给 Jetson Python proxy，proxy 在 Jetson 本地把 qkv/o/gate_up/down 四个子请求转发给 9210-9213 CUDA worker，再合并 response 返回。这个 probe 验证了一帧多 module segment 协议可跑通，但性能上没有赢：rows=3 时 direct sequential mean 463.88 ms，proxy 538.57 ms；rows=23 时 direct 4106.76 ms，proxy 4148.58 ms，只有 p95 略好。这个结果进一步把下一步收窄为：不能停在 Python proxy，也不能只 parallel dispatch；必须做 C++/CUDA coalesced multi-module worker，在同一个 worker 进程内解析多个 module segment、执行 decode + xA + B + encode，并一次返回 grouped response。

随后把这个协议真正下沉进 `remote_lora_block_persistent_cuda_server.cu`：新增 `dtype_id=6`，一个外部 request 可携带 qkv/o/gate_up/down 四个不同 shape segment，由同一个 C++/CUDA worker 顺序执行并返回 grouped response。第一次实现复用一个 generic `Buffers`，rows=3 direct mean 486.02 ms、C++ coalesced 556.72 ms；rows=23 direct 4086.02 ms、C++ coalesced 4223.28 ms。随后又补 per-segment buffer pool，避免不同 module shape 之间反复 realloc，结果仍没有赢：rows=3 direct 473.03 ms、buffer-pool 575.19 ms；rows=23 direct 4094.68 ms、buffer-pool 4167.50 ms。这个负向结果说明，简单把多个 module segment 塞进一个外部 frame 或一个 worker 进程仍然不够；系统仍然支付 per-module compute/encode 和完整 delta payload。下一步要么做更深的 module-state resident/fused worker，要么更务实地把已有 b8 grouped anchor 接入 serving-level cache/batch scheduler，先完成 10/50/100 adapter 弱点场景的端到端性能证明。
