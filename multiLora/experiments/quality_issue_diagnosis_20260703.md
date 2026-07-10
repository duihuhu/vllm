# Edge-owned LoRA 质量问题诊断记录

日期：2026-07-03

## 当前结论

当前质量问题是真实存在的，但它不是单一的 `stale=128` 问题。

这次把问题拆成三层后，结论如下：

1. **实现层 bug 已定位并修复**：Jetson CUDA worker 读取 `B` 权重时使用了错误的内存布局。导出的 `B` 是 PyTorch row-major `[out, rank]`，但 worker 直接交给 cuBLAS column-major GEMM 使用，导致 FP16 provider residual 都和本地 LoRA residual 近乎正交。
2. **数值 parity 已恢复**：修复后，qkv provider 的 FP16 residual 与本地 A/B 计算结果 cosine 约为 1.0，说明 worker 的 qkv residual 计算路径已经对齐。
3. **qkv-only 质量问题已定位**：即使使用修复后的 FP16 fresh residual，qkv-only partial placement 仍然会产生乱码/重复/分布异常。因此 qkv-only 只能作为最小链路/性能 anchor，不能作为 quality-safe placement。
4. **full-module + 动态 delta scale 已恢复阶段性质量**：layer0 full modules 的 FP16 baseline 为 6/10；修复 INT8/INT4 response 动态 output scale 后，mixed policy 也恢复到 6/10。这说明之前 mixed/o_proj INT4 的 0/10 主要来自固定 `out_scale=0.01` 的低比特 delta 量化错误。
5. **跨请求 residual cache 已确认不安全**：dynamic-scale mixed 在全局 residual cache 下曾把 TTFT 压低，但 prewarm/旧请求 residual 可能被后续请求复用，质量会从 6/10 崩到 0/10。LoRA residual 依赖当前 activation，不能像 adapter 权重一样按 `adapter + shape` 全局复用。
6. **request-scope cache 修复已验证**：cache key 进一步扩展为 `adapter + request/cache scope + shape + device + output dtype + wire dtype + version`，async refresh future 也按 request scope 隔离。修复后 mixed dynamic-scale full-module 质量回到 6/10；带 prewarm 复核为 5/10，trace 均显示 `reused=0`，说明跨请求 residual 污染被切断。
7. **性能问题仍未解决**：request-scope 修复后，p95 TPOT 仍接近 cloud，但 p95 TTFT 回到 81.80s；带 prewarm 复核为 100.45s。trace 显示 full-module 真实 RPC 平均 RTT 约 10-11s。因此当前阶段是质量修复完成到可解释状态，不是 serving 性能修复完成。

## 实验链路

### 1. 基线质量对照

使用 copy-exact prompts，对比 base、all-cloud full LoRA、以及 ours qkv-only。

| 模式 | 结果 | 观察 |
|---|---:|---|
| base no-LoRA | 15/30 | 输出正常 |
| all-cloud full LoRA | 15/30 | 输出正常 |
| ours qkv-only stale=8 INT8 | 0/30 | 输出明显乱码 |
| ours qkv-only stale=128 INT8 | 0/30 | 输出明显乱码 |

这个结果说明：任务本身和 base 模型不是主要问题；异常集中在 ours 的 edge residual 注入路径。

### 2. qkv residual 数值 parity

新增脚本：

`multiLora/experiments/edge_lora_provider_qkv_parity_20260703.py`

测试方法：

- 在 5090 上加载导出的 Meow layer0 qkv A/B 权重。
- 对同一组 hidden states，本地计算：
  `delta = (x @ A) @ B.T * scaling`
- 同时调用 Jetson 9210 qkv provider 返回 remote delta。
- 对比 cosine、max abs diff、mean abs diff。

修复前：

| wire dtype | 现象 |
|---|---|
| FP16 | cosine 约 0.01，说明 residual 方向基本错误 |
| INT8 | 小 residual 会大量量化为 0，且同样受 B layout 错误影响 |

根因：

`remote_lora_block_persistent_cuda_server.cu` 中，`B` 权重文件按 row-major `[out, rank]` 写出，但 cuBLAS GEMM 默认按 column-major 解释。worker 直接把 `real_b` copy 到 device buffer，导致 B 投影读错布局。

修复：

在 `load_real_weights()` 中把 `real_b` 转成 column-major 缓冲区 `real_b_column_major` 后再 copy 给 cuBLAS。

修复后：

| wire dtype | 结果 |
|---|---|
| FP16 | cosine 约 1.0，max abs diff 在 FP16 舍入范围内 |
| INT8 | 比修复前明显合理，但小 residual 下仍可能被量化为 0，后续需要单独调整 delta scale |

### 3. 修复后 quality smoke

修复 worker 后，先重启 Jetson 9210/9212/9213 到 fixed B-layout binary，再重启 8016 清空旧 residual cache。

新增 FP16 extra body：

`multiLora/experiments/openai_edge_lora_extra_body_layer0_qkv_only_fp16_scheduler_prewarm_20260703.json`

结果：

| 模式 | 结果 | 观察 |
|---|---:|---|
| fixed B-layout, qkv-only, FP16, stale=128 | 4/30 | 部分文本恢复，但仍大量重复/异常；TTFT 很高，因为 FP16 bucket refresh 很重 |
| fixed B-layout, qkv-only, FP16, stale=1 fresh residual | 0/10 | fresh residual 仍乱码，排除 stale/reuse 是根因 |

关键判断：

`stale=1` 仍失败，说明质量问题不是 stale=128 或 cache reuse 导致的。即使 qkv residual 数值正确，只在 layer0 qkv 注入 LoRA 也会破坏模型分布。

### 4. layer0 full modules 对照

为了验证问题是否来自 qkv-only placement，本轮启动了一组新的 Meow layer0 full-module workers：

| module | port | rank | shape |
|---|---:|---:|---|
| qkv_proj | 9180 | 24 | 1024 -> 4096 |
| o_proj | 9181 | 8 | 2048 -> 1024 |
| gate_up_proj | 9182 | 16 | 1024 -> 6144 |
| down_proj | 9183 | 8 | 3072 -> 1024 |

四个 worker 全部使用 fixed B-layout binary，并使用 FP16 wire，目的是先验证 correctness，而不是性能。

新增 extra body：

`multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_fp16_9180_20260703.json`

结果：

| 模式 | 结果 | 观察 |
|---|---:|---|
| qkv-only, fixed B-layout, FP16, stale=1 | 0/10 | fresh residual 仍明显乱码 |
| layer0 full modules, fixed B-layout, FP16, Meow | 6/10 | 大多数输出恢复成可读 copy 格式，target hit 明显回升 |

这说明 qkv-only 的确是主要质量问题：只注入 attention qkv 的 LoRA delta 会给模型一个不完整、不平衡的分布扰动；把同一层的 attention output 和 MLP 侧 LoRA 一起补上后，质量显著改善。

但这个结果还不能作为可服务性能结论，因为 FP16 full-module remote 的 TTFT 约 30s 量级，只适合作为 correctness baseline。下一阶段需要把这个 quality-safe placement 转换成可服务实现：

- grouped/fused multi-module worker，避免四个 module 独立 RPC；
- dynamic INT8/FP16 delta scale，避免固定 INT8 output scale 损伤小 residual；
- stale/cache 只在 quality-safe placement 上重新评估；
- 如果 partial placement 质量低于 base/no-LoRA，则加 gate/fallback，不能强行注入。

### 5. mixed wire 对照：性能恢复但 INT4 破坏质量

为了判断 full-module correctness 能否接回性能路径，本轮又测试了 9180-9183 full modules 的 mixed wire：

| module | mixed dtype |
|---|---|
| qkv_proj | INT8 |
| o_proj | INT4 |
| gate_up_proj | INT8 |
| down_proj | FP16 |

结果：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | 结论 |
|---|---:|---:|---:|---:|---|
| layer0 full modules FP16 | 6/10 | 30608.13 ms | 4.56 ms | 30674.93 ms | 质量恢复，但 TTFT 不可服务 |
| layer0 full modules mixed | 0/10 | 34.54 ms | 3.51 ms | 83.01 ms | 性能可用，但质量崩 |
| layer0 full modules, only o_proj INT4 | 0/10 | 30.85 ms | 3.50 ms | 79.88 ms | 单独 o_proj INT4 就足以破坏质量 |

这个 ablation 很关键：

- full-module placement 是对的，因为 FP16 full modules 能恢复到 6/10，超过 base/all-cloud 前 10 条的 5/10。
- mixed wire 的性能非常好，说明远程 provider/cache 路径本身可以回到可服务量级。
- 质量崩的主因不是 qkv/gate_up 的 INT8，而是至少 `o_proj INT4` 当前不可用。

因此下一步不应该把 full modules 回退掉，而应该修低比特 delta 量化策略。当前 worker 对 INT8/INT4 delta 使用固定 output scale，其中 INT4 动态范围和分辨率都太粗；对于 `o_proj` 这种会直接影响 attention output mixing 的模块，量化误差会被后续层放大，导致重复、偏题和乱码。

### 6. no-INT4 / all-INT8 对照：INT8 也不是直接安全

为了避免 stale cache 污染，precision ablation 每次重启 8016 清空 provider cache 后再跑。

新增两个对照：

| policy | qkv | o | gate_up | down |
|---|---|---|---|---|
| no-INT4 | INT8 | FP16 | INT8 | FP16 |
| all-INT8 | INT8 | INT8 | INT8 | INT8 |

结果：

| 模式 | 质量 | p95 TTFT | p95 TPOT | 结论 |
|---|---:|---:|---:|---|
| layer0 full modules FP16 | 6/10 | 30608.13 ms | 4.56 ms | correctness baseline |
| no-INT4 | 3/10 | 14608.99 ms | 6.58 ms | 去掉 INT4 后质量只部分恢复 |
| all-INT8 | 3/10 | 14364.50 ms | 5.19 ms | INT8 也会带来明显质量损失 |
| mixed with o INT4 | 0/10 | 34.54 ms | 3.51 ms | 性能最好，但质量不可用 |

这说明短期不能简单把 policy 改成 “禁 INT4、其余 INT8”。对当前 worker 来说：

- `FP16 full modules` 是质量安全 baseline；
- `INT8` 比 INT4 温和，但仍会把 6/10 拉到 3/10；
- `INT4` 尤其 `o_proj INT4` 是灾难性风险；
- 低比特路径要进入最终系统前，必须先做 residual delta 的动态 scale/parity/质量门控。

注意：no-INT4/all-INT8 的 TTFT 仍然很高，说明在清空 cache 后 full-module remote refresh 仍有明显阻塞；之前 mixed 的 34 ms 结果很可能依赖已 warm/cache 的状态。后续性能比较必须显式记录 cache state，并把 cache key 扩展到包含 wire dtype / policy version，避免不同 precision 实验互相复用 stale residual。

### 7. 动态 delta scale + precision-aware cache key：质量恢复但性能未恢复

本轮做了两处代码修复：

- `vllm/lora/edge_lora_provider.py`：stale residual cache key 从 `adapter + shape + device + output dtype` 扩展为 `adapter + shape + device + output dtype + wire dtype + cache version`，并把 async refresh 的 key 也扩展到 `(adapter_identity, wire_dtype)`。
- `multiLora/experiments/remote_lora_block_persistent_cuda_server.cu`：INT8/INT4 response 不再固定 `out_scale=0.01`，而是对实际 half delta 计算 absmax 后动态选择 `scale=max_abs/127` 或 `scale=max_abs/7`。

验证：

| 验证项 | 结果 | 结论 |
|---|---:|---|
| provider cache key 单测 | 2/2 selected tests passed | 同 adapter/shape 下 FP16 和 INT8 不再复用同一 stale delta |
| Jetson CUDA worker 编译 | pass | 生成 `remote_lora_block_persistent_cuda_server_multiaccept_fixed_blayout_dynscale_20260703` |
| o_proj FP16 parity | cosine 约 1.0 | B-layout + FP16 正确 |
| o_proj INT8 parity | cosine 约 0.9999 | 动态 scale 后 INT8 residual 基本可用 |
| o_proj INT4 parity | cosine 约 0.98 | 动态 scale 去掉灾难性剪裁，但 INT4 仍有明显量化误差 |

复跑 mixed full-module quality：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | 结论 |
|---|---:|---:|---:|---:|---|
| mixed fixed-scale 旧结果 | 0/10 | 34.54 ms | 3.51 ms | 83.01 ms | 性能好但质量崩 |
| mixed dynamic-scale 新结果 | 6/10 | 75503.22 ms | 3.89 ms | 75558.81 ms | 质量恢复到 FP16 baseline，但冷 cache 性能不可用 |
| FP16 full modules baseline | 6/10 | 30608.13 ms | 4.56 ms | 30674.93 ms | correctness baseline |

新结果的含义：

- `o_proj INT4` 固定 scale 是质量崩的重要原因；动态 scale 后 mixed full modules 从 0/10 恢复到 6/10。
- 低比特不是完全不可行，但 INT4 仍需要更细粒度 scale 或质量门控；当前只能说 “dynamic-scale mixed 在 copy smoke 上恢复到 FP16 baseline”。
- provider cache key 修复后，precision ablation 不再需要靠重启 8016 来避免跨 precision stale delta 污染。
- 性能退化不是模型 decode 慢，p95 TPOT 仍是 3.89 ms；问题集中在 TTFT/首次 full-module residual refresh。
- trace 只有 11 行 provider events，但 mean RTT 约 11050.87 ms、max RTT 26143.09 ms；主要原因是冷 cache 下 qkv/o/gate_up/down 多端口 full-module RPC 和 128/256 bucket refresh 没有提前完成。

### 8. request-scope cache：修复跨请求 residual 污染

在 dynamic-scale mixed 恢复到 6/10 后，又做了 prewarm/cache 路径检查。这里暴露出一个更深层的问题：

> LoRA residual 是 `delta = f_lora(current activation)`，它依赖当前请求的 activation；因此 residual cache 不能只按 adapter、shape、dtype 全局复用。

之前 TTFT 能降到几十毫秒的部分结果，依赖了全局 stale/bucket residual cache。这个缓存对“权重”是合理的，但对“activation residual”不合理。如果 prewarm 请求或上一个请求留下了同 shape residual，后续请求会拿到不属于自己的 delta，输出分布会被破坏。

修复：

- `vllm/lora/edge_lora_provider.py`：cache key 从 `adapter + shape + device + output dtype + wire dtype + version` 扩展为 `adapter + request/cache scope + shape + device + output dtype + wire dtype + version`。
- request/cache scope 默认来自 metadata 中参与该 layer/adapter 的 request id；如果 scheduler 后续提供 `edge_lora_cache_scope`，则使用显式 scope。
- async refresh future key 从 `(adapter, wire_dtype)` 扩展为 `(adapter, cache_scope, wire_dtype)`。
- provider trace 增加 `cache_scope`，用于检查是否发生跨请求复用。
- 新增单测 `test_edge_lora_provider_cache_key_separates_request_scope`，验证同 adapter、同 shape、同 dtype 但不同 request id 时不会复用 stale residual。

验证：

| 验证项 | 结果 |
|---|---:|
| 5090 pytest selected | 3 passed |
| request-scope mixed dynamic-scale quality | 6/10 |
| p95 TTFT | 81802.48 ms |
| p95 TPOT | 4.92 ms |
| p95 e2e | 81875.63 ms |
| throughput | 0.121 req/s |
| provider trace rows | 11 |
| stale residual reused | 0 |
| provider RTT mean/max | 11488.14 / 23471.24 ms |

随后又复跑了带 prewarm 的同口径实验。这个实验用于复核之前 `prewarm256` 会把质量打到 0/10 的问题是否已经被 scope 修复挡住。

| 验证项 | 结果 |
|---|---:|
| scopefix + prewarm quality | 5/10 |
| p95 TTFT | 100449.72 ms |
| p95 TPOT | 5.04 ms |
| p95 e2e | 100524.90 ms |
| throughput | 0.099 req/s |
| provider trace rows | 20 |
| stale residual reused | 0 |
| cache scope count | 3 |
| provider RTT mean/max | 10823.12 / 26991.55 ms |

这个结果把质量问题和性能问题拆开了：

- `0/10` 崩坏来自不安全的跨请求 residual 复用；request-scope 修复后非 prewarm 回到 6/10，prewarm 复核为 5/10，不再出现 0/10 污染。
- 之前低 TTFT 的全局 residual prewarm/cache 不能作为最终性能结论，因为它复用了错误 activation 的 delta。
- 修复后 TTFT 重新变高，说明真正还没解决的是 full-module provider foreground refresh 太重。
- 后续性能优化必须转向 request 内 overlap、streaming/background refresh、grouped/fused multi-module provider，或者只缓存权重/连接/shape workspace，不能跨请求缓存 activation residual。

### 9. cold-miss async fallback：TTFT 有效但质量不可接受

为了验证“前台 full-module residual refresh 是否就是 TTFT 主因”，新增了一个默认关闭的实验开关：

- `VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK=1`
- 语义：在 request-scope cold miss 时启动后台 refresh，但当前 step 先返回零 residual。
- 约束：仍然使用 request/cache scope，不会跨请求复用 activation residual。

代码验证：

| 验证项 | 结果 |
|---|---:|
| 5090 `edge_lora_provider` selected tests | 22 passed |
| 新增单测 | `test_edge_lora_provider_cold_miss_async_fallback_without_prewarm` |

真实 copy smoke：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|
| scopefix mixed dynamic-scale | 6/10 | 81802.48 ms | 4.92 ms | 81875.63 ms | 0.00 |
| scopefix + prewarm | 5/10 | 100449.72 ms | 5.04 ms | 100524.90 ms | 0.00 |
| cold-miss async fallback | 0/10 | 129.97 ms | 5.16 ms | 203.73 ms | 1.00 |

trace：

| 项 | 数值 |
|---|---:|
| provider events | 40 |
| stale residual reused | 40 |
| zero residual fallback | 40 |
| cold-miss async fallback events | 40 |
| foreground provider RTT | 0 ms |

结论：

- 这个实验证明 TTFT 高的直接原因确实是前台 full-module provider refresh；把它移出前台后 p95 TTFT 从 80-100s 降到 129.97ms。
- 但质量直接降到 0/10，因为短生成任务里 40 个 full-module events 全部返回零 residual，后台 refresh 没有来得及在当前 request 内被有效消费。
- 因此 `COLD_MISS_ASYNC_FALLBACK` 只能作为 latency guard / 负结果，不能作为默认 serving 策略。
- 下一步不能继续靠“跳过 residual”换性能，而应该做 grouped/fused provider 或真正的 request 内 overlap：在需要注入 residual 的 layer 到达前提前完成当前 request 的 residual，而不是返回零 residual。

### 10. no-async / stale=1 对照：TTFT 降低但 serving correctness 仍未闭环

为了确认 80-100s TTFT 是否被后台 async/bucket refresh 放大，本轮重启 8016，关闭 async refresh，且不启用 cold-miss zero fallback：

| 配置 | 值 |
|---|---|
| `VLLM_EDGE_LORA_ASYNC_REFRESH` | 0 |
| `VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK` | 未启用 |
| policy | layer0 full modules mixed |
| scope | request/cache scope |

结果：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | trace rows | reused | zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| scopefix mixed dynamic-scale | 6/10 | 81802.48 ms | 4.92 ms | 81875.63 ms | 11 | 0 | 0 |
| scopefix + prewarm | 5/10 | 100449.72 ms | 5.04 ms | 100524.90 ms | 20 | 0 | 0 |
| no-async foreground only | 2/10 | 36136.10 ms | 328.20 ms | 37134.45 ms | 12 | 0 | 0 |
| stale=1 no-async sanity | 0/3 | 9702.75 ms | 4.35 ms | 9768.00 ms | 8 | 0 | 0 |

trace 摘要：

| 模式 | provider RTT mean | provider RTT p95 | provider RTT max |
|---|---:|---:|---:|
| no-async foreground only | 3086.01 ms | 9056.64 ms | 9649.36 ms |
| stale=1 no-async sanity | 1166.14 ms | 2712.08 ms | 2792.27 ms |

解释：

- 关闭后台 async/bucket refresh 后，TTFT 确实从 81.80s 降到 36.14s，说明后台刷新竞争是 tail 放大的因素之一。
- 但质量同时降到 2/10；进一步把 stale interval 改成 1 后，小样本仍是 0/3。
- 因此现在不能把 “no-async/stale=1” 当成质量安全路线。它说明当前 OpenAI serving/batching 路径下 full-module residual correctness 还没完全闭环：trace 只看到 8-12 个真实 provider events，不能证明 prefill/decode 的每个需要注入点都拿到了正确 residual。
- grouped/fused provider 的下一步不能只优化 socket/RTT，必须先加 coverage/parity gate，确认 full-module residual 在 serving token path 上完整注入。

## 当前问题分层

### 已解决

- Jetson CUDA worker 的 B layout 实现 bug。
- qkv provider FP16 residual 与本地 LoRA 数值一致性。
- stale/reuse 不是主要质量根因这一点已经被 fresh residual 实验验证。
- provider stale cache key 已加入 wire dtype / cache version，async refresh 也按 `(adapter, wire_dtype)` 隔离。
- INT8/INT4 response 已改成动态 output scale；mixed full-module copy quality 从 0/10 恢复到 6/10。
- residual cache key 已加入 request/cache scope，async refresh 也按 `(adapter, cache_scope, wire_dtype)` 隔离；跨请求 residual 污染被切断，scopefix mixed quality 为 6/10，scopefix+prewarm 为 5/10。
- cold-miss async fallback 证明 TTFT 可被前台 refresh 主导，但质量 0/10，不能作为默认策略。

### 新增负结果

- no-async foreground-only 把 p95 TTFT 从 81.80s 降到 36.14s，但质量只有 2/10。
- stale=1 no-async 小样本 p95 TTFT 约 9.70s，TPOT 约 4.35ms，但质量为 0/3。
- 这说明性能优化不能直接从 “减少后台 refresh/减少等待” 推进到 claim；必须先证明 serving hook 覆盖和 residual 注入语义正确。

## qkv-only 是什么时候引入的，为什么之前没暴露

`qkv-only` 不是一开始作为最终质量方案引入的，而是在 2026-06-28 左右作为最小真实链路切片进入实验：

> `vLLM forward -> LoRA hook -> scheduler metadata -> Jetson provider -> 返回 qkv residual`

当时选择 qkv-only 的原因是：

1. Qwen3 在 vLLM runtime 中会把 PEFT 语义上的 `q_proj/k_proj/v_proj` fused 成 runtime-visible `qkv_proj`，所以 qkv 是最先能和真实 vLLM layer 对齐的模块。
2. 只执行 qkv 可以把 provider call 数量和 payload 降到最低，用来验证端云 residual plumbing、metadata materialization、provider resolver、wire dtype 和 Jetson CUDA worker 是否能跑通。
3. 当时 full four-module remote 路径非常慢。2026-06-29 的 single-adapter calibration 中，qkv-only p95 TTFT 约 570.86 ms，而 layer0 full four-module remote p95 TTFT 约 7054.18 ms，所以后续性能优化自然先沿着 qkv-only 继续推进。

这解释了为什么它会被引入：它是一个系统链路和性能优化的最小切片，不是经过质量验证的最终 placement。

之前看起来“没有问题”，主要是因为早期 pass 标准是 smoke 级别：

- provider 是否被调用；
- layer name / shape / dtype id 是否正确；
- 真实 Jetson worker 是否返回 finite residual；
- vLLM 是否能生成一小段文本。

这些 smoke 能证明链路可运行，但不能证明 qkv-only partial placement 保持 full LoRA 质量。现在加入 copy-exact quality 对照后才暴露：base/no-LoRA 和 all-cloud full LoRA 输出正常，而 qkv-only edge residual 即使修复 B layout、改成 FP16、设置 stale=1 fresh residual 仍然会破坏输出分布。

因此后续文档里不能再把 qkv-only 描述成 quality-safe policy，只能描述为：

> qkv-only 是最小 remote residual path 和性能优化 anchor；质量上需要通过 full-module/multi-layer placement、quality gate 或 fallback 进一步修复。

### 未解决

- `layer0 qkv-only` partial placement 本身质量不可接受，已被 stale=1 fresh residual 验证。
- `layer0 full modules` 能显著改善质量，但当前 cold-cache remote refresh 性能不可用。
- `layer0 full modules` 的质量结论目前只对已验证的 scopefix/correctness 口径成立；no-async/stale=1 serving 口径进一步暴露出 graph decode coverage 风险：默认 graph 路径只在 prefill 阶段应用 edge residual，decode 阶段没有 provider/hook residual event。当前已用 edge-LoRA eager cudagraph gate 修复默认服务路径的 coverage，使带 edge metadata 的 batch 自动绕开 cudagraph replay。
- INT4 动态 scale 后不再 0/10，但 parity 仍只有约 0.98 cosine，后续需要 per-row/per-channel scale 或敏感模块质量门控。
- 动态 scale 当前用 host-side absmax probe，质量优先但不是最终高性能实现，需要替换成 CUDA reduction/fused encode。
- full-module serving 性能还没收敛；request-scope 修复后动态 scale mixed 的 p95 TTFT 是 81.80s，scopefix+prewarm 为 100.45s。coverage probe 说明，默认 graph 路径下低 TPOT 不能直接作为完整 residual serving 的性能证据，因为 decode residual 没有进入 Python provider hook。eager gate 修复后，默认服务 provider events 从 4 增到 32，decode coverage 恢复，但 p95 TPOT 回到约 309.64ms，暴露出真实 per-token provider 成本。
- 全局 residual bucket/prewarm 已证明不是 quality-safe 路线；只能保留 adapter/连接/workspace 级 warmup，不能跨请求预热 activation residual。
- request-scope cold-miss 零 residual fallback 也不是 quality-safe 路线；必须让真实 residual 在注入点之前可用。

## 下一步修复路线

优先级建议：

1. **以 layer0 full modules 作为下一阶段 correctness baseline**：qkv-only 不再作为默认质量方案。
2. **补 serving coverage/parity gate**：记录 prefill/decode、module、request scope、真实 provider refresh、stale reuse，确认 full-module residual 在 token path 上完整注入。
3. **短期质量安全策略使用已验证的 layer0 full modules 口径**：FP16 和 dynamic-scale mixed 曾达到 6/10；但 no-async/stale=1 口径还不能进入 quality path。
4. **把动态 scale 从 correctness 原型变成 GPU fused 实现**：host-side absmax probe 只能证明可行，后续要做 CUDA reduction 或 fused encode。
5. **继续细化 INT4 策略**：尤其 `o_proj` 需要 per-row/per-channel scale 或直接 gate；当前 INT4 parity 约 0.98，还不能无条件默认启用。
6. **做 grouped/fused full-module provider**：必须在 coverage gate 通过后，再把 qkv/o/gate_up/down 合并成更少的 RPC 或一个 fused worker。
7. **重做 full-module scheduler overlap**：只允许 request 内 stale/async refresh 或 bounded fallback；不能跨请求复用 activation residual。
8. **再做多层 partial**：如果 layer0 full modules 还不稳定，需要测试 layer0-1 或更多层的 full runtime modules，而不是只加 qkv。
9. **加质量门控**：如果 partial residual 质量低于 base/no-LoRA，就应该 fallback 到 base 或 cloud full LoRA，不能让 edge residual 强行注入。
10. **最后回到性能优化**：在 request-scope 质量约束下，重新评估 stale=8/128、bucket/cache、scheduler overlap。

当前不能再把 `stale=128` 当成质量风险的主要解释。更准确的说法是：

> `stale=128` 是性能优化参数；当前质量失败先由 qkv-only partial placement 触发，扩大到 layer0 full modules 后质量可以恢复。随后 precision ablation 证明固定-scale INT4/INT8 delta 会破坏质量；修成 dynamic-scale 后，mixed full modules 已从 0/10 恢复到 6/10。再进一步，request-scope cache 证明跨请求 residual 复用不安全，低 TTFT 的全局 residual cache 结果不能作为最终性能结论。no-async/stale=1 与 eager coverage 对照又说明：默认 graph serving 路径只覆盖 prefill residual，decode 阶段没有消费 Python provider residual；`--enforce-eager` 能让 decode 进入 provider，但 TPOT 会升到约 294ms。当前 eager cudagraph gate 已把默认服务 coverage 修到与 eager 一致，p95 TPOT 约 309.64ms。下一阶段核心是保留这个 correctness baseline，再在 request-scope 约束下做 grouped/fused provider 和 request 内 overlap，使 TTFT/TPOT 回到可服务区间。

## 相关产物

- `multiLora/experiments/edge_lora_provider_qkv_parity_20260703.py`
- `multiLora/experiments/edge_lora_provider_qkv_parity_20260703.json`
- `multiLora/experiments/edge_lora_provider_qkv_parity_fixed_blayout_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_qkv_only_fp16_scheduler_prewarm_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_fixed_blayout_fp16_a10_r2_t16_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_fixed_blayout_fp16_eval_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_fixed_blayout_fp16_stale1_a10_r1_t16_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_fixed_blayout_fp16_stale1_eval_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_fp16_9180_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_fp16_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_fp16_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_mixed_9180_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_o_int4_only_9180_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_o_int4_only_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_o_int4_only_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_no_int4_9180_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_no_int4_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_no_int4_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_lora_extra_body_layer0_full_modules_all_int8_9180_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_all_int8_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_all_int8_meow_eval_20260703.json`
- `multiLora/experiments/edge_lora_provider_o_proj_parity_dynscale_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_dynscale_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_dynscale_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_dynscale_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_scopefix_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_prewarm_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_prewarm_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_scopefix_prewarm_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_coldmiss_async_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_coldmiss_async_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_coldmiss_async_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_noasync_meow_req10_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_noasync_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_scopefix_noasync_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_noasync_stale1_meow_req3_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_layer0_full_modules_mixed_scopefix_noasync_stale1_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_scopefix_noasync_stale1_quality_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_coverage_probe_layer0_full_modules_mixed_stale1_meow_req1_20260703.json`
- `multiLora/experiments/openai_8016_coverage_probe_layer0_full_modules_mixed_stale1_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_coverage_probe_debug_20260703.jsonl`
- `multiLora/experiments/openai_edge_8016_coverage_probe_provider_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_coverage_probe_eager_layer0_full_modules_mixed_stale1_meow_req1_20260703.json`
- `multiLora/experiments/openai_8016_coverage_probe_eager_layer0_full_modules_mixed_stale1_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_coverage_probe_eager_debug_20260703.jsonl`
- `multiLora/experiments/openai_edge_8016_coverage_probe_eager_provider_trace_20260703.jsonl`
- `multiLora/experiments/openai_8016_eagergate_layer0_full_modules_mixed_stale1_meow_req1_20260703.json`
- `multiLora/experiments/openai_8016_eagergate_layer0_full_modules_mixed_stale1_meow_eval_20260703.json`
- `multiLora/experiments/openai_edge_8016_eagergate_debug_20260703.jsonl`
- `multiLora/experiments/openai_edge_8016_eagergate_provider_trace_20260703.jsonl`
