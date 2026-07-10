# 8016 Breakable Graph-Safe Edge Residual Smoke（2026-06-30）

## 目标

验证 edge-owned LoRA residual 能否在 non-eager / CUDA graph 强 cloud baseline 路径下真实触发。这个实验不是为了证明性能达标，而是为了补齐此前 8012 的关键缺口：8012 qkv-only edge policy 表面延迟很低，但 provider trace rows=0，不能算真实 edge residual。

## 改动

在 `vllm/lora/layers/base_linear.py` 中给 edge residual hook 增加 `@eager_break_during_capture` eager break，并把 residual 写回改成 `output.add_(residual)`。第一次尝试只在 metadata 存在时进入 break，结果仍然 trace=0；原因是 CUDA graph capture 阶段通常没有请求侧 edge metadata，所以没有记录 eager break。

随后改成无条件进入 breakable wrapper，在 eager segment replay 时动态读取 `layer.punica_wrapper.edge_lora_execution_metadata` 和 `edge_lora_residual_provider`。这使 graph replay 阶段可以看到真实请求的 edge policy。

## 运行配置

- 5090 端口：`8016`
- base model：`Qwen3-0.6B`
- LoRA：`qwen3_0p6b_meow`
- vLLM：non-eager，`VLLM_USE_BREAKABLE_CUDAGRAPH=1`
- policy：layer0 `qkv_proj` only，wire `int8`，Jetson provider `100.119.106.3:9210`
- 请求：2 requests，2 req/s，2 decode tokens

## 结果

关键证据文件：

- `openai_8016_breakable_qkv_only_qwen3_0p6b_meow_r2_rate2_t2_clean_graphbreak_20260630.json`
- `openai_edge_8016_breakable_qkv_debug_20260630.jsonl`
- `openai_edge_8016_breakable_qkv_trace_20260630.jsonl`

debug trace 证明请求已经走完整 metadata/provider/hook 链路：

| 阶段 | 证据 |
|---|---|
| scheduler 生成 edge metadata | `scheduler_metadata`，`has_routed_providers=true` |
| LoRA state 保留请求 metadata | `lora_state_update` / `lora_state_make_inputs` |
| Punica wrapper 收到 metadata/provider | `punica_metadata`，`has_metadata=true`，`has_provider=true` |
| layer hook 在 qkv 触发 | `lora_hook_metadata`，layer=`model.layers.0.self_attn.qkv_proj` |

因此，本轮已经把此前的缺口从“non-eager/CUDA graph 下 edge residual 没有触发”推进到“edge residual 已经在 graph-safe path 触发”。

## 当前失败点

第一轮 provider trace rows 为 0，因为请求在 Jetson worker socket response 上超时，vLLM EngineCore 报：

```text
TimeoutError: timed out
```

独立 6-field worker probe 复现了同样问题，说明它不是 vLLM/breakable 本身的问题，而是 Jetson 9210 worker 被旧半开连接卡住。重启 Jetson 9210 qkv worker 后，独立 INT8 probe 正常返回：

| probe | 数值 |
|---|---:|
| elapsed | 121.85 ms |
| compute | 2.00 ms |
| delta bytes | 4100 |

随后复跑 8016 qkv-only graph-safe smoke，结果文件为：

- `openai_8016_breakable_qkv_only_qwen3_0p6b_meow_r2_rate2_t2_after_9210_restart_20260630.json`
- `openai_edge_8016_breakable_qkv_trace_20260630.jsonl`
- `openai_edge_8016_breakable_qkv_debug_20260630.jsonl`

新的结果不再 timeout，并且 provider trace rows 从 0 变为 2：

| 指标 | 数值 |
|---|---:|
| requests | 2 |
| completed | 2 |
| mean TTFT | 493.13 ms |
| p95 TTFT | 506.32 ms |
| p99 TTFT | 507.49 ms |
| p95 TPOT | 1.04 ms |
| SLO | 0.0 |
| provider trace rows | 2 |
| provider RTT | 293.64 ms / 464.12 ms |
| provider compute | 1.19 ms / 0.66 ms |

provider trace 显示真正发到 Jetson 的层是 `model.layers.0.self_attn.qkv_proj`，wire dtype 为 `int8`，`provider_codec_backend=torch_cuda`。这证明 graph-safe non-eager path 已经能真实调用 Jetson provider。

## 剩余性能问题

当前结果仍不是“接近 cloud”的 production 性能结果。主要问题变为：

| 指标 | 数值 |
|---|---:|
| qkv-only p95 TTFT | 506.32 ms |
| 8012/strong non-eager cloud hot-cache reference | 约 40-72 ms 级 |
| p95 gap | 仍有数百 ms |

debug trace 还显示 `lora_hook_metadata` 在许多 LoRA layer 都被执行检查，虽然只有 layer0 qkv 真正发 provider。这说明“无条件 eager break”解决了 graph replay 触发问题，但引入了全层 Python eager-break 检查开销。下一步要把 eager break 约束到候选 layer/module，或把 target check 下沉为更轻的 graph-safe/fused path。

## 结论

这一步不能支持“our 已经接近 cloud 性能”，但它支持一个重要中间结论：最终要对齐 strong cloud baseline，edge residual 不能停留在 eager path；breakable cudagraph eager break 可以让 edge-owned residual 进入 non-eager/CUDA graph serving path，并且在重启 Jetson worker 清掉半开连接后，provider trace 已经非零。

下一步应优先修复 Jetson provider 响应超时，再复跑同一 8016 qkv-only benchmark。成功标准是：

1. 减少无条件 eager break 的全层检查开销；
2. 把 qkv-only provider RTT 从 294-464 ms 降到 grouped/fused anchor 的 70-150 ms 级；
3. 再与 8012/8013 non-eager all-cloud hot-cache p95 对齐比较；
4. 然后扩展到 grouped/fused provider 和 10/50/100 adapter weak-scenario request-rate sweep。
