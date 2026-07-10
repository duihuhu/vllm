# Request-scope TTFT 优化阶段记录

日期：2026-07-03

## 目标

在不跨请求缓存 activation residual 的约束下，降低 edge-owned LoRA 的 TTFT。

当前质量安全边界：

- adapter 权重、连接、workspace 可以 prewarm。
- activation residual 只能在 request/cache scope 内使用。
- 不允许把 prewarm 请求或其他请求的 residual 复用到当前请求。

## 当前基线

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|
| scopefix mixed dynamic-scale | 6/10 | 81802.48 ms | 4.92 ms | 81875.63 ms | 0.00 |
| scopefix + prewarm | 5/10 | 100449.72 ms | 5.04 ms | 100524.90 ms | 0.00 |

结论：request-scope 修复后质量污染被切断，但 full-module residual refresh 仍在前台阻塞 TTFT。

## 实验 1：cold-miss async fallback

实现：

- 新增 `VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK`，默认关闭。
- 在 request-scope cold miss 时启动后台 refresh。
- 当前 step 先返回零 residual。
- 不跨请求复用 activation residual。

验证：

- `tests/lora/test_layers.py -k edge_lora_provider`：22 passed。
- 新增测试：`test_edge_lora_provider_cold_miss_async_fallback_without_prewarm`。

结果：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|
| cold-miss async fallback | 0/10 | 129.97 ms | 5.16 ms | 203.73 ms | 1.00 |

trace：

| 项 | 数值 |
|---|---:|
| provider events | 40 |
| zero residual fallback | 40 |
| foreground provider RTT | 0 ms |

结论：

- 该实验确认 TTFT 高主要来自前台 full-module provider refresh。
- 但零 residual fallback 会让质量直接降到 0/10。
- 因此它只能作为 latency guard / 负结果，不能作为默认策略。

## 实验 2：no-async request-scope foreground only

目的：

- 关闭 `VLLM_EDGE_LORA_ASYNC_REFRESH`，排除后台 bucket prewarm/refresh 与前台请求竞争。
- 不启用 cold-miss fallback，避免 zero residual shortcut。
- 保持 request/cache scope，继续禁止跨请求复用 activation residual。

配置：

| 项 | 值 |
|---|---|
| `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` | 128 |
| `VLLM_EDGE_LORA_ASYNC_REFRESH` | 0 |
| `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE` | 128 |
| `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM` | 1 |
| policy | layer0 full modules mixed |

结果：

| 模式 | 质量 | p95 TTFT | p95 TPOT | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|
| scopefix mixed dynamic-scale | 6/10 | 81802.48 ms | 4.92 ms | 81875.63 ms | 0.00 |
| scopefix + prewarm | 5/10 | 100449.72 ms | 5.04 ms | 100524.90 ms | 0.00 |
| no-async foreground only | 2/10 | 36136.10 ms | 328.20 ms | 37134.45 ms | 0.00 |

trace：

| 项 | 数值 |
|---|---:|
| provider events | 12 |
| stale residual reused | 0 |
| zero residual fallback | 0 |
| provider RTT mean / p95 / max | 3086.01 / 9056.64 / 9649.36 ms |

结论：

- 关闭后台 async/bucket refresh 后，p95 TTFT 从 81.80s 降到 36.14s，说明后台刷新竞争确实放大了 tail。
- 但质量从 6/10 降到 2/10，且 p95 TPOT 升到 328.20ms，不能作为 quality-safe 优化。
- 这轮只有 12 个真实 provider events，说明当前 serving 路径并没有稳定覆盖完整 token path。后续不能只看 TTFT，需要先验证每个需要 LoRA residual 的 hook/token 是否真实拿到正确 residual。

## 实验 3：stale=1 no-async 小样本 sanity

目的：

- 把 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` 改成 1，强制禁用 request 内 stale residual cache。
- 验证 no-async 的质量下降是否只是 `stale=128` 请求内复用导致。

结果：

| 模式 | 请求数 | 质量 | p95 TTFT | p95 TPOT | p95 e2e |
|---|---:|---:|---:|---:|---:|
| stale=1 no-async sanity | 3 | 0/3 | 9702.75 ms | 4.35 ms | 9768.00 ms |

trace：

| 项 | 数值 |
|---|---:|
| provider events | 8 |
| stale residual reused | 0 |
| zero residual fallback | 0 |
| provider RTT mean / p95 / max | 1166.14 / 2712.08 / 2792.27 ms |

结论：

- `stale=1` 把 p95 TTFT 降到约 9.70s，TPOT 回到 4.35ms，但小样本质量仍是 0/3。
- 因此当前问题不能简单归因于 `stale=128`。更可能的风险是 OpenAI serving/batching 路径下 full-module residual 覆盖不足、hook 粒度不等于完整 token path，或 mixed residual 仍有某些形状/阶段未被正确注入。
- 下一阶段在做 grouped/fused provider 前，必须先加 coverage/parity gate：同一个请求内需要记录 prefill/decode 的 provider hook 覆盖、每个 module 的 residual 注入次数、以及与本地/full LoRA 的输出一致性。

## 工程补充：hook coverage debug event

为了支撑下一轮 coverage/parity gate，本轮在 LoRA hook 里补了轻量 debug trace：

- 新增 `lora_hook_result` 事件，写入已有 `VLLM_EDGE_LORA_DEBUG_JSONL`。
- 记录 layer、request ids、prefill/decode 标志、input/output/residual shape、provider type、是否实际注入 residual。
- 记录 provider meta 摘要：wire dtype、RTT、cache scope、stale reuse、zero fallback、payload bytes 等。
- 这不改变 residual 计算语义，只用于验证 serving path coverage。

验证：

| 验证项 | 结果 |
|---|---:|
| 5090 py_compile | passed |
| targeted hook/provider pytest | 6 passed |

## 实验 4：coverage probe 与 eager 反证

目的：

- 用 `lora_hook_result` 和 provider trace 验证当前 OpenAI serving 路径到底在哪些阶段消费 edge residual。
- 对比默认 graph 路径和 `--enforce-eager`，判断低 TPOT 是否来自真正的 request-scope overlap，还是来自 decode 阶段没有进入 Python provider hook。

### 默认 graph 路径

配置：

| 项 | 值 |
|---|---|
| server | 5090 `8016` |
| provider | Jetson `9180/9181/9182/9183` |
| policy | layer0 full modules mixed |
| `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` | 1 |
| `VLLM_EDGE_LORA_ASYNC_REFRESH` | 0 |
| requests / max tokens | 1 / 8 |

结果：

| 指标 | 数值 |
|---|---:|
| quality | 0/1 |
| p95 TTFT | 2879.61 ms |
| p95 TPOT | 3.43 ms |
| p95 e2e | 2903.60 ms |
| provider events | 4 |
| hook residual applied | 4 |
| applied layers | qkv/o/gate_up/down 各 1 次 |
| applied stage | 全部 `is_prefill=True` |
| decode provider events | 0 |

provider trace：

- qkv/o/gate_up/down 四个 module 都真实 RPC。
- exact output shape 为 `[19, ...]`，bucket cache key 为 `[128, ...]`。
- `stale_residual_reused=0`，`zero_residual_fallback=0`。
- provider RTT 分别约为 226.03 / 113.35 / 744.97 / 1364.61 ms。

结论：

- 默认 graph 路径下，layer0 四个 module 的 prefill residual 确实注入了。
- 但 decode 阶段没有任何 provider/hook residual event。
- 因此这里的低 TPOT 不能解释为“request-scope residual 已经被高效隐藏”，而是至少部分来自 decode path 没有消费 edge residual。

### `--enforce-eager` 反证

配置：

- 同样的 layer0 full modules mixed policy。
- 启动 8016 时增加 `--enforce-eager`，日志确认 `Cudagraph is disabled under eager mode`。
- 增加 `VLLM_EDGE_LORA_BREAK_LAYERS`，只记录 layer0 qkv/o/gate_up/down，避免 warmup trace 噪声。

结果：

| 指标 | 数值 |
|---|---:|
| quality | 0/1 |
| p95 TTFT | 3264.66 ms |
| p95 TPOT | 294.02 ms |
| p95 e2e | 5028.78 ms |
| provider events | 32 |
| hook residual applied | 32 |
| applied layers | qkv/o/gate_up/down 各 8 次 |
| shapes | prefill `[19, ...]` + decode `[1, ...]` |
| stale residual reused | 0 |
| provider RTT mean / max | 124.32 / 1462.91 ms |

结论：

- eager 模式下，decode 阶段开始进入 Python LoRA hook/provider，provider events 从 4 行增加到 32 行。
- TPOT 从 3.43 ms 升到 294.02 ms，说明真正执行 per-token full-module remote residual 时，当前 provider 粒度仍然太重。
- 这强烈说明默认 graph 路径的低 TPOT 数据不是完整 full-module residual serving 的有效性能结论。
- eager 质量仍是 0/1，所以这轮不是 quality fix；它只是证明了 coverage 边界：当前 graph/serving decode 路径没有可靠消费 edge residual。

关键修正方向：

1. 先修 graph/serving decode path 的 residual coverage，而不是直接优化已有低 TPOT 路径。
2. Python socket provider 不能放进 cudagraph replay；需要把 edge residual 变成 graph 外的显式 eager segment、precomputed per-step residual、或 CUDA/C++ graph-safe fused path。
3. 只有当 graph/eager 两种路径都能证明 prefill/decode residual coverage 正确后，才能继续评估 grouped/fused provider、request 内 overlap 和 batch scheduler。

## 实验 5：edge-LoRA eager cudagraph gate

目的：

- 修复实验 4 发现的默认 graph serving decode coverage 问题。
- 在真正 graph-safe fused provider 出现前，带 edge-LoRA execution metadata 的 batch 自动绕开 cudagraph replay，保证 Python provider hook 在 prefill/decode token path 都会执行。

代码改动：

- 新增 `edge_lora_requires_eager_cudagraph()`。
- 默认策略：只要当前 batch 有 `edge_lora_execution_metadata`，cudagraph dispatch 的 `force_eager/need_eager=True`。
- 增加实验开关 `VLLM_EDGE_LORA_EAGER_CUDAGRAPH=0`，仅用于后续验证 graph-safe fused provider；默认不允许 edge residual 走 cudagraph replay。
- 同时接入两条 runner 路径：
  - `vllm/v1/worker/gpu/model_runner.py`
  - `vllm/v1/worker/gpu_model_runner.py`

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 5 passed |

targeted pytest：

```text
tests/v1/worker/test_gpu_model_runner.py -k
  'edge_lora_metadata_requires_eager_cudagraph or
   v2_lora_state_forwards_edge_lora_execution_metadata or
   update_states_edge_lora_execution_metadata or
   set_active_loras_forwards_edge_lora_execution_metadata'
```

复跑默认 graph server：

| 指标 | eager gate 后 |
|---|---:|
| quality | 0/1 |
| p95 TTFT | 3210.00 ms |
| p95 TPOT | 309.64 ms |
| p95 e2e | 5067.82 ms |
| provider events | 32 |
| hook residual applied | 32 |
| applied layers | qkv/o/gate_up/down 各 8 次 |
| shapes | prefill `[19, ...]` + decode `[1, ...]` |
| stale residual reused | 0 |
| provider RTT mean / max | 123.84 / 1228.91 ms |

对比实验 4：

| 模式 | provider events | decode covered | p95 TPOT |
|---|---:|---|---:|
| 默认 graph，修复前 | 4 | 否 | 3.43 ms |
| `--enforce-eager` | 32 | 是 | 294.02 ms |
| 默认 graph + eager gate | 32 | 是 | 309.64 ms |

结论：

- eager gate 修复了默认 graph serving 的 residual coverage：不再出现“低 TPOT 但 decode 没有 edge residual”的假性能结果。
- 现在默认 serving 与 `--enforce-eager` 覆盖一致，说明 correctness gate 已经前移到正常服务路径。
- 质量单样本仍为 0/1；这说明 coverage 修复不是质量充分条件，后续还需要回到 full-module FP16/dynamic-scale、多请求质量、模块/层数选择上继续验证。
- 性能问题变得真实可见：完整 per-token full-module provider 的 TPOT 在 300ms 左右，下一阶段 grouped/fused provider 和 request 内 overlap 才是有效优化目标。

## 实验 6：request-scope residual cache gate

目的：

- 在进入 grouped/fused provider 和 request 内 overlap 前，先固定质量边界。
- activation residual 只能在同一个 request scope 内 stale/reuse/prefetch；默认不允许把 A 请求的 residual cache 给 B 请求复用。
- 保留显式逃生开关用于回放旧实验或做上限投影，但默认 serving 口径不再把跨请求 activation cache 当成可用优化。

代码改动：

- `EdgeLoRAResidualProvider._cache_scope()` 默认忽略 `edge_lora_cache_scope` 的全局共享语义，改用 `edge_lora_request_scope`；如果 metadata 未提供，则使用 scheduler metadata 的 `req_id`。
- 新增 `VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE=1`，只有显式打开时才允许旧式 `edge_lora_cache_scope` 跨请求共享。
- 新增 trace 字段：`cache_scope_request_count`、`cache_scope_reuse_allowed`、`allow_global_cache_scope`。
- 当 `cache_scope_request_count > 1` 且未打开 global opt-in 时：不复用 stale residual，不等待/消费 pending async residual，不做 cold-miss stale-first，不做 bounded large-shape miss，不写入 `_stale_cached_deltas`，也不做 bucket padding/prefetch。
- 当前请求仍然可以同步请求真实 provider delta；禁用的是跨请求 activation residual cache/reuse，而不是禁用 edge residual 本身。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 6 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_cache_scope_defaults_to_request_id or
   edge_lora_provider_global_cache_scope_requires_opt_in or
   edge_lora_provider_does_not_cache_multi_request_scope or
   edge_lora_provider_request_scope_future_records_overlap or
   edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm'
```

结论：

- 后续 TPOT/TTFT 优化不能再依赖跨请求 activation residual 复用来制造低延迟。
- 单请求内的 stale/cache/bucket 仍保留，因此 request 内 overlap、同请求 async refresh、同请求 bucket prewarm 仍可继续实验。
- 多请求场景要提升效率，应转向 adapter/layer/shape 分组的真实 grouped/fused provider，或者 scheduler 在 request 内提前发起 provider future；不能把多个 request 的 activation residual 混成一个可复用 cache。

## 实验 7：request-scope provider future overlap skeleton

目的：

- 为下一步 request 内 overlap 提供可测接口。
- 先不改变默认 forward path，避免把还没充分质量验证的 overlap 变成默认 serving 行为。
- 后续 layer/scheduler 可以在同一 request scope 内先 `submit` provider residual，再执行本地 LoRA/base 后续工作，最后 `finish` residual 并记录实际可隐藏时间。

代码改动：

- 新增 `EdgeLoRAResidualFuture`。
- `EdgeLoRAResidualProvider.submit_request_scope_residual(...)`：
  - clone 当前 request 的 activation；
  - 创建 output template；
  - 在 provider executor 中启动现有 provider `__call__` 路径；
  - 继续复用实验 6 的 request-scope cache gate，因此不会绕过跨请求 residual cache 约束。
- `EdgeLoRAResidualProvider.finish_request_scope_residual(...)`：
  - 等待 future；
  - 返回 residual；
  - 在 provider trace metadata 中记录 `request_scope_overlap_future`、`provider_wait_ms`、`provider_hidden_ms`、`provider_hidden_fraction`。
- `LayerRoutedEdgeLoRAResidualProvider` 增加同名 submit/finish 委托接口，后续多 module/layer routed provider 可以共用同一入口。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 5 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_request_scope_future_records_overlap or
   edge_lora_provider_cache_scope_defaults_to_request_id or
   edge_lora_provider_global_cache_scope_requires_opt_in or
   edge_lora_provider_does_not_cache_multi_request_scope or
   edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm'
```

结论：

- 现在已经有一个不会破坏 request-scope 质量边界的 provider future 入口。
- 这一步仍不是 measured serving overlap；默认 layer forward 还没有使用该 future。
- 下一步应把 `submit_request_scope_residual()` 接到 LoRA layer 执行顺序里：先提交 provider future，再执行本地 LoRA shrink/expand 或其他同请求工作，最后 finish 并 add residual，同时用 trace 字段统计真实 hidden fraction。

## 实验 8：layer 内 request-scope overlap opt-in

目的：

- 把实验 7 的 provider future 接进真实 LoRA layer 执行顺序。
- 仍保持默认行为不变；只有显式设置 `VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1` 时才启用。
- overlap 只在同一 request scope 内进行，继续继承实验 6 的跨请求 residual cache 禁止规则。

代码改动：

- `base_linear.py` 新增：
  - `maybe_submit_edge_lora_remote_residual(...)`
  - `maybe_finish_edge_lora_remote_residual(...)`
- 普通 `BaseLinearLayerWithLoRA._apply_lora_to_output()`：
  - flatten 后先 submit provider future；
  - 执行本地 `add_lora_linear`；
  - finish future 并 `output.add_(residual)`。
- `ColumnParallelLinearWithLoRA` / `RowParallelLinearWithShardedLoRA` 手写路径也接入同一 submit/finish helper。
- 默认未设置 `VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP` 时，`maybe_submit...` 返回 `None`，`maybe_finish...` 回退到原来的同步 `maybe_apply_edge_lora_remote_residual(...)`。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 21 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_remote_residual_submit_is_opt_in or
   edge_lora_remote_residual_submit_and_finish or
   edge_lora_provider_request_scope_future_records_overlap or
   edge_lora_provider_cache_scope_defaults_to_request_id or
   edge_lora_provider_global_cache_scope_requires_opt_in or
   edge_lora_provider_does_not_cache_multi_request_scope or
   edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm'
```

结论：

- 现在 layer forward 已经具备真实 request 内 overlap 的 opt-in 路径。
- 默认 serving 不受影响；下一步远端实验应显式设置 `VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1`。
- 需要用 provider trace 检查 `request_scope_overlap_future=true`、`provider_hidden_fraction`、`provider_wait_ms`，确认实际隐藏了多少 provider latency。
- 这仍不是 grouped/fused provider；四模块仍可能各自发 provider future，后续要继续做 module/grouped worker 或 scheduler grouping。

## 实验 9：8020 request-scope overlap serving smoke

目的：

- 在真实 OpenAI serving 路径上验证实验 8 的 opt-in overlap 是否真正隐藏 provider latency。
- 使用 request-scope 质量约束：`stale=1`、`async_refresh=0`、`cache_row_bucket=128`、`cache_row_bucket_prewarm=1`。
- 只跑 single request / layer0 full modules mixed，先看 coverage 和 hidden fraction，不把它当最终性能对比。

启动配置：

```text
port=8020
CUDA_VISIBLE_DEVICES=3
VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=1
VLLM_EDGE_LORA_ASYNC_REFRESH=0
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1
VLLM_EDGE_LORA_BREAK_LAYERS=
  model.layers.0.self_attn.qkv_proj,
  model.layers.0.self_attn.o_proj,
  model.layers.0.mlp.gate_up_proj,
  model.layers.0.mlp.down_proj
```

benchmark：

```text
multi_adapter_request_rate_benchmark.py
  --base-url http://localhost:8020
  --mode ours_edge_owned
  --label overlap_layer0_full_modules_mixed_stale1_meow
  --adapter-count 1
  --requests 1
  --request-rate 1.0
  --max-tokens 8
  --extra-body-json-file openai_edge_lora_extra_body_layer0_full_modules_mixed_9180_20260703.json
```

结果：

| 指标 | 数值 |
|---|---:|
| completed / failed | 1 / 0 |
| p95 TTFT | 3139.80 ms |
| p95 TPOT | 295.68 ms |
| p95 e2e | 4913.87 ms |
| provider rows | 64 |
| provider rows per module | qkv/o/gate_up/down 各 16 |
| residual applied hook events | 32 |
| `request_scope_overlap_future=true` provider rows | 32 |
| provider roundtrip mean / p50 / max | 124.99 / 57.90 / 1276.60 ms |
| provider wait mean / p50 / max | 136.61 / 59.29 / 1335.70 ms |
| hidden mean / p50 / max | 0.53 / 0.48 / 1.06 ms |
| hidden fraction mean / p50 / max | 0.72% / 0.79% / 1.06% |

解释：

- overlap future 已经真实触发：provider trace 中 32 行带 `request_scope_overlap_future=true`。
- coverage 也恢复到 full-module decode 路径：四个 module 各 16 行 provider event，debug trace 中 32 个 residual applied hook event。
- 但 layer-local overlap 基本没有隐藏 RTT：平均只隐藏 0.53 ms，hidden fraction 约 0.72%。
- 原因是当前 submit 发生在同一 layer 的本地 LoRA 计算之前，能 overlap 的窗口只是本地 shrink/expand/add 这类亚毫秒级工作；它无法覆盖 Jetson provider 的 57-1000ms 往返。

代码修正：

- `LayerRoutedEdgeLoRAResidualProvider` 增加 `last_meta` 透传。
- routed provider 在同步 `__call__` 和 future `finish_request_scope_residual()` 后，把底层 provider 的 `last_meta` 暴露给 wrapper。
- 这样 debug hook 的 `provider_meta` 后续可以直接看到 `request_scope_overlap_future`、`provider_wait_ms`、`provider_hidden_ms`、`provider_hidden_fraction`，不再只能从 provider trace 侧诊断。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 3 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'layer_routed_edge_lora_provider_forwards_future_meta or
   edge_lora_provider_request_scope_future_records_overlap or
   edge_lora_remote_residual_submit_and_finish'
```

阶段结论：

- 实验 9 是一个负结果，但它明确排除了“只在 layer 内提前发 future 就能解决 TTFT/TPOT”的路径。
- 当前 TTFT/TPOT 问题不是 future 机制没接上，而是 overlap 提交位置太晚、窗口太短。
- 下一步必须把 provider 工作提前到更大的执行窗口里：request-level pre-submit、跨 module grouped/fused provider，或 scheduler 在进入 layer 前批量准备 residual。
- 继续保持 request-scope 质量约束：不能为了低 TPOT 回到跨请求 activation residual cache，也不能把 stale=128 当成 quality-safe 默认。

## 实验 10：grouped provider control-plane + future contract

目的：

- 为 grouped/fused provider 做控制面准备，而不是继续只靠 per-layer routed provider。
- 让 scheduler policy 能显式声明“这些 layer/module 属于同一个 request-scope provider group”。
- 给 scheduler 一个可调用的 grouped future 接口：同一 request scope 内的多个 module/layer residual 可以一次 submit、一次 finish、统一统计 hidden fraction。
- 后续真实 grouped worker 可以消费这个 group 信息，把 qkv/o/gate_up/down 的 pack/encode/socket/provider/decode 合并到一次 request/layer-group 工作中。

代码改动：

- `edge_lora_metadata.py`
  - 支持 policy 字段 `edge_lora_provider_group_id` / `provider_group_id`。
  - materializer 会展开：
    - `edge_lora_provider_groups[group_id]`
    - `edge_lora_provider_group_by_layer[layer_name]`
  - group 默认标注 `request_scope_only=true`，避免把 activation residual group 误解为跨请求全局 cache。
- `edge_lora_provider.py`
  - 新增 `EdgeLoRAGroupedResidualFuture`。
  - `LayerRoutedEdgeLoRAResidualProvider` 增加：
    - `provider_groups`
    - `group_by_layer`
    - `submit_grouped_request_scope_residuals(items)`
    - `finish_grouped_request_scope_residuals(grouped_future)`
  - resolver 会从 metadata 中保留 group 信息。
  - routed provider 在同步 path 和 future finish 后，把 group meta 写入 `last_meta`：
    - `edge_lora_provider_group_id`
    - `edge_lora_provider_group_layers`
    - `edge_lora_provider_group_modules`
    - `edge_lora_provider_group_request_scope_only`
  - grouped submit 会先预扫描所有 item 的 request ids：
    - 全部一致才提交底层 provider future；
    - 不一致直接 `ValueError`，并且不会半提交 provider request。
  - grouped finish 会记录：
    - `request_scope_grouped_future`
    - `grouped_future_count`
    - `grouped_layer_names`
    - `grouped_provider_metas`
    - `provider_wait_ms`
    - `provider_hidden_ms`
    - `provider_hidden_fraction`

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 4 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_materializer_adds_provider_group_metadata or
   edge_lora_resolver_preserves_provider_groups or
   layer_routed_edge_lora_provider_groups_same_request_scope or
   layer_routed_grouped_future_traces_summary or
   layer_routed_edge_lora_provider_rejects_cross_request_group or
   layer_routed_edge_lora_provider_rejects_group_external_layer'
```

结论：

- 现在 request metadata 已能携带 grouped/fused provider 的控制面语义。
- routed provider 已有 request-scope grouped future 执行契约，后续 scheduler 可以在进入 layer group 前预提交同一 request 的多 module residual work。
- 这一步没有声称已经实现 fused CUDA/provider kernel；它只是把 scheduler -> metadata -> provider resolver -> grouped future -> debug trace 的 group 边界打通。
- grouped future 的安全边界已经固定：不同 request id 不能混组；显式 group id 会拒绝 group 外 layer；finish 会写 grouped summary provider trace，避免后续只看到 per-layer trace。
- 后续执行面要做的是：
  - 在进入 layer group 前预提交 grouped future；
  - 对同一 group 的 qkv/o/gate_up/down 合并 pack/encode/socket/decode；
  - provider 端返回按 layer/module 可切分的 residual；
  - finish 时按 layer 消费对应 residual，并保持 request-scope cache gate。

## 实验 11：request-scope scheduler 依赖边界修正

目的：

- 修正一个容易误解的方向：在 request-scope 质量约束下，不能简单地“进入 layer0 前一次性提交 qkv/o/gate_up/down”。
- LoRA residual 依赖当前 module 的 activation：`delta = B(A(x_module))`。如果 `x_module` 还没有被本请求前序算子产生，就不能提前请求真实 residual。
- 因此 grouped/fused scheduler 的目标不是跨依赖预计算 activation residual，而是在 activation 已经存在的依赖边界上减少 RPC/codec/排队开销，并尽量把等待 overlap 到合法的同请求工作里。

依赖边界：

| module | residual 需要的 activation | 能否在进入 layer 前提交 | 原因 |
|---|---|---:|---|
| `qkv_proj` | layer input / attn norm 后 hidden state | 部分可行 | 进入 qkv 时 activation 已知；但 attention 依赖 qkv residual 后的 QKV，不能越过该等待。 |
| `o_proj` | attention output | 不可行 | attention 结果必须先由 qkv 输出计算出来。 |
| `gate_up_proj` | MLP 输入 / post-attn hidden state | 不可行 | 依赖 attention/o/residual 后的 hidden state。 |
| `down_proj` | activation(gate) * up 后的 MLP intermediate | 不可行 | 依赖 gate_up 输出和激活。 |

这意味着实验 9 的负结果不是简单靠“更早一点 submit 四模块”解决。准确的 scheduler 方向应该拆成三类：

1. **同依赖点 grouped/fused**：当一个 module 的 activation 已经存在时，把同 batch/同 shape/同 adapter 或同 provider group 的 residual work 合并，减少 pack/encode/socket/decode 次数。
2. **合法同请求 overlap**：只把 provider latency overlap 到不依赖该 residual 的工作上；如果后续算子马上消费 residual，visible wait 仍不可避免。
3. **跨 request batching 但不跨 request cache**：可以把多个请求的 activation 一起送入 fused worker 做 batched GEMM，但返回的 residual 必须按 request/layer/module 拆回；不能把某个请求的 activation residual 存成另一个请求可复用的 cache。

当前 grouped future contract 的定位：

- `submit_grouped_request_scope_residuals()` 是 scheduler/fused worker 的接口骨架，不表示所有 group 成员都能在同一时间点提交。
- 对 qkv/o/gate_up/down 这种串行依赖 group，scheduler 应该在每个 module activation 到达时提交该 module 或该 module 的 batch group。
- 真正的 fused worker 可以利用这个 contract 合并同一依赖点上的多 request / 多 adapter / 多 row bucket work；不能为了减少 TTFT 在 activation 未知时伪造 residual。

下一步 scheduler 设计应该改成：

1. 在 runtime metadata 中保留 provider group 作为“可合并候选”，不是“必然同一时刻提交”。
2. 在 LoRA layer hook 处按 `(group_id, layer_name/module, adapter_identity, wire_dtype, shape bucket, request_scope)` 形成 ready group。
3. 对 ready group 调用 grouped/fused provider；返回后按 row/request/module 写回对应 output。
4. 跨 request 只允许 batching activation 输入，不允许跨 request stale activation residual reuse。
5. 评价指标必须同时看：
   - provider raw RTT / visible wait / hidden fraction；
   - provider calls per token；
   - grouped batch rows；
   - quality target hit；
   - 是否出现跨 request cache scope。

阶段结论：

- 实验 10 的 grouped future contract 仍然有用，但“layer0 四模块进入 layer 前统一 submit”的说法需要收紧。
- 对严格 request-scope exact residual，TPOT/TTFT 优化核心更像是 fused/batched provider 和减少 per-call 开销，而不是把所有 module residual 完全藏到同请求后续计算里。
- 如果后续要使用 stale/skip/residual approximation 来提前更多工作，必须单独标注为 quality tradeoff，不应混入 request-scope exact 路径。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 6 passed |

这组测试覆盖了：group metadata materializer、resolver 保留 group 信息、同 request scope grouped future、跨 request group 拒绝、group 外 layer 拒绝、grouped summary provider trace。

## 实验 12：dependency-aware ready-group key

目的：

- 把实验 11 的 scheduler 设计落成可复用接口：后续 runtime scheduler 不应临时拼接 ready group，而应使用稳定 key。
- ready group key 必须和真实 provider 路径一致，至少包含：
  - `group_id`
  - `layer_name`
  - `request_ids`
  - `adapter_identity`
  - `wire_dtype`
  - bucket 后的 `request_shape`
  - `dependency_stage`
- 这个 key 只描述“activation 已经 ready、可进入 grouped/fused provider 的 work item”，不表示可以跨依赖提前生成 residual。

代码改动：

- 新增 `EdgeLoRAReadyGroupKey`。
- 新增 `EdgeLoRABatchGroupKey` / `EdgeLoRAReadyGroupKey.batch_key`：
  - `ready_group_key` 保留 `request_ids`，用于 request-scope residual identity；
  - `batch_key` 去掉 `request_ids`，只保留 `group_id/layer/adapter/wire dtype/bucket shape/dependency stage`；
  - 因此不同请求不能共享 activation residual cache，但可以在 provider/fused worker 层按相同 batch key 合并执行，再按原 request scope 拆回结果。
- `EdgeLoRAResidualProvider.ready_group_key(...)`：
  - 复用 `_adapter_identity()`、`_wire_dtype()`、`_cache_scope()`、`_bucketed_request_tensors()`；
  - 因此 key 的 dtype、adapter、request scope、shape bucket 与真实 provider 调用一致；
  - 从 `edge_lora_dependency_stage_by_layer` 读取 `dependency_stage`。
- `LayerRoutedEdgeLoRAResidualProvider.ready_group_key(...)`：
  - 委托到底层 layer provider；
  - 如果底层 provider 没有该 helper，则用 metadata 构造 conservative key，不触发 provider submit。
- `submit_grouped_request_scope_residuals(...)`：
  - 会构造 ready keys；
  - 显式 `group_id` 下默认拒绝跨 dependency stage 的 items；
  - 只有 group metadata 显式设置 `allow_cross_dependency=true` 时才允许跨 stage，这只适用于调用点已经具备所有 activation 的特殊路径，不能作为默认 serving policy；
  - 仍保留跨 request 拒绝和 group 外 layer 拒绝。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 12 passed |

补充语义测试：

- `test_edge_lora_ready_group_key_separates_cache_from_batch`：两个不同 request 的 `ready_group_key` 不同，但 `batch_key` 相同。
- `test_edge_lora_ready_group_batch_key_tracks_provider_dims`：不同 wire dtype 或不同 bucket 后 shape 会得到不同 `batch_key`。

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_ready_group_key_tracks_scheduler_dims or
   edge_lora_ready_group_key_separates_cache_from_batch or
   edge_lora_ready_group_batch_key_tracks_provider_dims or
   layer_routed_ready_group_key_delegates_to_layer_provider or
   edge_lora_materializer_adds_provider_group_metadata or
   edge_lora_resolver_preserves_provider_groups or
   layer_routed_edge_lora_provider_groups_same_request_scope or
   layer_routed_edge_lora_provider_rejects_cross_request_group or
   layer_routed_grouped_future_traces_summary or
   layer_routed_edge_lora_provider_rejects_group_external_layer or
   layer_routed_grouped_future_rejects_cross_dependency_stage or
   layer_routed_grouped_future_allows_explicit_cross_dependency_stage'
```

阶段结论：

- ready-group key 让下一步 runtime scheduler 有了稳定聚合维度。
- 这一步仍不改变 serving 行为，也不是 fused worker；它把“怎么判断哪些 residual work 可以被合并”固化下来。
- provider batch key 修正了一个关键边界：request-scope cache identity 和 provider batch compatibility 不是同一件事。后续 scheduler 可以跨请求 batch 同 shape/同 adapter/同 dtype 的 ready work，但不能把 activation residual 按 adapter+shape 作为全局 cache 复用。
- `qkv/o/gate_up/down` 可以作为控制面 provider group 存在，但执行面必须按 `dependency_stage` 拆成已经 ready 的 work item；默认不能把 full-module group 当作一次可并发 residual request。
- 后续真正的 scheduler 应在 LoRA layer hook 或更靠近 execution path 的位置，按 ready-group key 收集已经 ready 的 activation，再交给 grouped/fused provider。

## 实验 13：ready-group scheduler 原型

目的：

- 把实验 12 的 ready key 推进成一个最小 scheduler-side batching 原型。
- 该原型仍不接入默认 serving path，只定义 runtime hook 后续应该如何暂存、聚合和 flush 已 ready 的 residual work。
- 核心约束仍然是 request-scope correctness：
  - 只收集 activation 已存在的 work item；
  - enqueue 时 snapshot activation/template，避免后续本地计算修改 tensor；
  - 按 `EdgeLoRAReadyGroupKey.batch_key` 聚合，batch key 不包含 request ids，因此可以表达 provider-side batching 机会；
  - 真正 submit 时仍调用 `submit_grouped_request_scope_residuals(...)`，由 provider contract 保持 request ids / dependency stage / group 外 layer 的安全边界。

代码改动：

- 新增 `EdgeLoRABatchPlan`：
  - 保存一个 batch key 下的 ready items 和各自的 ready keys；
  - `request_ids` 保留每个 item 的 request-scope identity；
  - `is_cross_request` 标注该 plan 是否跨请求；
  - 跨请求 plan 不会调用旧的 same-request grouped submit，避免把 provider batching 误实现成跨请求 activation residual cache。
- 新增/修正 `EdgeLoRAReadyGroupScheduler`：
  - `enqueue(...)`：计算 ready key，复制 `x`，创建 output template，并放入 pending group；
  - `max_group_size`：到阈值后自动 flush；
  - `flush_key(...)`：
    - 同 request ids 的 items 继续调用 `submit_grouped_request_scope_residuals(...)`；
    - 不同 request ids 的 items 返回 `EdgeLoRABatchPlan`，只描述 provider batch，不复用 residual；
  - `flush_all()`：把当前 pending work flush 成 grouped futures 或 batch plans。
- 新增 `LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan(...)` / `finish_batch_plan(...)`：
  - 同 request plan 可以转成已有 `submit_grouped_request_scope_residuals(...)`；
  - 跨 request plan 默认抛出 `EdgeLoRABatchPlanUnsupportedError`，要求后续 fused provider 显式实现；
  - 这样可以防止 scheduler 把跨请求 provider batch plan 悄悄拆成多个独立 RPC，从而掩盖 grouped/fused provider 尚未完成的问题。
- 新增 `EdgeLoRABatchPlanProvider` / `EdgeLoRABatchFuture` 原型：
  - 显式消费 `EdgeLoRABatchPlan`；
  - 保持每个 item 的 request-scope metadata 和返回顺序；
  - 要求 plan 中所有 item 都成功 submit，否则 fail closed；
  - 在 submit/finish 阶段记录 batch size、cross-request、unique request ids、batch key、result count、provider wait/hidden fraction；
  - 向 `VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL` 写入 `__edge_lora_batch_plan__` summary 行；
  - 当前只是 Python contract 原型，不宣称减少 RPC；后续真实 fused worker 应替换这个 consumer 的 submit/finish 内部实现。
- hook/runtime 接入修正：
  - 新增 `VLLM_EDGE_LORA_READY_GROUP_SIZE`，用于配置 hook 侧 ready-group scheduler 的 flush threshold，默认仍为 1；
  - `maybe_finish_edge_lora_remote_residual(...)` 能识别 `EdgeLoRABatchFuture`，通过 `EdgeLoRAReadyGroupRuntime` finish，并把 batch-plan meta 写入 hook debug trace；
  - hook 边界仍会 flush 当前 ready work，避免 pending item 随后走 fallback submit 导致重复 residual；真正跨请求积累仍需要更高层 scheduler 驱动。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 7 passed |

补充语义测试：

- `test_edge_lora_ready_group_scheduler_cross_request_returns_batch_plan`：两个不同 request 共享同一个 provider `batch_key` 时，scheduler 返回 `EdgeLoRABatchPlan`，不调用 old same-request grouped submit。
- `test_layer_routed_edge_lora_provider_submits_same_request_batch_plan`：同 request plan 可以复用已有 grouped future contract。
- `test_layer_routed_edge_lora_provider_rejects_cross_request_batch_plan`：跨 request plan 默认拒绝，必须等待 fused provider 实现。
- `test_edge_lora_batch_plan_provider_preserves_item_order`：显式 batch-plan consumer 能处理跨 request plan，并按 item 顺序返回 residual。
- `test_edge_lora_batch_plan_provider_traces_summary`：batch-plan consumer 会写 summary trace，包含 batch size 和 unique request ids。
- `test_edge_lora_batch_plan_provider_requires_all_items`：batch-plan consumer 不能悄悄跳过某个 item。
- `test_edge_lora_finish_hook_accepts_batch_future`：hook finish 能处理 `EdgeLoRABatchFuture`，并在 debug trace 中保留 batch-plan meta。
- `test_edge_lora_ready_group_hook_forces_immediate_scheduler`：hook 使用 `VLLM_EDGE_LORA_READY_GROUP_SIZE` 配置 scheduler，但仍在 hook 边界 flush 当前 work。

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_ready_group_scheduler_flushes_by_batch_key or
   edge_lora_ready_group_scheduler_cross_request_returns_batch_plan or
   edge_lora_ready_group_scheduler_snapshots_activation or
   edge_lora_ready_group_scheduler_separates_dependency_stages or
   layer_routed_edge_lora_provider_submits_same_request_batch_plan or
   layer_routed_edge_lora_provider_rejects_cross_request_batch_plan or
   edge_lora_batch_plan_provider_preserves_item_order or
   edge_lora_batch_plan_provider_traces_summary or
   edge_lora_batch_plan_provider_requires_all_items or
   edge_lora_finish_hook_accepts_batch_future or
   edge_lora_provider_ready_group_key_tracks_scheduler_dims or
   layer_routed_ready_group_key_delegates_to_layer_provider or
   layer_routed_grouped_future_rejects_cross_dependency_stage or
   layer_routed_grouped_future_allows_explicit_cross_dependency_stage'
```

阶段结论：

- 现在 scheduler-side 已经有一个可测的 ready-group 暂存/flush 语义。
- 这仍不是 fused provider，也没有改变 serving 默认行为；它是后续把 LoRA hook 接到 grouped/fused provider 前的接口骨架。
- 关键边界进一步明确：跨请求可以形成 provider batch plan，但不能走 request-scope grouped residual future，也不能共享 activation residual cache。
- 默认 routed provider 不会假装支持跨请求 fused batch；它只接受同 request plan，跨 request plan 必须由后续真正 fused provider 显式消费。
- `EdgeLoRABatchPlanProvider` 把跨请求 plan 的 submit/finish contract 固化下来：它保留 request-scope metadata、结果顺序和 fail-closed 语义。下一步要把这个原型内部从 per-item submit 替换为真正 grouped/fused RPC 或 CUDA/C++ worker。
- batch-plan trace 已经能记录 batch size、request count 和 visible wait/hidden fraction；后续真实 fused worker 可以直接复用这些字段做 TTFT/TPOT attribution。
- hook 已经能完成 batch future，并能通过 env 配置 ready-group size；但当前 hook-local flush 还不是跨请求 accumulation scheduler，不能 claim 已实现 serving-level fused batching。
- 下一步应把该 scheduler 接到 opt-in hook 路径，先做单层/同 stage 的 request-scope grouped submit smoke，再看 provider calls/token、visible wait 和 hidden fraction 是否下降。

## 实验 14：opt-in ready-group hook 接入

目的：

- 把实验 13 的 ready-group scheduler 接到 LoRA layer hook，但保持默认 serving 行为不变。
- 新路径只在两个开关同时打开时启用：
  - `VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1`
  - `VLLM_EDGE_LORA_READY_GROUP_SCHEDULER=1`
- 当前接入采用 `max_group_size=1` immediate flush：每个 layer 仍在当前 forward 返回前拿到 exact residual，不延迟、不跨请求缓存 activation residual。
- 这一步验证 hook -> ready key -> scheduler -> grouped submit -> grouped finish 链路，不声称已经获得 grouped/fused 性能收益。

代码改动：

- `maybe_submit_edge_lora_remote_residual(...)`：
  - 默认仍走旧的 per-layer `submit_request_scope_residual(...)`；
  - opt-in 时优先创建/复用 immediate `punica_wrapper.edge_lora_ready_group_scheduler`；
  - 如果 wrapper 上已有非 immediate scheduler，hook 会替换为 `max_group_size=1` 的 scheduler，避免 layer-return hook 留下 pending work 后又回落到 per-layer submit；
  - 从 metadata 的 `edge_lora_provider_group_by_layer` 读取当前 layer 的 `group_id`；
  - 通过 scheduler `enqueue(...)` immediate flush 得到 grouped future。
- `maybe_finish_edge_lora_remote_residual(...)`：
  - grouped future 调用 `finish_grouped_request_scope_residuals(...)`；
  - 旧 per-layer future 仍调用 `finish_request_scope_residual(...)`。
- hook 条件放宽：
  - ready-group 路径不再要求 provider 同时实现旧的 per-layer submit/finish；
  - 后续真正 grouped/fused provider 可以只实现 grouped submit/finish。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 8 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_remote_residual_ready_group_scheduler_opt_in or
   edge_lora_ready_group_hook_supports_grouped_only_provider or
   edge_lora_ready_group_hook_forces_immediate_scheduler or
   edge_lora_remote_residual_ready_group_scheduler_needs_opt_in or
   edge_lora_ready_group_scheduler_flushes_by_batch_key or
   edge_lora_ready_group_scheduler_cross_request_returns_batch_plan or
   edge_lora_ready_group_scheduler_snapshots_activation or
   edge_lora_ready_group_scheduler_separates_dependency_stages'
```

阶段结论：

- ready-group scheduler 现在已经能从 LoRA hook opt-in 进入真实 submit/finish 链路。
- immediate flush 保持 request-scope exact residual correctness，但不会显著减少 provider calls/token。
- layer-return hook 被固定为 immediate flush 语义；多 item batching 不应通过改大这个 hook 内 scheduler 的 `max_group_size` 实现，否则会产生 pending residual 和当前 layer exact residual 之间的冲突。
- 真正的性能下一步需要扩大 scheduler 作用域：在同一 dependency stage 内收集多个 ready item，再调用 grouped/fused provider；跨 request 只能形成 `EdgeLoRABatchPlan`，不能直接走 same-request grouped residual submit。

## 实验 15：ready-group runtime submit/finish 封装

目的：

- 把实验 13/14 中的 scheduler outputs 变成一个 runtime-scope 可调用接口。
- 调用方不应该手写 `if output 是 grouped future / batch plan` 的分支；否则很容易把跨请求 batch plan 错误送进 same-request grouped submit。
- 该封装仍不是 fused provider，它只是把后续 fused provider 需要实现的 submit/finish contract 固定下来。

代码改动：

- 新增 `EdgeLoRAReadyGroupRuntime`：
  - `submit_ready_outputs(outputs)`：
    - `EdgeLoRAGroupedResidualFuture` 直接保留；
    - `EdgeLoRABatchPlan` 交给显式 batch-plan consumer；
    - 没有 batch-plan consumer 时 fail-closed。
  - `flush_scheduler(scheduler)`：统一 flush scheduler 并 submit outputs。
  - `finish_ready_outputs(futures)`：
    - grouped future 走 `finish_grouped_request_scope_residuals(...)`；
    - batch future 走 batch-plan consumer 的 `finish_batch_plan(...)`。
- 继续保留默认 routed provider 的安全边界：
  - same-request plan 可以走 `submit_batch_plan(...)`；
  - cross-request plan 默认拒绝，必须由真正 fused provider 或显式 `EdgeLoRABatchPlanProvider` 消费。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 7 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_ready_group_runtime_submits_and_finishes_batch_plan or
   edge_lora_ready_group_runtime_rejects_batch_plan_without_consumer or
   edge_lora_batch_plan_provider_preserves_item_order or
   edge_lora_batch_plan_provider_requires_all_items or
   edge_lora_ready_group_scheduler_cross_request_returns_batch_plan or
   layer_routed_edge_lora_provider_submits_same_request_batch_plan or
   layer_routed_edge_lora_provider_rejects_cross_request_batch_plan'
```

阶段结论：

- 现在有了从 ready scheduler outputs 到 submit/finish 的统一 runtime 接口。
- 跨请求 provider batching 的语义进一步固定：它可以 batch activation work，但 residual identity、结果顺序和 request-scope metadata 必须保留。
- 后续真正性能实现应替换 `EdgeLoRABatchPlanProvider` 内部的 per-item submit，改成一次 grouped/fused RPC 或 CUDA/C++ worker；接口层不用再变。

## 实验 16：EdgeLoRAResidualProvider batch-plan 单次远端请求原型

目的：

- 把实验 15 的 batch-plan consumer 从 per-item submit 推进到单 provider 的一次远端请求。
- 目标是验证：同 batch key 的多个 ready items 可以 concat activation/output template，调用一次 `_request_remote_delta(...)`，再按原始 row count 拆回每个 request/item。
- 这仍是 exact residual path：不跨请求缓存 activation residual，只把多个已 ready 的 activation work 合并成一个 provider request。

代码改动：

- `EdgeLoRABatchFuture` 增加：
  - `residuals`
  - `provider_meta`
- `EdgeLoRAResidualProvider.submit_batch_plan(...)`：
  - 检查 plan 非空；
  - 检查 input width、output width、wire dtype、adapter identity 一致；
  - 将所有 item 的 `x/output` flatten 后 concat；
  - 调用一次 `_request_remote_delta(...)`；
  - 按每个 item 的 row count split residual；
  - 在 `last_meta` 中记录：
    - `request_scope_batch_plan`
    - `batch_plan_item_count`
    - `batch_plan_cross_request`
    - `batch_plan_request_ids`
    - `batch_plan_row_counts`
  - 写入 `VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL`，trace layer 标记为 `__edge_lora_residual_batch_plan__`；
  - trace 同时保留 request/response payload bytes 和 provider roundtrip，方便真实 smoke 直接计算 batch plan calls/token。
- `EdgeLoRAResidualProvider.finish_batch_plan(...)`：
  - 返回 batch future 中保存的 per-item residuals。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 3 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_traces_batch_plan_remote_call or
   edge_lora_provider_submits_batch_plan_as_single_remote_call or
   edge_lora_provider_rejects_batch_plan_mismatched_dtype'
```

阶段结论：

- batch plan 已经不只是控制面接口；单 provider exact path 现在可以把多个 ready items 合并为一次远端请求。
- provider trace 已经能显式区分 batch-plan remote call，后续真实 serving smoke 可以直接检查 `request_scope_batch_plan=true`、`batch_plan_item_count`、`batch_plan_request_ids`、payload bytes 和 provider RTT。
- 安全边界仍保留：不同 dtype / adapter / shape 会拒绝，跨请求只合并 activation work，不共享 residual cache。
- 这还不是最终 CUDA/C++ fused worker；当前仍复用现有 remote worker 协议，只是在 provider 端把多 item request concat/split。下一步应在真实 serving smoke 中测 provider calls/token、payload、visible wait 和 quality。

## 实验 17：hook 外 ready-group accumulator 原型

目的：

- 把实验 16 的单 provider batch-plan submit 暴露给 hook 外 / serving-level scheduler。
- layer-return hook 为了 exact residual correctness 仍会立即 flush 当前 ready work；真正跨请求聚合应该发生在 hook 外更高层。
- accumulator 提供一个最小接口：enqueue 多个 activation-ready work，达到阈值自动 submit；未达到阈值时由上层显式 flush。

代码改动：

- 新增 `EdgeLoRAReadyGroupAccumulator`：
  - 内部组合 `EdgeLoRAReadyGroupScheduler` 和 `EdgeLoRAReadyGroupRuntime`；
  - `enqueue(...)`：收集 ready work，达到 `max_group_size` 时自动 submit；
  - `flush_submit()`：把 pending ready work 显式 flush 并 submit；
  - `finish(futures)`：统一 finish grouped future 或 batch future；
  - 默认 `force_batch_plan=True`，因此 hook 外 accumulator 会把同 request / cross request work 都交给 batch-plan provider，避免缺 grouped submit 时退回失败；
  - 支持显式 `batch_plan_provider`，因此可把跨 request `EdgeLoRABatchPlan` 交给 `EdgeLoRAResidualProvider.submit_batch_plan(...)`，走单次远端请求 concat/split。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 13 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_ready_group_accumulator_batches_cross_request_remote_call or
   edge_lora_ready_group_accumulator_flushes_pending_work or
   edge_lora_provider_submits_batch_plan_as_single_remote_call or
   edge_lora_provider_traces_batch_plan_remote_call or
   edge_lora_provider_rejects_batch_plan_mismatched_dtype or
   edge_lora_ready_group_runtime_submits_and_finishes_batch_plan or
   edge_lora_ready_group_runtime_rejects_batch_plan_without_consumer or
   edge_lora_ready_group_hook_forces_immediate_scheduler or
   edge_lora_finish_hook_accepts_batch_future or
   edge_lora_ready_group_scheduler_cross_request_returns_batch_plan or
   edge_lora_batch_plan_provider_preserves_item_order or
   edge_lora_batch_plan_provider_traces_summary or
   edge_lora_batch_plan_provider_requires_all_items'
```

阶段结论：

- 现在已经有 hook 外的 ready-work 聚合对象，可以在 serving scheduler 层收集多个 request 的同 batch key work。
- 在单 provider exact path 下，跨请求 ready work 可以合并为一次 `_request_remote_delta(...)`，再按 item 顺序拆回 residual。
- 仍不跨请求缓存 activation residual；每个 item 的 metadata/request ids 仍在 plan 和 trace 中保留。

## 实验 17：batch-plan 结构校验与 fail-closed 边界

目标：

- 在 grouped/fused provider 继续推进前，先守住 request-scope correctness。
- 防止手工构造或未来 scheduler bug 生成不一致的 `EdgeLoRABatchPlan`：
  - `items` 数量和 `ready_keys` 数量不一致；
  - 某个 `ready_key.batch_key` 不等于 plan 的 `batch_key`；
  - 也就是把不同 adapter、不同 dtype、不同 layer、不同 shape 或不同 dependency stage 的 ready work 错放进同一个 provider batch。

改动：

- `EdgeLoRABatchPlan.validate()`：
  - 检查 `len(items) == len(ready_keys)`；
  - 检查每个 `ready_key.batch_key == plan.batch_key`；
  - 不满足时抛 `EdgeLoRABatchPlanUnsupportedError`。
- 在四个入口调用校验：
  - `EdgeLoRAReadyGroupScheduler.flush_key(...)`：scheduler 生成 plan 后立即检查；
  - `EdgeLoRAReadyGroupRuntime._submit_batch_plan(...)`：runtime 在 provider 调用前检查；
  - `EdgeLoRABatchPlanProvider.submit_batch_plan(...)`：prototype consumer 入口检查；
  - `EdgeLoRAResidualProvider.submit_batch_plan(...)` 和 `LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan(...)`：真实/默认 provider 入口检查。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 6 passed |
| GPU3 post-check | idle |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_batch_plan_rejects_mismatched_ready_key_count or
   edge_lora_batch_plan_rejects_ready_key_outside_batch_key or
   edge_lora_ready_group_runtime_rejects_invalid_batch_plan or
   edge_lora_provider_submits_batch_plan_as_single_remote_call or
   edge_lora_batch_plan_provider_preserves_item_order or
   edge_lora_ready_group_runtime_submits_and_finishes_batch_plan'
```

结果：

```text
6 passed, 340 deselected
```

阶段结论：

- 这一步不直接降低 TTFT，但它是 request-scope overlap/grouped/fused provider 的必要安全边界。
- 后续 fused provider 可以假设 batch plan 已经通过结构一致性检查；如果未来要跨 request batching，也只能跨 request 合并同 `batch_key` 的 ready work，不能把 activation residual 当成跨请求 cache。
- qkv-only 仍只应作为 smoke/performance anchor；真正质量安全的 serving policy 需要在 full-module/quality gate 下验证。

## 实验 18：hook-level overlap 可观测性

目标：

- 现有 hook 执行顺序已经是：
  1. base linear output 出来；
  2. `maybe_submit_edge_lora_remote_residual(...)` 在本地 LoRA 计算前提交 provider future；
  3. 本地 `punica_wrapper.add_lora_linear(...)` 执行；
  4. `maybe_finish_edge_lora_remote_residual(...)` 等待 provider residual 并 add 回 output。
- 这说明 request 内 overlap 的基本形状已经存在，但之前 trace 只能看到最终 provider meta，不能明确回答：
  - 是否真的创建了 future；
  - future 是 single / grouped / batch-plan；
  - hook 层 submit-to-finish 窗口有多长；
  - finish 阶段实际等待了多久。

改动：

- 在 `vllm/lora/layers/base_linear.py` 增加 hook-level trace：
  - 新增 `lora_hook_submit` event；
  - 记录 `request_scope_overlap_path`：`single_future`、`ready_group`、`ready_group_flush`；
  - 记录 future summary：future 类型、group id、request ids、batch-plan size、是否 cross-request；
  - 在 `lora_hook_result` 中新增 `overlap_meta`：
    - `hook_finish_wait_ms`；
    - `hook_submit_to_finish_ms`；
    - `hook_hidden_ms`；
    - `hook_hidden_fraction`；
    - future summary。
- 扩展 provider meta summary，保留 `provider_ready_ms`，方便对齐 provider 侧 hidden fraction 与 hook 侧 hidden fraction。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 6 passed |
| GPU3 post-check | idle |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_remote_residual_submit_and_finish or
   edge_lora_remote_residual_ready_group_scheduler_opt_in or
   edge_lora_finish_hook_accepts_batch_future or
   edge_lora_batch_plan_rejects_mismatched_ready_key_count or
   edge_lora_batch_plan_rejects_ready_key_outside_batch_key or
   edge_lora_ready_group_runtime_rejects_invalid_batch_plan'
```

结果：

```text
6 passed, 340 deselected
```

阶段结论：

- 这一步不改变执行语义，但让 request 内 overlap 变成可验证对象。
- 后续真实 TTFT/TPOT 实验可以从 debug trace 同时看：
  - provider RTT / provider wait；
  - hook submit-to-finish 窗口；
  - hook hidden fraction；
  - single/grouped/batch-plan 路径选择。
- 如果 TTFT 仍高，可以区分是 provider 本身慢，还是 hook 层 overlap window 太短，或者 grouped/fused plan 没真正触发。

## 实验 19：batch-plan controlled benchmark

目标：

- 用可控 fake provider 验证 batch-plan/accumulator 的执行契约，而不是依赖真实 Jetson 抖动。
- 证明 hook 外 accumulator 可以把多个 ready item 变成一次 provider call，并保持 concat/split 语义。
- 明确这只是 contract benchmark，不是 Jetson 性能结论。

方法：

- 新增 `multiLora/experiments/run_edge_lora_batch_plan_benchmark_20260704.py`。
- 同一组 4 个 ready item，比较三种模式：
  - `per_item`：每个 item 独立 `submit_request_scope_residual(...)`；
  - `batch_plan_direct`：手工构造 `EdgeLoRABatchPlan`，直接调用 `submit_batch_plan(...)`；
  - `accumulator`：通过 `EdgeLoRAReadyGroupAccumulator` 收集 ready work 后 flush。
- fake provider 只记录远端调用次数和行数，因此结果可用来验证 contract，不受 Jetson socket/provider tail 影响。

结果：

| mode | remote calls | remote rows | mean elapsed ms | p95 elapsed ms |
|---|---:|---|---:|---:|
| per_item | 4 | [2, 2, 2, 2] | 0.6212 | 1.5808 |
| batch_plan_direct | 1 | [8] | 0.3025 | 0.3025 |
| accumulator | 1 | [8] | 0.3184 | 0.3184 |

验证：

```text
5090: .venv/bin/python multiLora/experiments/run_edge_lora_batch_plan_benchmark_20260704.py
remote_calls: per_item=4, batch_plan_direct=1, accumulator=1
```

阶段结论：

- `batch_plan_direct` 和 `accumulator` 都能把 4 个 ready item 合并为 1 次 provider call。
- 这证明 serving-level scheduler 后续有可用入口去减少同 batch key ready work 的 per-call RTT/codec/排队开销。
- 该实验不证明真实 Jetson latency 已下降；真实收益仍必须在 provider trace 中验证 `request_scope_batch_plan=true`、`batch_plan_item_count`、payload bytes、provider RTT 和 hook hidden fraction。
- 语义边界仍保持：跨请求可以合并 activation work 做一次计算，但 residual 必须按 item/request 拆回，不能跨请求缓存 activation residual。

## 实验 20：qkv-only 质量边界审计

触发问题：

- `stale=128` quality smoke 暴露：`all-cloud hot` 为 15/30，而当前 `ours` qkv-only stale=8/128 均为 0/30。
- 因此质量失败不能归因于 stale interval 本身；更可能来自 partial/qkv-only edge residual approximation，或 residual injection/coverage path。

时间线：

- 2026-06-28：为了把 Qwen3 runtime 中 fused `qkv_proj` 和 Jetson real-weight provider path 跑通，导出 layer0 fused-qkv LoRA 并做 smoke。这个阶段的目标是 runtime/backend bridge，不是质量等价。
- 2026-06-29：`openai_partial_placement_qkv_only_contrast_20260629` 把 qkv-only 作为 partial placement 性能策略。它将 p95 TTFT 从 four-module remote 的 7054.18ms 降到 570.86ms，provider rows 从 24 降到 10。
- 2026-07-03：copy quality smoke 改用 all-cloud hot 作为质量参照后，发现 qkv-only edge residual path 输出质量明显失败。

为什么会影响输出分布：

- full LoRA 不只修改 Q/K/V，还会修改 `o_proj` 以及 MLP 的 `gate_up/down` 等模块。
- 只注入 layer0 `qkv_proj` 等价于只应用 full LoRA 的一个局部子块；后续层看到的是半更新 hidden state，不是 full LoRA 的隐藏状态分布。
- 因此 qkv-only 可以作为低成本 smoke/performance anchor，但不能作为默认 quality-safe serving policy。

对下一阶段的约束：

- grouped/fused provider、request 内 overlap、batch scheduler 的默认验收口径必须基于 full-module 或明确 quality-gated placement。
- qkv-only 结果只能用于验证 provider path、trace 字段、batch-plan contract 和性能上限趋势。
- 任何 stale/cache/batch 优化若建立在 qkv-only 上，必须标记为 performance smoke，不可写成质量无损结论。
- 后续质量 gate 应至少比较：
  - all-cloud hot full LoRA；
  - 本地/full LoRA 或 all-edge/full LoRA；
  - edge-owned full-module exact residual；
  - edge-owned quality-aware partial placement；
  - qkv-only smoke 作为反例/低成本 anchor。

## 实验 21：hook 接入 batch-plan-only fused provider

目标：

- 实验 16-19 已经有 batch plan、runtime submit/finish、结构校验和 hook-level trace。
- 但 hook 的 ready-group 入口之前仍要求 provider 同时支持 `submit_grouped_request_scope_residuals(...)`，这会挡住未来更真实的 fused provider 形态：
  - cloud/LoRA hook 侧只负责生成 `ready_group_key(...)`；
  - 真正 grouped/fused submit 由显式 `edge_lora_batch_plan_provider` 消费 `EdgeLoRABatchPlan`；
  - provider 不一定需要实现 same-request grouped submit。

改动：

- `maybe_submit_edge_lora_remote_residual(...)` 中的 ready-group 条件从：
  - `ready_group_enabled && ready_group_key && submit_grouped_request_scope_residuals`
- 放宽为：
  - `ready_group_enabled && ready_group_key && (has batch_plan_provider || submit_grouped_request_scope_residuals)`。
- 如果 `punica_wrapper.edge_lora_batch_plan_provider` 存在：
  - 创建 `EdgeLoRAReadyGroupScheduler(..., force_batch_plan=True)`；
  - flush 后得到 `EdgeLoRABatchPlan`；
  - 由 `EdgeLoRAReadyGroupRuntime(..., batch_plan_provider=...)` 提交；
  - hook trace 中 future summary 标记 `edge_lora_batch_plan=true`、batch size 和 cross-request 状态。
- 如果没有 batch-plan provider，则保持原来的 same-request grouped submit 行为。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 5 passed |
| GPU3 post-check | idle |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_ready_group_hook_supports_batch_plan_only_provider or
   edge_lora_ready_group_hook_supports_grouped_only_provider or
   edge_lora_ready_group_hook_forces_immediate_scheduler or
   edge_lora_remote_residual_ready_group_scheduler_opt_in or
   edge_lora_finish_hook_accepts_batch_future'
```

结果：

```text
5 passed, 342 deselected
```

阶段结论：

- 现在 layer hook 已经能接入 batch-plan-only fused provider，而不是只能接 same-request grouped submit provider。
- 这更贴近最终系统形态：scheduler/hook 产生 request-scope-safe batch plan，fused provider 负责一次远端/CUDA/C++ grouped 执行，再按 item/request 拆回 residual。
- fail-closed 边界仍保留：没有 grouped submit 且没有 batch-plan provider 时，不会悄悄走错误的 grouped path。
- 下一步应把这个 hook 接到真实 serving smoke：检查 debug trace 中是否出现 `lora_hook_submit` + `edge_lora_batch_plan=true`，provider trace 中是否出现 `request_scope_batch_plan=true`，并比较 provider calls/token、TTFT、TPOT、quality gate。

## 实验 22：batch-plan cross-request identity 修正

目标：

- 补强实验 17/19/21 的 request-scope correctness 边界。
- 修复一个 trace/scheduler 语义问题：一个 ready item 本身可能来自 vLLM batched hidden state，metadata 中包含多个 request id；这种情况下即使 batch plan 只有一个 item，也应该标记为 cross-request activation work。
- 避免后续 scheduler 把“单 item、多 request”的 batch 误读为单 request exact path。

改动：

- `EdgeLoRABatchPlan.unique_request_ids`：
  - 展平所有 `ready_key.request_ids`；
  - 返回排序后的唯一 request id。
- `EdgeLoRABatchPlan.is_cross_request`：
  - 从原来的 `len(set(self.request_ids)) > 1` 改为 `len(self.unique_request_ids) > 1`；
  - 因此单个 item 只要包含多个 request id，也会被识别为 cross-request。
- `EdgeLoRABatchPlan.validate()`：
  - 新增空 plan 拒绝：`items=()` 时直接 fail-closed；
  - 保留 item/key 数量一致和 batch key 一致性检查。

验证：

| 验证项 | 结果 |
|---|---:|
| local py_compile | passed |
| 5090 py_compile | passed |
| 5090 targeted pytest | 10 passed |

targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_batch_plan_rejects_empty_plan or
   edge_lora_batch_plan_marks_multi_request_item_cross_request or
   edge_lora_ready_group_runtime_rejects_batch_plan_without_consumer or
   edge_lora_batch_plan_rejects_mismatched_ready_key_count or
   edge_lora_batch_plan_rejects_ready_key_outside_batch_key or
   edge_lora_ready_group_runtime_rejects_invalid_batch_plan or
   edge_lora_provider_submits_batch_plan_as_single_remote_call or
   edge_lora_provider_traces_batch_plan_remote_call or
   edge_lora_ready_group_accumulator_batches_cross_request_remote_call or
   edge_lora_ready_group_accumulator_flushes_pending_work'
```

结果：

```text
10 passed, 339 deselected
```

阶段结论：

- batch-plan 的 cross-request 标记现在覆盖两种情况：
  - 多个 ready item 来自不同 request；
  - 单个 ready item 内部已经包含多个 request。
- 这不改变“可以跨请求 batching activation work”的方向，但让 trace/scheduler 更准确地区分 cross-request activation work 与单 request residual path。
- 空 plan 会在 runtime/provider 前 fail-closed，避免未来 scheduler bug 生成无意义 provider batch。
- request-scope cache gate 仍是主约束：可以跨请求合并计算，不可以跨请求复用 activation residual cache。

## 实验 23：batch-plan-only hook contract smoke

目标：

- 在不启动 vLLM server 的情况下，用真实 hook 函数验证 batch-plan-only provider 路径：
  - `maybe_submit_edge_lora_remote_residual(...)`；
  - `EdgeLoRAReadyGroupScheduler(force_batch_plan=True)`；
  - `EdgeLoRAReadyGroupRuntime(..., batch_plan_provider=...)`；
  - `maybe_finish_edge_lora_remote_residual(...)`。
- 验证没有 same-request grouped submit provider 时，hook 也能通过显式 batch-plan provider 完成 submit/finish。
- 验证单个 ready item 内部包含两个 request id 时，hook trace 和 provider meta 都标记 cross-request。

方法：

- 新增 `multiLora/experiments/run_edge_lora_batch_plan_hook_smoke_20260704.py`。
- 构造 dummy layer/wrapper：
  - `edge_lora_residual_provider` 只提供 `ready_group_key(...)`；
  - `edge_lora_batch_plan_provider` 只提供 `submit_batch_plan(...)` / `finish_batch_plan(...)`；
  - metadata 同时包含 `req_a` 和 `req_b`；
  - env 打开 `VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1`、`VLLM_EDGE_LORA_READY_GROUP_SCHEDULER=1`。
- 在 5090 上运行脚本生成 JSON、MD 和 hook debug trace。

结果：

| 字段 | 结果 |
|---|---:|
| future type | `EdgeLoRABatchFuture` |
| plan count | 1 |
| plan size | 1 |
| plan is cross request | true |
| unique request ids | `req_a`, `req_b` |
| submit events | 1 |
| result events | 1 |
| residual applied | true |

关键 trace：

- `lora_hook_submit`：
  - `request_scope_overlap_path=ready_group_flush`；
  - `future.edge_lora_batch_plan=true`；
  - `future.edge_lora_batch_plan_cross_request=true`。
- `lora_hook_result`：
  - `provider_meta.edge_lora_batch_plan_finished=true`；
  - `provider_meta.edge_lora_batch_plan_unique_request_count=2`；
  - `provider_meta.edge_lora_batch_plan_unique_request_ids=["req_a", "req_b"]`。

验证：

```text
5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  multiLora/experiments/run_edge_lora_batch_plan_hook_smoke_20260704.py

.venv/bin/python \
  multiLora/experiments/run_edge_lora_batch_plan_hook_smoke_20260704.py
```

结果：

```text
plan_is_cross_request: true
```

阶段结论：

- hook-level batch-plan-only contract 已跑通：hook 不再依赖 same-request grouped submit provider。
- 单 item、多 request 的真实 batched-shape 场景会被标记为 cross-request activation work。
- 这仍不是真实 vLLM serving latency 结果；它证明的是 hook contract、trace 字段和 request identity 边界。
- 下一步才是启动/复用真实 8016/8020 serving，把该 hook contract 接到 OpenAI path，检查 provider trace 是否出现 `request_scope_batch_plan=true`，并测 provider calls/token、TTFT、TPOT、quality gate。

## 实验 24：真实 8020 serving batch-plan 路由修复

目标：

- 把实验 23 的 hook batch-plan contract 接到真实 OpenAI serving path。
- 验证 `LayerRoutedEdgeLoRAResidualProvider` 不再把 batch-plan 入口退回 same-request grouped future，而是转发给同层 child provider 的 exact batch-plan remote call。
- 保持 request-scope 质量约束：`stale=1`、`async_refresh=0`、`cache_row_bucket=128`、`cache_row_bucket_prewarm=1`，不启用跨请求 activation residual cache。

先得到的负结果：

- 8020 server 启动时已经有 `VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1`。
- `punica_metadata` 显示 `has_batch_plan_provider=true`。
- 但 provider trace 仍然只有：
  - `__edge_lora_grouped_request_scope__`
  - `model.layers.0.self_attn.qkv_proj`
  - `model.layers.0.self_attn.o_proj`
  - `model.layers.0.mlp.gate_up_proj`
  - `model.layers.0.mlp.down_proj`
- `provider_batch_plan_rows=0`，`lora_hook_submit` future 仍是 `EdgeLoRAGroupedResidualFuture`。

原因：

- hook 确实创建了 batch-plan provider。
- 但 `LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan(...)` 的默认实现对 same-request plan 调用了 `submit_grouped_request_scope_residuals(...)`。
- 因此真实 serving 路径只是“进入了 batch-plan API”，没有真正走 child provider 的 concat/split 单次 remote request。

修复：

- `LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan(...)`：
  - 校验 plan 内 item 都属于 `plan.batch_key.layer_name`；
  - 找到同层 child provider；
  - 如果 child provider 支持 `submit_batch_plan(...)`，直接转发；
  - 只有没有 child batch-plan 能力时，same-request plan 才保留旧 grouped fallback；
  - cross-request plan 在没有 fused/batch-plan child provider 时继续 fail-closed。
- `LayerRoutedEdgeLoRAResidualProvider.finish_batch_plan(...)`：
  - 能识别 child 返回的 `EdgeLoRABatchFuture`；
  - 调用 child provider 的 `finish_batch_plan(...)`；
  - 将 child `last_meta` 回写到 routed provider，并补 group metadata。
- hook debug 的 provider meta summary 补充：
  - `request_scope_batch_plan`
  - `batch_plan_item_count`
  - `batch_plan_cross_request`
  - `batch_plan_request_ids`
  - `batch_plan_row_counts`
  - provider group metadata

新增/更新测试：

```text
5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'layer_routed_edge_lora_provider_forwards_batch_plan_to_child or
   layer_routed_edge_lora_provider_submits_same_request_batch_plan or
   layer_routed_edge_lora_provider_rejects_cross_request_batch_plan or
   edge_lora_provider_submits_batch_plan_as_single_remote_call or
   edge_lora_ready_group_hook_supports_batch_plan_only_provider' -v
```

结果：

```text
5 passed, 346 deselected, 16 warnings
```

真实 serving smoke：

| 配置 | 值 |
|---|---|
| server | 5090 GPU3, port 8020 |
| base | Qwen3-0.6B |
| edge workers | Jetson 9180/9181/9182/9183 |
| policy | layer0 qkv/o/gate_up/down full modules mixed |
| request | 1 |
| max tokens | 8 |
| stale | 1 |
| async refresh | 0 |
| batch-plan provider | on |

结果：

| 指标 | 值 |
|---|---:|
| p95 TTFT | 4812.93 ms |
| p95 TPOT | 250.25 ms |
| p95 e2e | 6564.67 ms |
| throughput | 0.152 req/s |
| SLO | 0.0 |

Trace 证据：

| 字段 | 结果 |
|---|---:|
| provider rows | 32 |
| provider layer counts | `__edge_lora_residual_batch_plan__`: 32 |
| provider batch-plan rows | 32 |
| hook submit batch-plan rows | 32 |
| hook result batch-plan rows | 32 |
| hook future type | `EdgeLoRABatchFuture` |

首条 provider batch-plan trace：

```json
{
  "layer_name": "__edge_lora_residual_batch_plan__",
  "request_scope_batch_plan": true,
  "batch_plan_item_count": 1,
  "batch_plan_cross_request": false,
  "batch_plan_row_counts": [29],
  "provider_roundtrip_ms": 284.60
}
```

阶段结论：

- 真实 8020 OpenAI serving path 已经从 grouped fallback 修正为 child provider exact batch-plan remote call。
- provider trace 与 hook result trace 都能看到 `request_scope_batch_plan=true`。
- 当前性能仍然不好，原因不是 batch-plan 没接上，而是当前每个 dependency point 的 plan size 仍为 1；它减少了错误路由，但还没有把多个 ready item 合并到一次更大的 grouped/fused RPC。
- 因此这个实验完成的是“真实 serving 接入与观测闭环”，不是最终 TTFT/TPOT 优化完成。

## 实验 25：deferred ready-group flush 原型

目标：

- 解释并修正实验 24 中 `batch_plan_item_count=1` 的直接原因之一：当前 hook 在每个 layer 内 submit 后马上 flush/finish，scheduler 没有窗口收集第二个同 key ready item。
- 提供一个 opt-in 的 deferred flush 机制，为后续 request-level scheduler / 更大窗口 grouped/fused provider 做接口准备。
- 保持 request-scope 边界：deferred 只暂存 activation-ready work；flush 后的 residual 只按 scheduler item id 在当前 scheduler 内临时回填，不写入跨请求/global activation residual cache。

实现：

- 新增 `EdgeLoRAPendingBatchFuture`：
  - 记录 `scheduler`、`batch_key`、`item_id`、`provider_start_s`、`group_id`；
  - 表示 ready item 已入队，但尚未提交 provider。
- `EdgeLoRAReadyGroupScheduler.enqueue(..., defer_until_finish=True)`：
  - 未达到 `max_group_size` 时返回 pending future，而不是立刻返回 `None` 后被 hook 强制 `flush_all()`；
  - 每个 item 分配稳定 `edge_lora_item_id`。
- `EdgeLoRAReadyGroupRuntime.finish_ready_outputs(...)`：
  - 遇到 pending future 时 flush 对应 `batch_key`；
  - submit/finish 这一批 grouped/batch-plan work；
  - 将同批 residual 按 item id 临时存回 scheduler；
  - 后续同批 pending future finish 时直接取自己的 residual，不重复 provider submit。
- hook 新增 opt-in 环境变量：
  - `VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH=1`
  - 默认关闭，现有 serving 路径仍保持立即 flush 行为。
- hook trace 新增 pending summary：
  - `edge_lora_pending_batch`
  - `edge_lora_pending_item_id`
  - `edge_lora_pending_layer_name`
  - `edge_lora_pending_group_id`

验证：

```text
5090:
.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_ready_group_runtime_deferred_flush_reuses_batch_results or
   edge_lora_ready_group_hook_can_defer_flush_to_finish or
   edge_lora_ready_group_hook_forces_immediate_scheduler or
   edge_lora_ready_group_hook_supports_batch_plan_only_provider or
   layer_routed_edge_lora_provider_forwards_batch_plan_to_child' -v
```

结果：

```text
5 passed, 348 deselected, 16 warnings
```

新增测试覆盖：

- `test_edge_lora_ready_group_hook_can_defer_flush_to_finish`
  - 打开 `VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH=1`；
  - submit 返回 `EdgeLoRAPendingBatchFuture`；
  - provider 不立即 submit；
  - finish 时触发一次 grouped submit 并应用 residual；
  - hook trace path 为 `ready_group_deferred`。
- `test_edge_lora_ready_group_runtime_deferred_flush_reuses_batch_results`
  - 两个同 key item 都 pending；
  - finish 第一个 pending future 时一次 flush size=2；
  - finish 第二个 pending future 时直接取临时 residual；
  - provider submit 只发生一次。

阶段结论：

- 现在已经有 request-scope 安全的“延迟 flush / 批结果回填”接口。
- 这仍不是最终真实 serving 性能结论：当前 LoRA layer 调用顺序通常在一个 module 的 finish 前不会自然出现第二个同 key item，因此真实 8020 的 plan size 可能仍为 1。
- 它解决的是 scheduler/runtime contract：后续一旦把收集窗口提升到 request-level 或 dependency-stage-level，就可以复用这套 pending handle 和 item-id result routing。
- 下一步应该做两件事：
  1. 在 request/dependency-stage 级别收集多个 ready item，再统一 flush；
  2. 对同 stage 的多个 module 做真正 fused/coalesced provider，而不是只靠 layer-local hook 等待自然聚合。

## 实验 26：真实 8020 deferred flush serving smoke

目标：

- 把实验 25 的 deferred flush 原型接到真实 8020 OpenAI serving。
- 验证 `VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH=1` 在真实 path 下是否生效。
- 检查 layer-local deferred flush 能否自然把 `batch_plan_item_count` 从 1 提升到更大。

配置：

| 项 | 值 |
|---|---|
| server | 5090 GPU3, port 8020 |
| base | Qwen3-0.6B |
| edge workers | Jetson 9180/9181/9182/9183 |
| policy | layer0 qkv/o/gate_up/down full modules mixed |
| request | 1 |
| max tokens | 8 |
| stale | 1 |
| async refresh | 0 |
| batch-plan provider | on |
| deferred ready-group flush | on |

命令关键环境变量：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_READY_GROUP_SCHEDULER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=4
VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=1
VLLM_EDGE_LORA_ASYNC_REFRESH=0
```

结果：

| 指标 | 值 |
|---|---:|
| p95 TTFT | 4790.69 ms |
| p95 TPOT | 291.64 ms |
| p95 e2e | 6540.55 ms |
| throughput | 0.153 req/s |
| SLO | 0.0 |

Trace 证据：

| 字段 | 结果 |
|---|---:|
| provider rows | 32 |
| provider layer counts | `__edge_lora_residual_batch_plan__`: 32 |
| provider batch-plan rows | 32 |
| provider batch-plan item counts | `1`: 32 |
| hook submit paths | `ready_group_deferred`: 32 |
| hook future type | `EdgeLoRAPendingBatchFuture`: 32 |
| hook pending submits | 32 |
| hook result pending | 32 |
| hook result batch-plan meta | 32 |
| hook finish wait mean | 186.87 ms |
| hook finish wait p95 | 1760.51 ms |
| hook hidden fraction mean | 0.0058 |

首条 hook submit：

```json
{
  "path": "ready_group_deferred",
  "future": {
    "edge_lora_pending_batch": true,
    "edge_lora_pending_item_id": 0,
    "edge_lora_pending_layer_name": "model.layers.0.self_attn.qkv_proj",
    "future_type": "EdgeLoRAPendingBatchFuture"
  }
}
```

首条 provider batch-plan：

```json
{
  "layer_name": "__edge_lora_residual_batch_plan__",
  "request_scope_batch_plan": true,
  "batch_plan_item_count": 1,
  "batch_plan_cross_request": false,
  "batch_plan_row_counts": [29],
  "provider_roundtrip_ms": 282.42
}
```

阶段结论：

- deferred flush 在真实 serving 中确实生效：hook submit 全部变成 `ready_group_deferred`，future 全部是 `EdgeLoRAPendingBatchFuture`。
- 但 `batch_plan_item_count` 仍然全部为 1，说明 layer-local deferred flush 没有自然形成更大的 batch。
- hidden fraction mean 只有 0.0058，说明 provider work 仍主要暴露在 finish 等待路径上，没有被本地 LoRA compute 有效隐藏。
- 因此 TTFT/TPOT 基本没有改善：这不是 deferred contract 失败，而是当前收集窗口太小。
- 下一步必须把 scheduler 提升到 request/dependency-stage 级别，或者构造同 stage 多 module 的 coalesced/fused provider；继续在单 layer hook 内等待自然聚合不会解决 TTFT/TPOT。

## 实验 27：dependency-stage accumulator flush contract

目标：

- 承接实验 26 的结论：layer-local deferred flush 生效但窗口太小。
- 为 request/dependency-stage scheduler 增加最小可测试原语：只 flush 当前 dependency stage 的 ready work，保留后续 stage 的 pending work。
- 在同一 stage 内允许形成 batch-plan remote call，但继续保持跨 stage fail-closed。

实现：

- `EdgeLoRAReadyGroupScheduler.pending_keys()`：
  - 暴露当前 pending batch keys；
  - 避免 accumulator 直接访问 scheduler 内部 `_pending`。
- `EdgeLoRAReadyGroupAccumulator.pending_count_stage(stage)`：
  - 统计某个 dependency stage 的 pending item 数。
- `EdgeLoRAReadyGroupAccumulator.flush_submit_stage(stage)`：
  - 只 flush `batch_key.dependency_stage == stage` 的 keys；
  - 将 ready outputs 交给 runtime submit；
  - 其它 stage 的 pending work 保持不动。

验证：

```text
5090:
.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_ready_group_accumulator_flushes_one_dependency_stage or
   edge_lora_ready_group_accumulator_stage_batches_cross_request or
   edge_lora_ready_group_accumulator_batches_cross_request_remote_call or
   edge_lora_ready_group_accumulator_flushes_pending_work or
   edge_lora_ready_group_scheduler_separates_dependency_stages or
   layer_routed_grouped_future_rejects_cross_dependency_stage or
   layer_routed_grouped_future_allows_explicit_cross_dependency_stage' -v
```

结果：

```text
7 passed, 348 deselected, 16 warnings
```

新增测试覆盖：

- `test_edge_lora_ready_group_accumulator_flushes_one_dependency_stage`
  - 同一个 request 中同时 enqueue `qkv_proj(attention_input)` 和 `o_proj(attention_output)`；
  - `flush_submit_stage("attention_input")` 只提交 qkv；
  - `attention_output` 仍 pending；
  - 再 flush `attention_output` 才提交 o_proj。
- `test_edge_lora_ready_group_accumulator_stage_batches_cross_request`
  - 同一 stage、同一 layer 的 `req_a/req_b` 被 `flush_submit_stage("attention_input")` 合成一次 batch-plan remote call；
  - provider 只收到一次 remote request；
  - `batch_plan_item_count=2`；
  - `batch_plan_cross_request=true`，但不缓存 activation residual。
- 旧测试继续覆盖：
  - scheduler 会把不同 dependency stage 分开；
  - routed grouped future 默认拒绝跨 dependency stage；
  - 只有显式 `allow_cross_dependency=true` 才允许跨 stage group。

阶段结论：

- 现在已经有 request/dependency-stage scheduler 的最小执行原语。
- 它比 layer-local deferred flush 更接近最终目标：可以在“当前 stage 所需 activation 都 ready”时统一 flush，并保留下游 stage。
- 这还没有接入真实 vLLM request lifecycle，所以不是 serving 性能结论。
- 下一步应做 request-scope coordinator：在一次 forward/request 的控制面收集同 stage ready items，调用 `flush_submit_stage(stage)`，然后把结果按 item id 回填到对应 layer output。

## 实验 28：request-scope coordinator contract

目标：

- 在实验 27 的 stage flush 原语之上，补齐 request-scope coordinator contract。
- 让未来真实 request lifecycle 可以：
  - 收集同 stage ready items；
  - 一次 flush 当前 stage；
  - 按 item id 把 residual 回填到对应 layer output；
  - 保留后续 dependency stage 的 pending work。
- 继续不接入默认 serving path，避免在没有 request lifecycle 验证前改变线上行为。

实现：

- `EdgeLoRAReadyGroupScheduler.enqueue_pending(...)`：
  - 只入队 ready work；
  - 返回 `EdgeLoRAPendingBatchFuture`；
  - 暂时禁用 `max_group_size` 自动 flush，避免 coordinator 还没决定 stage boundary 时提前提交。
- 新增 `EdgeLoRARequestScopeCoordinator`：
  - `enqueue_ready(...) -> item_id`
  - `pending_count_stage(stage)`
  - `flush_stage(stage) -> completed_item_ids`
  - `pop_result(item_id)`
  - `pending_item_count()`
- coordinator 内部复用：
  - `EdgeLoRAReadyGroupAccumulator`
  - `flush_submit_stage(stage)`
  - scheduler 的 item id residual routing

验证：

```text
5090:
.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_request_scope_coordinator_flushes_stage_results or
   edge_lora_request_scope_coordinator_keeps_later_stage_pending or
   edge_lora_ready_group_accumulator_flushes_one_dependency_stage or
   edge_lora_ready_group_accumulator_stage_batches_cross_request or
   edge_lora_ready_group_runtime_deferred_flush_reuses_batch_results or
   layer_routed_grouped_future_rejects_cross_dependency_stage' -v
```

结果：

```text
6 passed, 351 deselected, 16 warnings
```

新增测试覆盖：

- `test_edge_lora_request_scope_coordinator_flushes_stage_results`
  - coordinator 收集 `req_a/req_b` 两个同 stage ready item；
  - `flush_stage("attention_input")` 触发一次 batch-plan remote call；
  - remote `x_flat` 为 `(2, 3)`；
  - `pop_result(item_id)` 分别拿回对应 residual；
  - pending item 清空。
- `test_edge_lora_request_scope_coordinator_keeps_later_stage_pending`
  - coordinator 同时收集 `attention_input` 和 `attention_output`；
  - flush input stage 只完成 input item；
  - output item 不被 provider 提交；
  - 证明 request-scope coordinator 仍保留 dependency-stage 边界。

阶段结论：

- 现在已有 request-scope coordinator 的核心 contract。
- 它给后续真实 serving 接入提供了明确接口：layer hook 不再自己决定 flush，而是把 ready item 交给 request coordinator，由 coordinator 在 dependency-stage boundary 统一提交。
- 这仍不是性能结果；下一步必须找到/接入 vLLM request lifecycle 中可靠的 stage boundary，否则真实 8020 仍会退回 layer-local 的 `batch_plan_item_count=1`。

## 实验 29：stage coordinator controlled benchmark

目标：

- 用可控脚本对比 layer-local deferred 与 request-scope coordinator 的调用形态差异。
- 验证 coordinator 能把同 stage ready work 合成一次 batch-plan remote call。
- 验证后续 dependency stage 在当前 stage flush 时保持 pending。

方法：

- 新增 `multiLora/experiments/run_edge_lora_stage_coordinator_benchmark_20260704.py`。
- 使用 fake provider 复用真实 `EdgeLoRAResidualProvider.submit_batch_plan(...)` concat/split 逻辑。
- 对比两种模式：
  - `layer_local_deferred`：每个 pending item 在自己的 finish 点 drain；
  - `request_scope_coordinator`：先收集两个同 stage ready item，再统一 `flush_stage("attention_input")`。
- 额外检查 `cross_stage_boundary`：
  - enqueue `attention_input` 和 `attention_output`；
  - flush input stage；
  - 确认 output stage 未被提前完成。

验证：

```text
5090:
.venv/bin/python -m py_compile \
  multiLora/experiments/run_edge_lora_stage_coordinator_benchmark_20260704.py

.venv/bin/python \
  multiLora/experiments/run_edge_lora_stage_coordinator_benchmark_20260704.py
```

结果：

| mode | remote calls | remote rows | batch item count | cross request | pending |
|---|---:|---|---:|---|---:|
| layer_local_deferred | 2 | [1, 1] | 1 | false | 0 |
| request_scope_coordinator | 1 | [2] | 2 | true | 0 |

Cross-stage boundary：

| 字段 | 结果 |
|---|---|
| input completed | `[0]` |
| output completed after input flush | false |
| output completed after output flush | `[1]` |
| remote calls | 2 |

阶段结论：

- 这个 controlled benchmark 直接复现了真实 8020 deferred smoke 的问题：layer-local deferred 仍是每个 item 单独 remote call。
- request-scope coordinator 可以把同 stage ready work 合成一次 batch-plan remote call：remote calls 从 2 降到 1，`batch_plan_item_count` 从 1 提升到 2。
- dependency-stage 边界仍然成立：flush input stage 不会提前完成 output stage。
- 下一步已经很明确：把真实 vLLM request lifecycle 中的同 stage ready work 接入 coordinator，而不是继续优化 layer-local deferred hook。

## 下一步

## 实验 30：ForwardContext-scoped request coordinator hook

目标：

- 把实验 28/29 的 request-scope coordinator contract 接到真实 LoRA
  linear hook 的生命周期里。
- 证明 coordinator 不挂在全局 provider/cache 上，而是跟随一次
  `ForwardContext` 生命周期存在，避免 activation residual 变成跨
  forward/request 的隐式缓存。
- 保持默认关闭；这一步只提供安全容器和 trace 路径，不宣称已经提升
  TTFT。

实现：

- 新增 `EdgeLoRACoordinatedPendingFuture`，表示由 request-scope
  coordinator 管理的 pending residual item。
- `VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1` 时，
  `maybe_submit_edge_lora_remote_residual(...)`：
  - 从 `get_forward_context().additional_kwargs` 获取或创建
    `EdgeLoRARequestScopeCoordinator`；
  - key 包含 `id(provider)`、`max_group_size` 和 `force_batch_plan`；
  - enqueue ready item 后返回 `EdgeLoRACoordinatedPendingFuture`；
  - trace path 记录为 `request_scope_coordinator`。
- `maybe_finish_edge_lora_remote_residual(...)`：
  - 先尝试从 coordinator pop 已完成 residual；
  - 若未完成，则 flush 当前 item 的 dependency stage；
  - 再按 item id pop result 并加回 output。

验证：

```text
本地:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py

5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_hook_request_scope_coordinator_is_forward_scoped or
   edge_lora_request_scope_coordinator_flushes_stage_results or
   edge_lora_request_scope_coordinator_keeps_later_stage_pending' -v
```

结果：

```text
3 passed, 355 deselected, 16 warnings
```

新增测试：

- `test_edge_lora_hook_request_scope_coordinator_is_forward_scoped`
  - 在两个不同 `ForwardContext` 中复用同一个 provider；
  - 两次 hook 都走 `EdgeLoRACoordinatedPendingFuture`；
  - 第二次 future 的 coordinator 与第一次不是同一个对象；
  - 两次 residual 都能独立 flush/pop/add；
  - remote calls 为 `[1, 1]` rows，符合当前 linear-local finish
    窗口。

阶段结论：

- request-scope coordinator 现在已有真实 hook 接入点，并且生命周期由
  `ForwardContext` 限定。
- 这一步证明了 correctness/lifecycle，不证明性能提升。
- 当前 `base_linear` 的 submit/finish 结构仍要求每个 linear 返回前把
  residual 加回 output，因此它会在当前 item 的 finish 点 flush stage；
  如果没有更高层 stage boundary，真实 serving 仍可能表现为
  `batch_plan_item_count=1`。
- 下一步必须把 flush boundary 上移到模型层级：
  - attention input stage：`qkv_proj` residual 必须在 attention 前完成；
  - attention output stage：`o_proj` residual 必须在 residual add 前完成；
  - mlp input stage：`gate_up_proj` residual 必须在 activation/down 前完成；
  - mlp output stage：`down_proj` residual 必须在 layer residual add 前完成。
- 对 Qwen/Qwen2/Qwen3 这类结构，候选接入点是 attention/MLP/decoder-layer
  wrapper，而不是继续只在 generic linear hook 内扩大窗口。
- qkv-only 只能保留为系统 smoke/反例；后续 TTFT 优化必须以 full modules
  或经过 quality 校准的 partial placement 为前提。

## 实验 31：Qwen/Qwen3 model-level dependency stage boundary hook

目标：

- 在实验 30 的 ForwardContext-scoped coordinator 基础上，补上模型层级
  dependency stage flush boundary。
- 避免所有 flush 都被困在 generic linear hook 的当前 item finish 点。
- 先以 Qwen2/Qwen3 作为当前实验模型族的最小真实接入对象。

实现：

- 新增通用 helper：
  - `flush_edge_lora_request_scope_stage(dependency_stage)`
  - 只在 `VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1` 时启用；
  - 从当前 `ForwardContext.additional_kwargs` 中找到所有
    request-scope coordinator；
  - 对指定 dependency stage 调用 `coordinator.flush_stage(stage)`；
  - trace event：`lora_request_scope_stage_flush`。
- 在 Qwen2/Qwen3 里接入自然 stage boundary：
  - `attention_input`：`qkv_proj` 后、q/k/v split 前；
  - `attention_output`：`o_proj` 后、attention module 返回前；
  - `mlp_input`：`gate_up_proj` 后、`SiluAndMul` 前；
  - `mlp_output`：`down_proj` 后、MLP 返回前。
- Qwen3 的 MLP 复用 Qwen2MLP，因此 `mlp_input/mlp_output` 边界由
  Qwen2MLP 同时覆盖 Qwen3。

验证：

```text
本地:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  vllm/model_executor/models/qwen2.py \
  vllm/model_executor/models/qwen3.py \
  tests/lora/test_layers.py

5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  vllm/model_executor/models/qwen2.py \
  vllm/model_executor/models/qwen3.py \
  tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_request_scope_stage_flush_helper or
   edge_lora_hook_request_scope_coordinator_is_forward_scoped or
   edge_lora_request_scope_coordinator_flushes_stage_results or
   edge_lora_request_scope_coordinator_keeps_later_stage_pending' -v
```

结果：

```text
5 passed, 355 deselected, 16 warnings
```

新增测试：

- `test_edge_lora_request_scope_stage_flush_helper`
  - 一个 `ForwardContext` 中放入两个 coordinator；
  - helper 对同一 stage flush 两个 coordinator；
  - unrelated key 不会被误 flush。
- `test_edge_lora_request_scope_stage_flush_helper_is_opt_in`
  - 未打开 `VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR` 时 helper no-op；
  - coordinator 不被 flush。

阶段结论：

- 现在已经有真实模型层级的 stage boundary hook，而不仅是受控
  coordinator benchmark。
- 这个改动仍是 opt-in，不改变默认 serving 行为。
- 它为 request 内 overlap/grouped flush 提供了必要入口：后续可以让
  `maybe_finish_edge_lora_remote_residual(...)` 在遇到 coordinated future
  时先等待模型层 stage flush 的结果，而不是总是在 linear-local finish
  中主动 flush 当前 stage。
- 下一步要做真实 8020/Qwen3 复跑：
  - 打开 `VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1`；
  - 打开 request-scope overlap；
  - 使用 full modules/mixed policy，而不是 qkv-only；
  - 检查 debug trace 是否出现 `lora_request_scope_stage_flush`；
  - 检查 provider `batch_plan_item_count` 是否从 1 增大；
  - 若仍为 1，说明 linear finish 仍提前 drain，需要增加“等待模型层
    flush”的 pending future 行为。

## 实验 32：wait-for-stage-flush coordinated future

目标：

- 修复实验 31 暴露的关键风险：即使模型层已有 stage boundary，
  generic linear finish 仍可能提前 `flush_stage(...)`，导致 batching window
  仍退回 `batch_plan_item_count=1`。
- 让 coordinated future 可以等待模型层 stage flush，再把 residual 原地加回
  captured output。

实现：

- `EdgeLoRACoordinatedPendingFuture` 新增：
  - `output`
  - `applied`
- 新增 opt-in 开关：
  - `VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1`
- 在 `maybe_finish_edge_lora_remote_residual(...)` 中：
  - coordinated future 若启用 wait mode，不再主动 flush；
  - trace `skip_reason="waiting_for_stage_flush"`；
  - 直接返回当前 output。
- 在 `flush_edge_lora_request_scope_stage(stage)` 中：
  - 先 flush 当前 stage 的 coordinator；
  - 再遍历当前 `ForwardContext` 保存的 coordinated pending futures；
  - 对匹配 stage 的 future，按 item id `pop_result(...)`；
  - 将 residual `add_` 到 captured output；
  - 标记 `future.applied=True`。

验证：

```text
本地:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  vllm/model_executor/models/qwen2.py \
  vllm/model_executor/models/qwen3.py \
  tests/lora/test_layers.py

5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  vllm/model_executor/models/qwen2.py \
  vllm/model_executor/models/qwen3.py \
  tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -k \
  'edge_lora_hook_waits_for_model_stage_flush or
   edge_lora_request_scope_stage_flush_helper or
   edge_lora_hook_request_scope_coordinator_is_forward_scoped or
   edge_lora_request_scope_coordinator_flushes_stage_results or
   edge_lora_request_scope_coordinator_keeps_later_stage_pending' -v
```

结果：

```text
6 passed, 355 deselected, 16 warnings
```

新增测试：

- `test_edge_lora_hook_waits_for_model_stage_flush`
  - 打开 `VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1`；
  - linear submit 返回 coordinated pending future；
  - linear finish 不触发 provider remote call；
  - output 在 linear finish 后仍未加 residual；
  - 调用 `flush_edge_lora_request_scope_stage("attention_input")` 后才触发
    provider remote call；
  - residual 原地加回 output；
  - `future.applied=True`。

阶段结论：

- 现在 batching window 已经能从 linear-local finish 移到模型层 dependency
  stage flush。
- 这仍是 opt-in 原型，不改变默认 serving 行为。
- 下一步真实 serving 复跑的成功标准更明确：
  - debug trace 中出现 `waiting_for_stage_flush`；
  - debug trace 中出现 `lora_request_scope_stage_flush`；
  - provider trace 的 `batch_plan_item_count` 应该在同 stage 有多个 ready
    items 时大于 1；
  - quality 仍需用 full modules 或 quality-calibrated partial placement 验证，
    不能使用 qkv-only 作为质量安全结论。

优先级需要调整为：先守住 request-scope correctness/coverage，再做真正能隐藏 RTT 的 grouped/fused provider。

1. 保留 eager gate 作为 correctness baseline：在 graph-safe fused provider 做出来前，默认服务不能回到修复前的 graph replay 路径。
2. 补 coverage/parity gate：区分 prefill/decode、module、request scope、是否真实 provider refresh、是否 stale reuse，并把 provider event 数与 expected token/module 数对齐。
3. 用 deterministic copy prompts 复跑本地/full LoRA、full-module FP16、mixed dynamic-scale、eager-gated serving 的同场质量对照。
4. 把 overlap 从 layer-local 修正为 dependency-aware ready-group：只有 activation 已存在的 module 才能提交 grouped provider work。
5. 基于实验 10/11/12/13/14/15/16/17/18/19/20/21/22/23/24/25/26/27/28/29/30/31/32 的 provider group metadata、dependency guard、ready-group key、ready-group scheduler、opt-in hook、runtime submit/finish 封装、单 provider batch-plan submit、结构校验、hook-level overlap trace、batch-plan contract benchmark、qkv-only 质量边界、batch-plan-only hook 接入、cross-request identity 修正、hook contract smoke、真实 8020 batch-plan routed forwarding、deferred ready-group flush 原型、真实 deferred serving negative result、dependency-stage accumulator flush contract、request-scope coordinator contract、stage coordinator controlled benchmark、ForwardContext-scoped coordinator hook、Qwen/Qwen3 model-level stage boundary hook 和 wait-for-stage-flush coordinated future，扩大 scheduler 作用域，并做 grouped/fused worker，减少同依赖点上的 per-call RTT、codec 和排队开销。
6. 保持 request-scope cache gate：默认 `edge_lora_cache_scope` 不能把 activation residual 变成跨请求全局 cache；如需旧口径必须显式打开 `VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE=1` 并单独标注为 unsafe/projection。
7. 复跑同一 copy quality smoke，要求质量不低于 scopefix/full-module baseline 的 5-6/10；qkv-only 只能作为 smoke/反例，不作为最终质量基线。
8. 再复跑 TTFT/TPOT/e2e，目标先把 p95 TTFT/TPOT 拉回可服务范围，同时避免 0/10 质量崩坏。

## 产物

- `vllm/lora/edge_lora_provider.py`
- `vllm/lora/edge_lora_metadata.py`
- `vllm/lora/layers/base_linear.py`
- `tests/lora/test_layers.py`
- `multiLora/experiments/run_edge_lora_batch_plan_benchmark_20260704.py`
- `multiLora/experiments/edge_lora_batch_plan_benchmark_20260704.json`
- `multiLora/experiments/edge_lora_batch_plan_benchmark_20260704.md`
- `multiLora/experiments/run_edge_lora_batch_plan_hook_smoke_20260704.py`
- `multiLora/experiments/edge_lora_batch_plan_hook_smoke_20260704.json`
- `multiLora/experiments/edge_lora_batch_plan_hook_smoke_20260704.md`
- `multiLora/experiments/edge_lora_batch_plan_hook_smoke_20260704.debug.jsonl`
- `multiLora/experiments/run_edge_lora_stage_coordinator_benchmark_20260704.py`
- `multiLora/experiments/edge_lora_stage_coordinator_benchmark_20260704.json`
- `multiLora/experiments/edge_lora_stage_coordinator_benchmark_20260704.md`
- `multiLora/experiments/openai_8020_batch_plan_forward2_layer0_full_modules_mixed_stale1_meow_req1_20260704.json`
- `multiLora/experiments/openai_edge_8020_batch_plan_forward2_provider_trace_20260704.jsonl`
- `multiLora/experiments/openai_edge_8020_batch_plan_forward2_debug_20260704.jsonl`
- `multiLora/experiments/openai_8020_defer_flush_layer0_full_modules_mixed_stale1_meow_req1_20260704.json`
- `multiLora/experiments/openai_edge_8020_defer_flush_provider_trace_20260704.jsonl`
- `multiLora/experiments/openai_edge_8020_defer_flush_debug_20260704.jsonl`
- `multiLora/experiments/openai_partial_placement_qkv_only_contrast_20260629.json`
- `multiLora/experiments/openai_partial_placement_qkv_only_contrast_20260629.md`
- `multiLora/experiments/stale128_quality_copy_summary_20260703.md`
- `multiLora/experiments/openai_8020_overlap_layer0_full_modules_mixed_stale1_meow_req1_20260704.json`
- `multiLora/experiments/openai_edge_8020_overlap_provider_trace_20260704.jsonl`
- `multiLora/experiments/openai_edge_8020_overlap_debug_20260704.jsonl`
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

## 实验 33：8020 request-scope stage-flush 真实 serving 复跑

日期：2026-07-06

### 目标

验证实验 30-32 的 request-scope coordinator、Qwen/Qwen3
dependency-stage boundary hook 和 `wait-for-stage-flush` coordinated future
在真实 OpenAI serving 路径中是否生效。

这轮不是 qkv-only smoke，而是继续使用质量更安全的 layer0 full modules
placement：

- `qkv_proj` -> Jetson 9180，INT8 wire；
- `o_proj` -> Jetson 9181，INT4 wire；
- `gate_up_proj` -> Jetson 9182，INT8 wire；
- `down_proj` -> Jetson 9183，FP16 wire；
- extra body：`openai_edge_lora_extra_body_layer0_full_modules_mixed_9180_20260703.json`。

### 启动口径

5090 上启动 8020，GPU3，Qwen3-0.6B，`--max-model-len 512`，
`--gpu-memory-utilization 0.35`，`--max-loras 16`，`--max-lora-rank 64`。

关键环境变量：

```text
VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_READY_GROUP_SCHEDULER=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=8
VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=1
VLLM_EDGE_LORA_ASYNC_REFRESH=0
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=0
```

第一次启动遗漏 `VLLM_USE_FLASHINFER_SAMPLER=0`，EngineCore 在 warmup
阶段触发 FlashInfer sampler JIT，并报错：

```text
RuntimeError: FlashInfer requires GPUs with sm75 or higher
```

这不是 edge LoRA 路径问题。按旧 8020 口径补上
`VLLM_USE_FLASHINFER_SAMPLER=0` 后，server 正常 ready。

### 真实 serving 结果

使用 `multi_adapter_request_rate_benchmark.py`，copy-exact prompts，
max tokens=8，adapter-count=1，full-module mixed extra body。

| run | requests | rate | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wait-stage req1 | 1 | 1/s | 1574.90 ms | 1574.90 ms | 320.31 ms | 320.31 ms | 3496.75 ms | 3496.75 ms | 0.286 req/s |
| wait-stage req2 | 2 | 2/s | 4207.36 ms | 4243.11 ms | 384.94 ms | 413.15 ms | 6901.92 ms | 7135.17 ms | 0.279 req/s |

对比 2026-07-04 的同类 batch-plan/defer-flush req1 结果：

- `openai_8020_batch_plan_forward2...req1`：p95 TTFT 约 4812.93 ms；
- `openai_8020_defer_flush...req1`：p95 TTFT 约 4790.69 ms；
- 本轮 wait-stage req1：p95 TTFT 约 1574.90 ms。

因此，模型层 stage boundary 拥有 flush 时机后，单请求 TTFT 明显下降。
它把 provider 等待从 layer-local finish 移到了更合理的 dependency-stage
边界，避免过早/重复阻塞。

但 req2 没有转化为吞吐提升，反而 p95 TTFT 到 4243.11 ms。这说明当前
实现仍然把压力传给 Jetson provider 串行/排队路径，没有形成真正的
cross-request 或 multi-module fused provider。

### Trace 证据

trace 文件：

- `openai_edge_8020_wait_stage_retry_provider_trace_20260706.jsonl`
- `openai_edge_8020_wait_stage_retry_debug_20260706.jsonl`

解析结果：

```text
provider_rows = 12
debug_rows = 704
lora_hook_submit = 14
lora_hook_result skip_reason=waiting_for_stage_flush = 14
lora_request_scope_stage_flush = 13
dependency_stages = attention_input:4, attention_output:3, mlp_input:3, mlp_output:3
provider batch_plan_item_count = 1 for all 12 rows
request_scope_batch_plan = True for all 12 rows
provider RTT mean = 801.01 ms, max = 2872.72 ms
```

这说明：

1. `VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1` 生效：linear finish 不再自己
   阻塞 provider，而是记录 `waiting_for_stage_flush`。
2. Qwen/Qwen3 model-level hook 生效：debug trace 出现
   `lora_request_scope_stage_flush`，并按
   `attention_input/attention_output/mlp_input/mlp_output` 触发。
3. request-scope batch plan 路径生效：provider trace 记录
   `request_scope_batch_plan=True`。
4. 但是真正合并没有发生：所有 `batch_plan_item_count` 都是 1。

### 代码审查结论

这轮结果不是 stage flush 失败，而是当前 grouped/fused 边界还不够大。

当前 `maybe_submit_edge_lora_remote_residual()` 中 request-scope coordinator
的 key 包含：

```text
(_EDGE_LORA_REQUEST_SCOPE_COORDINATOR_KEY, id(provider), max_group_size, force_batch_plan)
```

full-module placement 的 `qkv/o/gate_up/down` 分别走不同 provider/port，
因此会被 `id(provider)` 拆成多个 coordinator。即使它们处在同一个
request scope，也不会进入同一个 accumulator。

更关键的是，`EdgeLoRARoutedResidualProvider.submit_batch_plan()` 当前只支持
same-layer plan：

```text
if item_layers != {layer_name}:
    raise EdgeLoRABatchPlanUnsupportedError(
        "edge LoRA routed batch plan spans multiple layers")
```

所以现在的 batch-plan contract 只能做 same-layer/same-shape batching。
它不能把同一层的 qkv/o/gate_up/down 四个 module 变成一个 fused provider
request，也不能在当前 ready key 设计下稳定吸收 req2 的跨请求同层合并。

因此 req2 变慢的直接原因是：

- stage flush 已经把等待点放对了；
- 但每个 dependency stage 仍然只 flush 出单 item batch plan；
- Jetson 端四个 provider 仍是独立 socket/RPC/encode/decode；
- 并发请求增加后，provider RTT 出现排队，max RTT 到 2872.72 ms；
- 云侧 base 计算没有成为主要瓶颈，吞吐自然不会提升。

### 阶段结论

本轮把问题从“是否能在 request-scope 质量约束下正确等待 residual”推进到
“缺少真正的 fused provider contract”。

可以保留的结论：

- request-scope + wait-for-stage-flush 在真实 serving path 中可运行；
- 单请求 TTFT 相比 7 月 4 日 batch-plan/defer-flush 口径有明显改善；
- 质量边界仍保持在 layer0 full modules mixed，不再回退到 qkv-only；
- 当前 batch-plan/provider 还没有做到真正 grouped/fused，所以 req2
  压力下没有吞吐收益。

不能 claim 的内容：

- 不能说 grouped/fused provider 已经实现；
- 不能用 req2 结果证明吞吐提升；
- 不能把 `batch_plan_item_count=1` 的 request-scope batch-plan trace 当成
  fused multi-module 证据；
- 不能跨请求 cache activation residual 来掩盖 RTT。

### 下一步

下一刀应该落在 provider contract，而不是继续调 stage flush：

1. 新增 multi-module batch/fused plan：允许同一 request、同一 dependency
   stage、同一 adapter 的多个 runtime modules 进入一个 routed/fused provider
   contract。
2. provider-side fused worker：至少把同 stage 可合并的 encode/send/recv/decode
   合成一次调度；更理想是 Jetson worker 直接支持多 module manifest。
3. cross-request same-layer batching：移除 ready batch key 中对 request_ids 的
   过度限制，但仍保持 residual 结果按 item/request 返回，绝不进入跨请求
   activation residual cache。
4. trace gate：下一轮必须看到 `batch_plan_item_count > 1`，或新的
   `multi_module_plan_item_count/module_count > 1`，否则不能称为 grouped/fused。
5. 性能 gate：复跑 req1/req2/r4，观察 provider RTT p95 是否下降、TTFT 是否
   不再随 req2 放大。

新增产物：

- `multiLora/experiments/openai_8020_wait_stage_layer0_full_modules_mixed_stale1_meow_req1_20260706.json`
- `multiLora/experiments/openai_8020_wait_stage_layer0_full_modules_mixed_stale1_meow_req2_20260706.json`
- `multiLora/experiments/openai_edge_8020_wait_stage_retry_provider_trace_20260706.jsonl`
- `multiLora/experiments/openai_edge_8020_wait_stage_retry_debug_20260706.jsonl`
- `multiLora/experiments/openai_8020_wait_stage_retry_server_20260706.log`

## 实验 33：wait-stage serving 复核与 trace 诊断字段补强

### 目标

复核实验 32 的真实 serving 结论，并区分两个容易混淆的问题：

1. vLLM 是否已经把多个请求合进同一个 hidden-state tensor；
2. edge provider 是否已经把多个 module/stage 合成真正的 grouped/fused
   remote operation。

这轮仍使用 quality-safe 的 layer0 full modules mixed placement，不回退到
qkv-only：

- `qkv_proj` -> Jetson 9180，INT8 wire；
- `o_proj` -> Jetson 9181，INT4 wire；
- `gate_up_proj` -> Jetson 9182，INT8 wire；
- `down_proj` -> Jetson 9183，FP16 wire。

### 环境修正

第一次启动 8020 时遗漏了 5090 必需的 sampler workaround：

```text
VLLM_USE_FLASHINFER_SAMPLER=0
```

遗漏该环境变量会在 EngineCore warmup 中触发：

```text
RuntimeError: FlashInfer requires GPUs with sm75 or higher
```

这不是 edge LoRA provider 问题，而是当前 RTX 5090 / FlashInfer sampler
兼容问题。补上后 8020 正常 ready。最终有效启动环境为：

```text
CUDA_VISIBLE_DEVICES=3
VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_READY_GROUP_SCHEDULER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=8
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=1
VLLM_EDGE_LORA_ASYNC_REFRESH=0
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1
```

### 代码小改动

这轮补了 provider trace 诊断字段，不改变执行语义：

- `batch_plan_total_rows`：一个 provider request 中实际合并的 activation
  rows 数；
- `batch_plan_unique_request_count`：这些 rows 来自多少个不同 request。

对应修改：

- `vllm/lora/edge_lora_provider.py`
- `tests/lora/test_layers.py`

## 实验 35：StageBatchPlan 诊断字段补强与 qkv-only 质量边界对齐

### 背景

继续推进 TTFT/grouped-fused provider 时，需要先把两个容易混淆的概念拆开：

1. `qkv-only` 是早期 performance smoke / partial placement anchor，不是
   full LoRA 的质量等价替代。2026-07-03 的 copy-quality smoke 已显示
   `all-cloud hot` 为 15/30 target hits，而 qkv-only stale=8/128 为 0/30。
   因此后续默认优化口径不能再把 qkv-only 当作 quality-safe policy。
2. `request_scope_stage_batch_plan=True` 只能证明 scheduler/contract 把同一
   dependency stage 的 ready work 收进一个 plan；它不等价于 Jetson worker
   已经做了真正 fused CUDA/provider execution。

### 本轮修改

为了让后续真实 serving trace 能直接判断是否发生了安全的 grouped/fused
执行，补强 `EdgeLoRAGroupedResidualFuture` 和 routed provider 的 meta 字段：

- `stage_batch_plan_layer_names`
- `stage_batch_plan_request_ids`
- `request_scope_stage_batch_plan_module_count`
- `request_scope_stage_batch_plan_layer_names`
- `request_scope_stage_batch_plan_request_ids`

这些字段只用于诊断，不改变执行语义，也不放宽跨 dependency stage 的安全限制。

### 为什么这是必要的

当前 Qwen3 layer0 full modules 的默认依赖顺序仍然是：

- `qkv_proj` -> `attention_input`
- `o_proj` -> `attention_output`
- `gate_up_proj` -> `mlp_input`
- `down_proj` -> `mlp_output`

所以 qkv/o/gate_up/down 不能在 exact request-scope 语义下被一次性合成同一个
remote residual operation。后续只能在以下口径中推进：

- 同 stage、同 request、同 provider group 的 multi-module plan；
- 同 layer/batch key 的跨 request row batching，但 residual 必须按 request
  拆回，不能做跨请求 activation residual cache；
- provider-side fused worker / grouped encode-send-recv-decode；
- 若使用 stale/skip/partial placement，需要单独标成 quality tradeoff，并重新
  通过质量实验。

### 验证

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

结果：通过。

本地 pytest 未运行成功，原因是当前本地 `.venv` 缺少 `pytest`：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090 远端 repo 验证：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_plan_groups_same_request_modules or
      edge_lora_stage_batch_plan_prefers_fused_provider_hook or
      edge_lora_stage_batch_plan_does_not_group_cross_request_modules or
      edge_lora_ready_group_accumulator_flushes_one_dependency_stage or
      layer_routed_grouped_future_rejects_cross_dependency_stage' -q
```

结果：

```text
5 passed, 359 deselected, 16 warnings
```

### 当前结论

这一步没有完成真正 provider-side fused worker，但进一步收紧了后续实验的判据：

- `request_scope_stage_batch_plan=True`：说明 stage plan contract 触发；
- `request_scope_stage_batch_plan_module_count > 1`：说明同 stage multi-module
  plan 真的出现；
- fused worker trace 或 provider RTT/payload 明显下降：才能证明 grouped/fused
  provider 带来性能收益；
- qkv-only 只能作为性能 smoke/反例，不能作为最终质量安全 baseline。

### 下一步

1. 在真实 8020 serving trace 中使用新增字段复核：full-module mixed policy 下
   是否有同 stage `module_count > 1` 的机会。
2. 若没有，优化重点应转向同 layer 跨 request row batching、provider-side
   encode/decode/RPC 降开销，以及 request 内合法 overlap。
3. 继续保留 full-module 或 quality-gated partial placement 作为默认质量口径。

## 实验 36：fused-vs-fallback trace gate 补强

### 目的

实验 35 增加了 stage plan 的模块/request 诊断字段，但仍需要进一步区分：

- `StageBatchPlan` 被构造并提交；
- routed provider 用 child futures 保持 exact request-scope correctness；
- 真正 provider-side fused worker 消费整个 stage plan。

这三者在性能含义上不同。尤其是 routed child futures 只能证明 correctness 和
contract，不能证明 TTFT/TPOT 已经获得 fused provider 收益。

### 本轮修改

新增两类 trace/meta 字段：

1. routed fallback future：
   - `stage_batch_plan_execution`
   - 取值当前为 `routed_child_futures`
2. hook/provider meta：
   - `request_scope_stage_batch_plan_execution`
   - `request_scope_stage_batch_plan_fused`

同时补强 hook submit summary：

- `edge_lora_stage_batch_plan`
- `edge_lora_stage_batch_plan_layer_names`
- `edge_lora_stage_batch_plan_dependency_stage`

如果未来真正 fused provider 实现 `submit_stage_batch_plan()` /
`finish_stage_batch_plan()`，应在 `provider_meta` 中显式标记：

```text
request_scope_stage_batch_plan_execution = fused_provider
request_scope_stage_batch_plan_fused = true
```

这样后续真实 serving 结果必须满足“trace gate”，才能被称为 grouped/fused
provider 性能实验。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py
```

结果：通过。

5090：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_future_summary_marks_stage_batch_plan or
      edge_lora_stage_batch_plan_groups_same_request_modules or
      edge_lora_stage_batch_plan_prefers_fused_provider_hook or
      edge_lora_stage_batch_plan_does_not_group_cross_request_modules or
      edge_lora_ready_group_accumulator_flushes_one_dependency_stage or
      layer_routed_grouped_future_rejects_cross_dependency_stage' -q
```

结果：

```text
6 passed, 359 deselected, 16 warnings
```

### 结论

当前 grouped/fused 目标进一步被拆成可验证阶段：

- `request_scope_stage_batch_plan=True`
  - 只说明 stage-level contract 生效；
- `request_scope_stage_batch_plan_execution=routed_child_futures`
  - 说明当前是 correctness fallback，不是 fused worker；
- `request_scope_stage_batch_plan_execution=fused_provider`
  - 才能作为真正 fused provider 的必要证据；
- 还需要 provider RTT、payload、provider calls/token、TTFT/TPOT/e2e 下降，
  才能证明性能收益。

这一步仍没有完成 provider-side fused worker，但它把后续性能实验的判定标准
收紧了：不能再用 fallback trace 宣称 fused provider 已实现。

## 实验 37：cross-request batching 的 no activation-cache trace gate

### 目的

原目标要求 scheduler 可以提升 grouped/fused 执行效率，但不能跨请求缓存
activation residual。当前代码已有 request-scope cache 防线：

- cache key 包含 `cache_scope`；
- 默认 `cache_scope` 来自 request id；
- 多 request scope 下 `cache_scope_reuse_allowed=False`；
- `VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE` 未开启时，不允许显式 global scope
  复用。

但 cross-request batch plan trace 还缺少一个直接字段来说明：这次跨请求合批只是
execute/batching，不是 activation residual cache read/write。

### 本轮修改

在 `EdgeLoRAResidualProvider.submit_batch_plan()` 的 meta/trace 中加入：

```text
request_scope_batch_plan_cache_policy = execute_only_no_activation_cache
batch_plan_activation_cache_read = false
batch_plan_activation_cache_write = false
```

语义是：

- 可以把多个 request 的 ready activation 合到一个 remote provider call；
- provider 返回后按 item/request 拆回 residual；
- 不把这个 activation residual 写入 stale/cache；
- 不从 stale/cache 读取跨请求 residual。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
```

结果：通过。

5090：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_provider_submits_batch_plan_as_single_remote_call or
      edge_lora_provider_traces_batch_plan_remote_call or
      edge_lora_provider_does_not_cache_multi_request_scope or
      edge_lora_provider_cache_key_separates_request_scope or
      edge_lora_ready_group_accumulator_batches_cross_request_remote_call or
      edge_lora_ready_group_accumulator_stage_batches_cross_request' -q
```

结果：

```text
6 passed, 359 deselected, 16 warnings
```

### 当前结论

cross-request batching 的 correctness 边界更清楚了：

- `batch_plan_cross_request=True` 只表示执行层合批；
- `request_scope_batch_plan_cache_policy=execute_only_no_activation_cache`
  表示不使用跨请求 activation residual cache；
- `_stale_cached_deltas == {}` 的测试覆盖证明 batch plan remote call 没有写入
  stale residual cache。

后续 scheduler 可以继续做跨 request ready-work batching，但必须保持这个语义：
合批执行可以，跨请求 residual 复用不可以。

## 实验 38：multi-module fused worker 的 segmented StageBatchPlan contract

### 目的

前面实验已经区分了：

- stage plan contract；
- routed child-future fallback；
- fused provider trace gate；
- cross-request execute-only/no activation-cache policy。

接下来真正 provider-side fused worker 需要一个更具体的输入 contract。原因是
multi-module fused 不能简单把所有 tensor concat 成一个大矩阵：

- 不同 module 的 `x_width` 可能不同；
- 不同 module 的 `output_width` 可能不同；
- residual 返回后必须按 request/module segment 精确拆回；
- 仍然不能跨请求缓存 activation residual。

因此这轮先把 `StageBatchPlan` 的 segmented 描述固化下来，让后续 Jetson/CUDA
worker 能消费同一个 contract。

### 本轮修改

给 `EdgeLoRAStageBatchPlan` 增加：

```text
segment_descriptors
```

每个 segment 记录：

- `layer_name`
- `group_id`
- `dependency_stage`
- `adapter_identity`
- `wire_dtype`
- `request_ids`
- `x_shape`
- `output_shape`
- `x_width`
- `output_width`
- `row_count`

同时 hook submit summary 增加：

```text
edge_lora_stage_batch_plan_segment_count
```

fused-provider 测试中，模拟 provider 会把：

```text
multi_module_plan_segment_count
multi_module_plan_segments
```

写入 `provider_meta`，作为未来 worker trace 的形状。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py
```

结果：通过。

5090：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_future_summary_marks_stage_batch_plan or
      edge_lora_stage_batch_plan_groups_same_request_modules or
      edge_lora_stage_batch_plan_prefers_fused_provider_hook or
      edge_lora_stage_batch_plan_does_not_group_cross_request_modules or
      edge_lora_provider_submits_batch_plan_as_single_remote_call or
      edge_lora_provider_traces_batch_plan_remote_call' -q
```

结果：

```text
6 passed, 360 deselected, 16 warnings
```

### 当前结论

这一步仍不是 provider-side CUDA/C++ fused worker，但它把 worker contract 从
“一个抽象 stage plan”推进到“可描述多 module segment 的 stage plan”：

- 可以表达不同 module 的不同 shape；
- 可以保留 request/module 拆回边界；
- 可以作为未来远端 fused RPC payload 的 schema；
- 可以通过 `segment_count/module_count/execution=fused_provider` 做 trace gate。

下一步真正性能实现应该接这个 contract：

1. 云侧把 `StageBatchPlan.segment_descriptors` 和对应 activation payload 发给
   Jetson worker；
2. Jetson worker 逐 segment 或融合 segment 执行 LoRA residual；
3. 一次 RPC 返回多个 segment residual；
4. 云侧按 segment/item 顺序拆回；
5. trace 必须显示 `request_scope_stage_batch_plan_execution=fused_provider`，
   且 provider RTT/codec/RPC 次数下降。

## 实验 39：segmented StageBatchPlan payload builder

### 目的

实验 38 固化了 multi-module stage plan 的 segment descriptor，但真正接远端
worker/RPC 还需要一个更接近 wire payload 的控制面对象：

- 每个 segment 要带 encoded activation bytes；
- 每个 segment 要保留 layer/module/request/shape 边界；
- 不同 module 可以有不同 `x_width` / `output_width`；
- payload schema 仍必须声明不读写 activation residual cache。

这轮先实现 payload builder，不接真实 socket，也不声称 CUDA/C++ fused worker
已经完成。

### 本轮修改

新增：

```text
EdgeLoRAStageBatchPayload
build_stage_batch_payload(plan, codec_backend="python")
```

`build_stage_batch_payload()` 会：

1. `plan.validate()`，保持 same request + same dependency stage + same provider
   group 的安全边界；
2. 遍历 `StageBatchPlan` 的 child plans/items；
3. 对每个 segment 的 `x` 使用现有 `_encode_activation()` 编码；
4. 为每个 segment 记录：
   - descriptor 字段；
   - `dtype_id`；
   - `activation_codec_backend`；
   - `activation_payload_bytes`；
   - `activation_payload`；
   - `cache_policy=execute_only_no_activation_cache`；
   - `activation_cache_read=false`；
   - `activation_cache_write=false`。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
```

结果：通过。

5090：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_payload_preserves_segments or
      edge_lora_future_summary_marks_stage_batch_plan or
      edge_lora_stage_batch_plan_prefers_fused_provider_hook or
      edge_lora_stage_batch_plan_groups_same_request_modules or
      edge_lora_provider_traces_batch_plan_remote_call' -q
```

结果：

```text
5 passed, 362 deselected, 16 warnings
```

### 当前结论

现在 multi-module fused worker 的输入已经从“抽象 plan”推进到“可编码 segment
payload”：

- qkv/o 等不同 shape module 可以保留独立 segment；
- encoded activation payload 已经能按 segment 生成；
- request/module 边界保留；
- no activation-cache 语义保留。

下一步如果继续做实现，应把这个 payload schema 接到实际 worker RPC：

1. 定义 stage-batch wire frame；
2. Jetson worker 解析多个 segment；
3. worker 内按 segment 调用现有 module LoRA residual 计算，或进一步 fuse
   encode/dequant/GEMM；
4. worker 返回 segment residual payload list；
5. 云侧按 segment 顺序 decode/split 并回填。

## 实验 40：stage-batch worker wire frame round-trip

### 目的

实验 39 已经能构造 segmented payload，但云侧和 Jetson worker 之间还需要一个
明确的 binary frame schema。已有普通 coalesced frame 历史上没有带来性能收益，
所以这一步不把 frame coalescing 当作优化结论；它只作为后续真实 worker/RPC
实现的协议边界。

### 本轮修改

新增：

```text
encode_stage_batch_worker_request(payload)
parse_stage_batch_worker_request(frame)
```

frame 格式：

```text
HEADER(meta_size, body_size)
meta_json
body
```

其中：

- `meta_json`
  - `request_type=edge_lora_stage_batch_v1`
  - `group_id`
  - `dependency_stage`
  - `codec_backend`
  - `segment_count`
  - `total_activation_payload_bytes`
  - `cache_policy=execute_only_no_activation_cache`
  - `activation_cache_read=false`
  - `activation_cache_write=false`
  - `segments`: 每个 segment 的 layer/request/shape/dtype/offset/size 描述
- `body`
  - `segment_count`
  - 对每个 segment：`payload_size + activation_payload`

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
```

结果：通过。

5090：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_worker_frame_round_trip or
      edge_lora_stage_batch_payload_preserves_segments or
      edge_lora_future_summary_marks_stage_batch_plan or
      edge_lora_stage_batch_plan_prefers_fused_provider_hook' -q
```

结果：

```text
4 passed, 365 deselected, 16 warnings
```

### 当前结论

现在 stage-batch fused worker 的云侧协议已经具备最小闭环：

1. `StageBatchPlan` 描述 request-scope-safe multi-module work；
2. `build_stage_batch_payload()` 逐 segment 编码 activation；
3. `encode_stage_batch_worker_request()` 生成 worker frame；
4. `parse_stage_batch_worker_request()` 能 round-trip 还原 meta 和 payload。

这一步仍不是性能收益证明，因为没有接真实 Jetson/CUDA 执行路径。下一步如果继续
实现 worker，应优先做：

- worker 端 parser；
- segment residual response frame；
- 云侧 decode/split；
- 最小 loopback worker smoke；
- 再进入真实 Jetson worker 性能测试。

验证：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'provider_traces_batch_plan_remote_call or provider_submits_exact_batch_plan_once or edge_lora_hook_waits_for_model_stage_flush or edge_lora_request_scope_stage_flush_helper' -q

结果：4 passed, 357 deselected
```

### 真实 serving 结果

使用 `multi_adapter_request_rate_benchmark.py`，copy-exact prompts，
adapter-count=1，full-module mixed extra body。

| run | requests | rate | max tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wait-stage req1 | 1 | 1/s | 8 | 4589.79 ms | 4589.79 ms | 322.40 ms | 322.40 ms | 6524.18 ms | 6524.18 ms | 0.153 req/s |
| wait-stage req4 | 4 | 4/s | 8 | 9436.75 ms | 9700.79 ms | 731.63 ms | 758.97 ms | 14017.98 ms | 14277.48 ms | 0.279 req/s |
| wait-stage diag req4 | 4 | 4/s | 2 | 12825.49 ms | 12977.29 ms | 154.68 ms | 525.08 ms | 12980.17 ms | 13238.95 ms | 0.301 req/s |

短诊断的 max tokens 只有 2，但 TTFT 仍然很高，说明主要瓶颈在
prefill/full-module residual path，而不是 decode 长度。

### Trace 复核

短诊断 trace 文件：

- `openai_edge_8020_wait_stage_diag_provider_trace_20260706.jsonl`
- `openai_edge_8020_wait_stage_diag_debug_20260706.jsonl`

解析结果：

```text
debug_rows = 3005
provider_rows = 12
lora_hook_submit = 12
lora_hook_result skip_reason=waiting_for_stage_flush = 12
lora_request_scope_stage_flush = 12
stage flush = attention_input:3, attention_output:3, mlp_input:3, mlp_output:3
stage_flush completed_item_ids length = 1 for all flushes
batch_plan_item_count = 1 for all provider rows
batch_plan_unique_request_count = 1/4/3
batch_plan_total_rows = 29/44/3
provider RTT mean/p50/p95/max = 1045.35/399.37/2527.56/2974.06 ms
```

这个 trace 说明：

1. `WAIT_FOR_STAGE_FLUSH` 已经生效：linear-local finish 只记录
   `waiting_for_stage_flush`，不再立刻阻塞 provider。
2. Qwen/Qwen3 stage boundary 已经生效：真实 serving trace 中出现
   `lora_request_scope_stage_flush`。
3. vLLM 请求合批已经发生：虽然 `batch_plan_item_count=1`，但同一个 item
   内部有 `batch_plan_unique_request_count=4`、`batch_plan_total_rows=44`。
   因此不能把 `batch_plan_item_count=1` 简单解释成“没有请求合批”。
4. 但真正的 grouped/fused provider 没有发生：每个 stage 仍然只有一个
   module item 被 flush，qkv/o/gate_up/down 仍是四个独立依赖点、四条远程
   provider 路径。

### 修正后的解释

当前瓶颈不是“vLLM 没有 batching”，而是：

- request 级 batching 已经体现在一个 provider item 的 rows/request_ids 中；
- provider contract 仍是 single module / single dependency-stage；
- qkv/o/gate_up/down 不能进入同一个 fused remote operation；
- Jetson 端四个 worker/port 仍分别处理、分别 encode/decode、分别返回完整
  delta；
- 压力增大后，provider RTT tail 被放大到 2.5-3.0s 量级。

所以，继续调 stage flush 不会带来根本性能提升。stage flush 只是把等待点放对，
它不是 grouped/fused provider 本身。

### 对当前目标的推进

已完成/可保留：

- request-scope 质量约束仍成立：没有恢复跨请求 activation residual cache；
- wait-for-stage-flush 在真实 8020 serving path 中可运行；
- provider trace 能区分 `item_count`、`unique_request_count`、`total_rows`，
  后续不会再误判“请求合批”和“module fused”；
- 当前质量边界继续使用 layer0 full modules mixed，不把 qkv-only 当作
  quality-safe policy。

尚未完成：

- grouped/fused provider 还没有实现；
- request 内 overlap 仍未显著隐藏 prefill provider RTT；
- req4 压力下 TTFT/e2e 明显变差，吞吐没有转化；
- 现有 C++ `dtype_id=6` coalesced worker 历史上是负结果：普通外部 frame
  coalescing 没赢，因为仍支付 per-module compute/encode 和完整 delta 返回。

下一步应收敛到 provider contract，而不是继续扩大 scheduler 表层逻辑：

1. 设计真正的 multi-module fused provider contract，至少让同一 request /
   same layer / same adapter 的 qkv/o/gate_up/down 能作为一个 manifest 进入
   provider。
2. 端侧 worker 不能只是 frame coalescing；需要 resident module state、
   grouped/fused encode，或在 worker 内一次性调度多 module execution。
3. trace gate 改成：
   - `batch_plan_unique_request_count > 1` 证明请求合批；
   - `multi_module_plan_module_count > 1` 或等价字段证明 module fused；
   - provider RTT p95 明显低于当前 2.5-3.0s tail。
4. 复跑同场 req1/req4/max_tokens=2/8，确认 TTFT/e2e 不再随压力放大。

新增产物：

- `multiLora/experiments/openai_8020_wait_stage_layer0_full_modules_mixed_stale1_meow_req1_20260706.json`
- `multiLora/experiments/openai_8020_wait_stage_layer0_full_modules_mixed_stale1_meow_req4_r4_20260706.json`
- `multiLora/experiments/openai_8020_wait_stage_diag_layer0_full_modules_mixed_stale1_meow_req4_r4_t2_20260706.json`
- `multiLora/experiments/openai_edge_8020_wait_stage_retry_provider_trace_20260706.jsonl`
- `multiLora/experiments/openai_edge_8020_wait_stage_retry_debug_20260706.jsonl`
- `multiLora/experiments/openai_edge_8020_wait_stage_diag_provider_trace_20260706.jsonl`
- `multiLora/experiments/openai_edge_8020_wait_stage_diag_debug_20260706.jsonl`
- `multiLora/experiments/openai_8020_wait_stage_diag_server_20260706.log`

## 实验 34：request-scope StageBatchPlan contract 原型

日期：2026-07-06

### 目标

实验 33 证明 stage flush 已经生效，但 `batch_plan_item_count=1` 说明当前
provider contract 仍太窄。继续推进 grouped/fused provider 之前，需要先把
contract 边界说清楚：

- 哪些 ready items 可以被组合；
- 哪些组合仍必须 fail-closed 或保持独立；
- 如何保证不把 activation residual 变成跨请求 cache；
- 后续真正 fused Jetson worker 应该消费什么样的 plan。

本轮实现的是 request-scope 安全的 stage-level multi-key plan 原型，不宣称已经
完成 provider-side fused CUDA worker。

### 代码改动

新增：

- `EdgeLoRAStageBatchPlan`
  - 持有同一个 `group_id`、同一个 `dependency_stage` 下的多个
    `EdgeLoRABatchPlan`；
  - 暴露 `items`、`ready_keys`、`item_ids`、`layer_names`、
    `unique_request_ids`；
  - `validate()` 要求：
    - 至少一个 plan；
    - 所有 plan 属于同一个 request set；
    - 不跨 dependency stage；
    - 不跨 provider group。

扩展：

- `EdgeLoRAReadyGroupAccumulator.flush_submit_stage()`
  - 先按 stage flush 出多个 ready batch plan；
  - 对同一 `group_id + dependency_stage + unique_request_ids` 的多个
    plan 合成 `EdgeLoRAStageBatchPlan`；
  - request set 不同的 items 不合成 stage plan，仍保持独立路径。
- `EdgeLoRAReadyGroupRuntime`
  - 接受 `EdgeLoRAStageBatchPlan`；
  - 若 provider 实现 `submit_stage_batch_plan()` /
    `finish_stage_batch_plan()`，优先走 stage-plan 专用 fused hook；
  - 否则才回退到兼容旧 provider 的 `submit_batch_plan()` /
    `finish_batch_plan()`。
- `LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan()`
  - 支持 `EdgeLoRAStageBatchPlan`；
  - stage plan 会转给 `submit_stage_batch_plan()`；
  - 当前没有真正 fused worker 时，`submit_stage_batch_plan()` 退化为
    same-request grouped child futures；
  - 若 stage plan 跨 request，则 fail-closed，要求真正 fused provider 才能
    支持。
- `EdgeLoRAGroupedResidualFuture`
  - 增加 `stage_batch_plan` 和 `dependency_stage` 标记；
  - 增加 `stage_batch_plan_execution`，区分
    `routed_child_futures` 和未来的 `fused_provider`；
  - finish trace 增加 `request_scope_stage_batch_plan` 和
    `request_scope_stage_batch_plan_fused`。

### 安全边界

这个 contract 保持两个重要限制：

1. **不跨请求缓存 activation residual**  
   `StageBatchPlan` 要求所有子 plan 的 `unique_request_ids` 一致。不同请求的
   多 module items 不会合成 stage plan，而是各自独立 submit/finish。

2. **不跨 dependency stage 偷跑**  
   不同 dependency stage 的 module 仍不能被普通 stage plan 合并。例如
   Qwen3 layer0 full modules 在默认依赖下是：
   - `qkv_proj`：`attention_input`
   - `o_proj`：`attention_output`
   - `gate_up_proj`：`mlp_input`
   - `down_proj`：`mlp_output`

   所以这四个 module 不会因为这个原型自动合成一个 remote op。若要跨 stage
   pipeline/fuse，必须有明确 `allow_cross_dependency` 或新的模型级 correctness
   证明。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

5090：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_batch_plan or ready_group_accumulator_stage_batches_cross_request or layer_routed_edge_lora_provider_groups_same_request_scope' -v

结果：5 passed, 359 deselected
```

更宽的 contract 回归：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'batch_plan_provider or ready_group_runtime or ready_group_accumulator or stage_batch_plan or layer_routed_grouped_future or layer_routed_edge_lora_provider_groups_same_request_scope' -v

结果：19 passed, 345 deselected
```

新增测试覆盖：

- `test_edge_lora_stage_batch_plan_groups_same_request_modules`
  - 同 request、同 stage、同 group 的 qkv/o 两个 module 能被合成一个
    stage batch plan；
  - finish 后 residual 顺序按 item order 返回；
  - trace/meta 标记 `request_scope_stage_batch_plan=True`。
- `test_edge_lora_stage_batch_plan_prefers_fused_provider_hook`
  - 构造只接受 stage-plan 专用 hook 的 provider；
  - 验证 runtime 优先调用 `submit_stage_batch_plan()` 和
    `finish_stage_batch_plan()`；
  - 验证不会误走旧的 `submit_batch_plan()` / `finish_batch_plan()`。
- `test_edge_lora_stage_batch_plan_does_not_group_cross_request_modules`
  - 不同 request 的 qkv/o 不合成 stage plan；
  - 两个 future 独立 submit/finish；
  - 不把跨请求 activation residual 误变成共享 cache。

### 阶段结论

这轮完成的是 **contract 收窄与安全边界固化**：

- request-scope grouped/fused 的最小安全单位已经从 single batch key 扩展到
  same request + same stage + same provider group 的 multi-key plan；
- runtime/provider 合约已经有 stage-plan 专用 fused hook，不再只能通过旧
  batch-plan hook 间接接入；
- 这给后续真正 fused provider worker 留出了稳定接口和测试保护；
- 但当前 routed provider 仍然只是 grouped future fallback，仍会逐 child
  provider 发请求。

因此这轮不会直接改善 8020 full-module TTFT。要让性能真正下降，还需要下一步：

1. **provider-side fused worker**：让 `EdgeLoRAStageBatchPlan` 或后续
   `MultiModulePlan` 被 Jetson worker 一次性消费，而不是在云侧拆成多个
   child future。
2. **cross-request same-layer batching**：当前真实 serving 已经显示一个 item
   内可包含多个 request rows；下一步要继续把同 layer 的 rows 合并做强，同时
   不缓存跨请求 residual。
3. **dependency-aware pipeline overlap**：Qwen3 full modules 分属四个 stage，
   不能只靠 same-stage module fusion；需要把 provider RTT 与后续 base compute
   或后续 request prefill/decode overlap。
4. **trace gate**：
   - `request_scope_stage_batch_plan=True` 只能证明 contract；
   - `multi_module_plan_module_count > 1` 或 fused worker trace 才能证明真正
     module fused；
   - provider RTT p95 下降才算性能收益。

### 新增/修改产物

- `vllm/lora/edge_lora_provider.py`
- `tests/lora/test_layers.py`

## 实验 36：Stage fallback child timing trace gate

日期：2026-07-06

### 目标

实验 34 已经把 stage-plan fused hook 固定下来，但 routed provider 的当前实现仍是
`routed_child_futures` fallback。继续做真实 provider-side fused worker 前，需要先
把 fallback 路径的时间结构记录清楚，否则后续无法判断“真 fused provider”到底改善
了什么。

本轮不实现新的 Jetson CUDA 协议，也不宣称 module fused 已完成；它补的是 trace
gate：同一个 grouped/stage fallback 中，每个 child provider 的 ready/wait 时间、
sum ready、max ready 和并行比都要写入 grouped provider meta。

### 代码改动

`LayerRoutedEdgeLoRAResidualProvider.finish_grouped_request_scope_residuals()`
新增 grouped child timing 字段：

- `grouped_child_provider_ready_ms`
- `grouped_child_provider_wait_ms`
- `grouped_child_provider_sum_ready_ms`
- `grouped_child_provider_max_ready_ms`
- `grouped_child_provider_parallelism_ratio`

这些字段用于区分三种状态：

- `routed_child_futures`：多个 child provider futures 并发/半并发完成，但仍不是
  一个远端 fused op；
- `fused_provider`：后续 provider 真正消费 `EdgeLoRAStageBatchPlan`；
- `batch_plan`：同层 cross-request / same-layer concat-split 单次 remote call。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_batch_plan or grouped_future or child_timing_meta or ready_group_accumulator_stage_batches_cross_request or layer_routed_edge_lora_provider_groups_same_request_scope' -v

结果：10 passed, 356 deselected
```

5090 broader contract 回归：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'batch_plan_provider or ready_group_runtime or ready_group_accumulator or stage_batch_plan or layer_routed_grouped_future or layer_routed_edge_lora_provider_groups_same_request_scope' -v

结果：20 passed, 346 deselected
```

新增/加强测试：

- `test_layer_routed_stage_fallback_records_child_timing_meta`
  - 构造两个 child provider，分别报告 `provider_ready_ms=10/20`；
  - 验证 grouped meta 记录 child ready/wait list、sum=30、max=20；
  - 这为后续 fused provider 对比提供 critical-path / sum-work 口径。
- 既有 grouped future summary 测试现在也覆盖
  `grouped_child_provider_ready_ms`。

### 阶段结论

当前最新状态是：

- request-scope correctness 边界仍成立：不跨 request 缓存 activation residual；
- stage-plan fused hook 已经有 runtime/provider contract；
- routed fallback 已经能记录 child timing，后续可以量化 fallback 是否只是把多个
  child RPC 并发等待，还是 provider 真的进入 single fused operation；
- 但性能收益仍未完成。真正下一步仍是实现 provider-side fused worker 或 request
  内 overlap，然后用这些 trace 字段复跑 8020 full-module serving。

下一步真实 serving gate 应至少检查：

- `request_scope_stage_batch_plan=True`
- `request_scope_stage_batch_plan_execution=fused_provider`
- `request_scope_stage_batch_plan_fused=True`
- `grouped_child_provider_sum_ready_ms` 相对 `provider_ready_ms` 的差异
- p95 TTFT / p95 TPOT / p95 e2e 是否相对当前 `routed_child_futures` 下降

## 实验 37：StageBatchPlan opt-in coalesced proxy provider

日期：2026-07-06

### 目标

实验 36 只能记录 `routed_child_futures` fallback 的 child timing；这仍然不是
single external provider operation。本轮继续往 grouped/fused provider 方向推进：
给 `EdgeLoRAStageBatchPlan` 增加一个 opt-in coalesced proxy provider adapter。

它复用已有实验脚本 `remote_lora_coalesced_proxy_probe.py` 的协议：

- 云侧向 coalesced proxy 发一个外层 frame；
- 外层 frame 内包含多个原始 worker payload segment；
- proxy 返回一个外层 response；
- 外层 response 内包含多个原始 worker response segment；
- 云侧按 segment 解码并拆回各 module residual。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- 把普通 `_request_remote_delta()` 拆出两个复用 helper：
  - `_build_remote_delta_request(...)`
  - `_decode_remote_delta_response(...)`
- 增加 coalesced frame helper：
  - `_encode_coalesced_worker_request(...)`
  - `_parse_coalesced_worker_response(...)`
  - `_parse_worker_delta_response(...)`
- `LayerRoutedEdgeLoRAResidualProvider.submit_stage_batch_plan()` 现在会先检查
  provider group 是否有 coalesced 配置：
  - `coalesced_host`
  - `coalesced_port`
  - `coalesced_timeout_s`
- 如果配置存在，则走 `_try_submit_coalesced_stage_batch_plan()`，返回
  `EdgeLoRABatchFuture`，并设置：
  - `request_scope_stage_batch_plan_execution=coalesced_proxy_provider`
  - `request_scope_stage_batch_plan_fused=True`
  - `request_scope_stage_batch_plan_single_external_frame=True`
  - `request_scope_stage_batch_plan_proxy_coalesced=True`
  - `request_scope_stage_batch_plan_cuda_fused=False`
  - `request_scope_stage_batch_plan_execution_kind=single_frame_proxy`
  - `coalesced_stage_segment_count`
  - `coalesced_stage_proxy_meta`
  - `coalesced_stage_worker_metas`
- 如果没有 coalesced 配置，则保持实验 36 的 `routed_child_futures` fallback。

这一步是 opt-in，不改变现有 8016/8020 默认路径。

### 安全边界

- 仍只接受 `EdgeLoRAStageBatchPlan.validate()` 已经证明的同 request set、
  同 dependency stage、同 provider group；
- 不写跨请求 activation residual cache；
- response segment 数量和端口必须匹配，否则 fail-closed；
- 当前 coalesced proxy 仍是“一个外层 frame + proxy 内转发多个 worker”，不是
  真正单 CUDA kernel fused GEMM。
- 因此后续结论必须优先看新增字段：
  - `single_external_frame=True` 表示云侧只向 proxy 发一个外层 request；
  - `proxy_coalesced=True` 表示 proxy 层合并了多个 worker segment；
  - `cuda_fused=False` 表示尚未证明单 CUDA kernel fused residual 计算。

因此它比 `routed_child_futures` 更接近 provider-side grouped/fused，但最终性能
claim 仍需要真实 Jetson proxy/worker serving 复跑。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'coalesced_proxy_provider or stage_batch_plan_prefers_fused_provider_hook' -v

结果：2 passed, 366 deselected
```

5090 broader contract 回归：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'batch_plan_provider or ready_group_runtime or ready_group_accumulator or stage_batch_plan or grouped_future or coalesced_proxy_provider or layer_routed_edge_lora_provider_groups_same_request_scope' -v

结果：21 passed, 347 deselected
```

新增测试：

- `test_edge_lora_stage_batch_plan_uses_coalesced_proxy_provider`
  - 用 fake socket 模拟 coalesced proxy；
  - 验证云侧只发送一个外层 request frame；
  - 验证两个 worker response segment 能按 module 拆回 residual；
  - 验证 meta 标记为 `coalesced_proxy_provider`、`single_external_frame=true`、
    `proxy_coalesced=true`，同时 `cuda_fused=false`。

### 阶段结论

当前 grouped/fused provider 已经有三层可区分状态：

1. `routed_child_futures`：默认 correctness fallback，多 child future；
2. `coalesced_proxy_provider`：opt-in single external frame，proxy 内仍拆到多个
   worker；
3. `fused_provider`：未来真正由 provider 直接消费 `EdgeLoRAStageBatchPlan`。

语义上应进一步区分：

- `single_external_frame`：减少云侧 socket/frame 调度边界；
- `proxy_coalesced`：proxy 聚合多个 worker segment；
- `cuda_fused`：真正单 kernel / fused worker 消费 stage plan。

当前完成的是前两项中的 opt-in proxy 路径，不是第三项。

下一步应该在 Jetson 上启动/复用 coalesced proxy，给 provider group 配置
`coalesced_host/coalesced_port`，然后复跑 8020 full-module serving，对比：

- `routed_child_futures`
- `coalesced_proxy_provider`
- 未来真正 CUDA fused worker

同表报告 p95 TTFT、p95 TPOT、p95 e2e、`provider_roundtrip_ms`、
`coalesced_stage_segment_count` 和 SLO。

## 实验 38：Coalesced provider group metadata plumbing

日期：2026-07-06

### 目标

实验 37 已经让 `LayerRoutedEdgeLoRAResidualProvider` 能 opt-in 使用
`coalesced_host/coalesced_port/coalesced_timeout_s`。但真实 OpenAI serving 复跑
还需要从 `edge_lora_scheduler_policy` / extra-body 进入 runtime metadata；否则只能
手写 `edge_lora_provider_groups`，实验不可复现。

本轮补齐 policy -> materializer -> provider group 的配置透传。

### 代码改动

`vllm/lora/edge_lora_metadata.py`：

- 增加 `_provider_group_transport_overrides()`；
- 支持从 policy 读取：
  - `coalesced_host` 或 `edge_lora_coalesced_host`
  - `coalesced_port` 或 `edge_lora_coalesced_port`
  - `coalesced_timeout_s` 或 `edge_lora_coalesced_timeout_s`
- 自动生成 `edge_lora_provider_groups[group_id]` 时保留已有手写 group 字段，再
  合并 layer/module/stage/request-scope 字段；
- 如果 policy 顶层显式给了 coalesced transport 字段，则覆盖到目标 group。

`multiLora/experiments/write_openai_edge_lora_extra_body.py`：

- 增加参数：
  - `--provider-group-id`
  - `--coalesced-host`
  - `--coalesced-port`
  - `--coalesced-timeout-s`
- 当传入 `--coalesced-port` 时，生成的 policy 会包含
  `edge_lora_coalesced_*` 字段，materializer 会把它们放进 provider group。

### 测试覆盖

新增测试：

- `test_edge_lora_materializer_adds_coalesced_provider_group_transport`
  - 验证顶层 `edge_lora_coalesced_*` 字段会规范化进 provider group；
  - 验证 port/timeout 类型被转成 `int`/`float`。
- `test_edge_lora_materializer_preserves_manual_provider_group_transport`
  - 验证已有手写 `edge_lora_provider_groups[group_id]` 中的 coalesced 字段不会被
    自动 group 生成覆盖掉。

### 阶段结论

现在真实 serving 复跑的配置链条变成：

```text
extra-body edge_lora_scheduler_policy
  -> materialize_edge_lora_runtime_metadata()
  -> edge_lora_provider_groups[group_id].coalesced_host/port/timeout
  -> LayerRoutedEdgeLoRAResidualProvider._try_submit_coalesced_stage_batch_plan()
```

这一步不改变默认执行路径；只有 policy 明确提供 coalesced transport 时才会进入
`coalesced_proxy_provider`。下一步可以直接用脚本生成带 coalesced proxy 的
full-module extra-body，然后在 Jetson proxy 可用时复跑 8020/8016 serving。

## 实验 39：Multi-request scope disables approximate residual fallbacks

日期：2026-07-06

### 目标

当前 TTFT/TPOT 优化里存在几种近似路径：

- stale residual reuse；
- cold-miss stale-first / zero residual；
- bounded large-shape miss；
- bucket prewarm / async refresh。

这些路径只能在单 request scope 内作为性能优化使用。对于同一个 forward 中的
multi-request scope，即使 adapter identity 相同，也不能跨请求复用 activation
residual，否则会把 request-specific activation 变成共享 cache，破坏质量边界。

本轮把这个约束补成单测 gate。

### 测试改动

新增：

- `test_edge_lora_provider_multi_request_scope_disables_approx_fallbacks`

测试配置：

- `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`
- `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
- `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=8`
- `VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST=1`
- `VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK=1`
- `VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS=1`

metadata 中 `req_a` / `req_b` 使用同一个 adapter 和同一个显式
`edge_lora_cache_scope=shared_adapter_scope`。默认安全策略应忽略这个显式共享
scope，实际 cache scope 仍为 `req_a|req_b`，并且：

- `cache_scope_request_count=2`
- `cache_scope_reuse_allowed=False`
- 不触发 stale reuse；
- 不触发 cold-miss stale-first；
- 不触发 bounded large-shape miss；
- 不写 `_stale_cached_deltas`；
- 两次调用都走真实 remote delta。

### 验证

本地：

```text
.venv/bin/python -m py_compile tests/lora/test_layers.py vllm/lora/edge_lora_provider.py
```

5090 focused：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'does_not_cache_multi_request_scope or multi_request_scope_disables_approx_fallbacks or cold_miss_stale_first or bounded_large_shape_miss' -v

结果：5 passed, 369 deselected
```

5090 broader cache/request-scope 回归：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'cache_scope or stale_residual or cold_miss or bounded_large_shape or request_scope_future_records_overlap or physical_identity_for_alias_cache or scheduler_prewarm_syncs_bucket_cache' -v

结果：11 passed, 363 deselected
```

### 阶段结论

request-scope 质量约束现在有明确测试保护：

- single-request scope 可以使用 stale/bucket/cold fallback 等性能优化；
- multi-request scope 默认必须 fail closed 到真实 remote delta；
- 只有显式 `VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE=1` 才允许全局 cache scope，
  这属于实验/调试开关，不是默认 serving 策略。

这为下一步 request 内 overlap / grouped provider 提供了安全边界：优化可以隐藏
provider 等待，但不能通过跨请求 activation residual cache 来降低 TTFT。

## 实验 38：StageBatchPlan worker response frame contract

日期：2026-07-06

### 目标

实验 37 的 coalesced proxy 仍复用多个旧 worker response segment；要继续走向真正
provider-side fused worker，还需要一个与 `edge_lora_stage_batch_v1` request
对称的 response frame：

- worker 一次接收多个 activation segment；
- worker 一次返回多个 residual/delta segment；
- 云侧能按 `segment_index`、`layer_name`、`output_shape` 等元数据有序拆回；
- 协议继续显式声明不读写跨请求 activation residual cache。

这一步仍是 control-plane / wire contract，不是 CUDA/C++ fused GEMM 性能实现。

### 代码改动

`vllm/lora/edge_lora_provider.py` 新增：

- `encode_stage_batch_worker_response(request_meta, segments, worker_meta=...)`
- `parse_stage_batch_worker_response(frame)`

response frame 格式：

- 外层：`HEADER(meta_size, body_size) + meta_json + body`
- meta：
  - `response_type=edge_lora_stage_batch_v1`
  - `request_type`
  - `group_id`
  - `dependency_stage`
  - `segment_count`
  - `total_delta_payload_bytes`
  - `cache_policy=execute_only_no_activation_cache`
  - `activation_cache_read=false`
  - `activation_cache_write=false`
  - `worker_meta`
  - `segments`
- body：
  - `segment_count`
  - 每个 segment 的 `delta_payload_size + delta_payload`

parser 会 fail-closed：

- meta/body segment count 不一致时报错；
- `segment_index` 不按 0..N-1 顺序返回时报错；
- `delta_payload_size` 与 body 实际 payload 不一致时报错；
- body 末尾有 trailing bytes 时报错。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_worker_frame_round_trip or edge_lora_stage_batch_worker_response_rejects_bad_segments or edge_lora_stage_batch_payload_preserves_segments or edge_lora_stage_batch_plan_prefers_fused_provider_hook' -q

结果：4 passed, 366 deselected
```

新增/加强测试：

- `test_edge_lora_stage_batch_worker_frame_round_trip`
  - 先 encode/parse stage-batch request；
  - 再构造 fake worker residual segment；
  - encode/parse stage-batch response；
  - 验证 request/response type、group/stage、segment order、layer、payload、
    worker meta 与 no-cache 字段。
- `test_edge_lora_stage_batch_worker_response_rejects_bad_segments`
  - 验证错序 `segment_index` 会报错；
  - 验证错误 `delta_payload_size` 会报错。

### 阶段结论

当前已经具备真实 fused worker 的双向协议骨架：

1. `build_stage_batch_payload()` 把 `EdgeLoRAStageBatchPlan` 变成多个 activation
   segment；
2. `encode_stage_batch_worker_request()` / `parse_stage_batch_worker_request()`
   固化云侧到 worker 的 request frame；
3. `encode_stage_batch_worker_response()` / `parse_stage_batch_worker_response()`
   固化 worker 到云侧的 residual frame；
4. 双向 frame 都保留 no activation-cache 语义，避免回到跨请求 residual cache。

还没有完成的部分：

- Jetson worker 端真正解析 `edge_lora_stage_batch_v1` request；
- worker 端按 segment 执行 LoRA residual 并返回 stage-batch response；
- 云侧 provider 将 parsed response delta 解码成 tensor 并写入
  `EdgeLoRABatchFuture.residuals`；
- 真实 serving 复跑，确认 `request_scope_stage_batch_plan_execution`
  进入 `fused_provider` 或明确的 stage-batch worker 路径；
- 再报告 TTFT/TPOT/e2e/SLO 和 provider RTT 是否实际下降。

## 实验 39：StageBatchPlan response decode into residual tensors

日期：2026-07-06

### 目标

实验 38 已经固定了 worker response frame，但它只证明“bytes 能 round-trip”。
真实 fused worker 接入云侧前，还需要一个解码层，把 parsed response segment
恢复成各 module 的 residual tensor，并严格对齐原始 `EdgeLoRAStageBatchPlan`。

本轮目标：

- 将 stage-batch response segment 的 `delta_payload` 解码成 tensor；
- 按 plan item 顺序返回 `tuple[torch.Tensor | None, ...]`；
- 校验 `segment_index`、`layer_name`、`output_shape`、`wire_dtype`；
- 保留 no activation-cache trace 字段；
- 为后续 `finish_stage_batch_plan()` 接真实 worker response 做准备。

### 代码改动

`vllm/lora/edge_lora_provider.py` 新增：

- `decode_stage_batch_worker_response_segments(plan, response_meta, response_segments, codec_backend="python")`

它会：

1. `plan.validate()`；
2. 检查 response segment 数量等于 plan item 数量；
3. flatten 每个 child plan 的 expected layer/wire dtype；
4. 检查 segment 顺序和 layer/order 是否匹配；
5. 使用既有 `_decode_delta()` 按 `fp16/int8/int4` codec 解码；
6. 返回 residual tensors 和 decode meta。

decode meta 包含：

- `request_scope_stage_batch_response_decoded`
- `request_scope_stage_batch_response_segment_count`
- `request_scope_stage_batch_response_layer_names`
- `request_scope_stage_batch_response_cache_policy`
- `stage_batch_response_activation_cache_read`
- `stage_batch_response_activation_cache_write`
- `stage_batch_response_total_delta_payload_bytes`
- `stage_batch_response_worker_meta`
- `stage_batch_response_delta_codec_backends`

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_worker_response_decodes_residuals or edge_lora_stage_batch_worker_frame_round_trip or edge_lora_stage_batch_worker_response_rejects_bad_segments or edge_lora_stage_batch_payload_preserves_segments or edge_lora_stage_batch_plan_prefers_fused_provider_hook' -q

结果：5 passed, 368 deselected
```

新增测试：

- `test_edge_lora_stage_batch_worker_response_decodes_residuals`
  - 构造 qkv/out 两个 fp16 response segment；
  - parse response frame；
  - decode 成 residual tensors；
  - 验证 tensor shape/value、layer order、worker meta、no-cache trace；
  - 验证错误 `layer_name` 会 fail-closed。

### 阶段结论

现在 stage-batch fused worker 的云侧协议骨架已经从 bytes contract 推进到
tensor contract：

1. request: plan -> activation segments -> request frame；
2. response: response frame -> delta segments -> residual tensors；
3. 两边都保留 request-scope / no activation-cache 约束。

仍未完成：

- 真实 Jetson worker 解析 stage-batch request；
- worker 内执行多 segment LoRA residual；
- 云侧 provider 在 `submit_stage_batch_plan()` / `finish_stage_batch_plan()` 中走
  真实 stage-batch socket；
- 真实 8020/8016 serving 下证明 `stage_batch_response_decoded=true`，并比较
  TTFT/TPOT/e2e/SLO。

## 实验 40：opt-in StageBatchPlan worker socket path

日期：2026-07-06

### 目标

实验 39 已经把 worker response 解码成 residual tensor，但还没有把这条双向
stage-batch 协议接到 routed provider 的 submit path。本轮目标是给
`LayerRoutedEdgeLoRAResidualProvider` 增加一个 opt-in stage-batch worker socket
路径：

- provider group 配置 `stage_batch_host/stage_batch_port` 时启用；
- 云侧将 `EdgeLoRAStageBatchPlan` 编码成 `edge_lora_stage_batch_v1` request；
- worker 返回 `edge_lora_stage_batch_v1` response；
- 云侧 parse/decode response segments 成 residual tensors；
- meta 明确标记 execution=`stage_batch_worker`。

这一步仍使用 fake socket 测试，不代表真实 Jetson fused worker 已经完成。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- `LayerRoutedEdgeLoRAResidualProvider.submit_stage_batch_plan()` 现在按顺序选择：
  1. `stage_batch_worker`：当 group 中存在 `stage_batch_port`；
  2. `coalesced_proxy_provider`：当 group 中存在 `coalesced_port`；
  3. `routed_child_futures`：默认 fallback。
- 新增 `_try_submit_stage_batch_worker_plan(plan)`：
  - `build_stage_batch_payload()`；
  - `encode_stage_batch_worker_request()`；
  - socket `_send_frame()` / `_recv_frame()`；
  - `parse_stage_batch_worker_response()`；
  - `decode_stage_batch_worker_response_segments()`；
  - 返回 `EdgeLoRABatchFuture(residuals=...)`。

新增 trace/meta 字段：

- `request_scope_stage_batch_plan_execution=stage_batch_worker`
- `request_scope_stage_batch_plan_fused=true`
- `request_scope_stage_batch_plan_single_external_frame=true`
- `request_scope_stage_batch_plan_proxy_coalesced=false`
- `request_scope_stage_batch_plan_cuda_fused=<worker meta>`
- `request_scope_stage_batch_plan_execution_kind=stage_batch_worker`
- `stage_batch_worker_host`
- `stage_batch_worker_port`
- `stage_batch_worker_segment_count`
- `stage_batch_worker_request_meta`
- `stage_batch_worker_response_meta`
- `request_scope_stage_batch_response_decoded`

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_plan_uses_stage_batch_worker or edge_lora_stage_batch_worker_response_decodes_residuals or edge_lora_stage_batch_plan_uses_coalesced_proxy_provider or edge_lora_stage_batch_plan_prefers_fused_provider_hook' -q

结果：4 passed, 371 deselected
```

新增测试：

- `test_edge_lora_stage_batch_plan_uses_stage_batch_worker`
  - fake socket 验证云侧只发送一个 stage-batch request frame；
  - fake worker parse request frame，并返回 stage-batch response frame；
  - routed provider decode residual tensors；
  - 验证 residual values、execution meta、single frame、no-cache decode meta。

### 阶段结论

现在 grouped/fused provider 路径已经有四个可区分状态：

1. `routed_child_futures`：默认 fallback，多 child future；
2. `coalesced_proxy_provider`：一个外层 frame，但 proxy 内仍拆到旧 worker；
3. `stage_batch_worker`：一个 stage-batch frame，云侧按 stage-batch response
   decode residual tensors；
4. `fused_provider`：未来真正 CUDA/C++ fused worker 或 provider-native fused
   implementation。

本轮完成的是第 3 项的云侧 socket path 和 fake-worker contract。下一步才是：

- 在 Jetson worker 中实现 `edge_lora_stage_batch_v1` request parser；
- worker 端执行多 segment residual；
- 返回 stage-batch response；
- 用真实 8016/8020 serving 验证 trace 中出现
  `request_scope_stage_batch_plan_execution=stage_batch_worker` 与
  `request_scope_stage_batch_response_decoded=true`；
- 再比较 TTFT/TPOT/e2e/SLO 与 `coalesced_proxy_provider`、
  `routed_child_futures`。

## 实验 41：NumPy stage-batch worker TCP smoke

日期：2026-07-06

### 目标

实验 40 证明了云侧 provider 可以通过 fake socket 走
`stage_batch_worker` 路径，但 worker 端还没有真实解析
`edge_lora_stage_batch_v1`。本轮先在 NumPy persistent worker 上实现协议，
用于验证真实 TCP frame 的端到端可执行性：

- worker 能 parse stage-batch request frame；
- 每个 segment 能 decode activation、执行 synthetic LoRA residual、encode delta；
- worker 能返回 stage-batch response frame；
- 云侧 provider 能 parse/decode response 成 residual tensors；
- 两轮请求复用同一个 persistent stage-batch socket。

这仍不是 Jetson CUDA fused worker 性能结论；它是 worker 协议 smoke。

### 代码改动

`multiLora/experiments/remote_lora_block_persistent_numpy_server.py`：

- 新增 `parse_stage_batch_request()`；
- 新增 `encode_stage_batch_response()`；
- 新增 `handle_stage_batch_request()`；
- 新增 `handle_connection()`；
- server 从单次 `accept()` 改为 multi-accept loop，避免 readiness probe 或坏连接
  让 worker 退出；
- synthetic `lora_weights()` 支持 `out_features != hidden`，覆盖 qkv/out 这类
  输入/输出宽度不同的 segment。

`vllm/lora/edge_lora_provider.py`：

- stage-batch request segment 现在补充：
  - `rank`
  - `block_size`
- 这些字段来自 child `EdgeLoRAResidualProvider`，让 worker 不需要猜 LoRA
  rank 或 block layout。

`multiLora/experiments/stage_batch_numpy_worker_smoke.py`：

- 新增可复现 smoke 脚本；
- 自动启动 NumPy worker；
- 通过 `LayerRoutedEdgeLoRAResidualProvider` 走真实 TCP stage-batch path；
- 连续两轮请求验证 persistent socket；
- 输出 JSON summary。

### 测试

本地：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/stage_batch_numpy_worker_smoke.py \
  multiLora/experiments/remote_lora_block_persistent_numpy_server.py \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py

结果：pass
```

5090 focused：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  multiLora/experiments/remote_lora_block_persistent_numpy_server.py

.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_plan_uses_stage_batch_worker or edge_lora_stage_batch_worker_response_decodes_residuals or edge_lora_stage_batch_worker_frame_round_trip' -q

结果：3 passed, 372 deselected
```

5090 real TCP smoke：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/stage_batch_numpy_worker_smoke.py \
  multiLora/experiments/remote_lora_block_persistent_numpy_server.py

.venv/bin/python multiLora/experiments/stage_batch_numpy_worker_smoke.py \
  --port 9788 --rounds 2
```

输出：

```json
{"execution": "stage_batch_worker", "ok": true, "persistent_socket": true, "provider_roundtrip_ms": 0.3123159985989332, "response_decoded": true, "rounds": 2, "segment_count": 2, "shapes": [[[1, 4], [1, 5]], [[1, 4], [1, 5]]], "worker_backend": "numpy_stage_batch_worker"}
```

### 阶段结论

现在已经从 fake socket contract 推进到真实 TCP worker smoke：

1. 云侧 provider 能发送 `edge_lora_stage_batch_v1`；
2. worker 端能解析并执行多 segment residual；
3. worker 能返回 stage-batch response；
4. 云侧能 decode residual tensors；
5. socket 能在 warmed serving 口径下跨请求复用。

仍未完成：

- CUDA worker 端实现同一 `edge_lora_stage_batch_v1` parser/executor；
- 使用真实 LoRA 权重而不是 NumPy synthetic weights；
- Jetson 上启动 stage-batch worker；
- OpenAI/vLLM serving 中配置 `stage_batch_host/stage_batch_port`；
- 复跑 8016/8020 full-module serving，报告 TTFT/TPOT/e2e/SLO。

## 实验 42：Jetson CUDA stage-batch worker protocol smoke

日期：2026-07-06

### 目标

实验 41 已经用 NumPy worker 证明 `edge_lora_stage_batch_v1` 真实 TCP frame
可端到端执行。本轮继续把同一协议接入 Jetson CUDA worker：

- CUDA worker 能识别 `edge_lora_stage_batch_v1` frame；
- 解析 request meta 中的 segment descriptors；
- 按 segment 读取 activation payload；
- 复用已有 `run_cuda()` 执行每个 segment；
- 返回 stage-batch response frame；
- 云侧 provider 能 decode response 成 residual tensors；
- 两轮请求复用 persistent socket。

当前 CUDA 实现是 **segment-serial stage-batch worker**：一个 TCP frame 内多个
CUDA segment 顺序执行。它不是 single CUDA kernel fused GEMM，但已经是真实
Jetson CUDA worker 协议支持。

### 代码改动

`multiLora/experiments/remote_lora_block_persistent_cuda_server.cu`：

- 新增固定 schema JSON helper：
  - `json_escape()`
  - `json_find_key()`
  - `json_u64()`
  - `json_string()`
  - `json_object_end()`
- 新增 `StageBatchSegment`；
- 新增 `is_stage_batch_frame()`；
- 新增 `run_stage_batch_cuda()`；
- main loop 在旧 5/6-field payload 解析前先识别 stage-batch frame；
- stage-batch path 复用 `run_cuda()` 与 per-segment `Buffers`；
- response meta 标记：
  - `response_type=edge_lora_stage_batch_v1`
  - `worker_meta.backend=cuda_stage_batch_worker`
  - `worker_meta.cuda_fused=false`

`vllm/lora/edge_lora_provider.py` 已在上一轮补充 request segment 的
`rank/block_size`，本轮 CUDA worker 依赖这两个字段执行。

### 编译

5090 编译检查：

```text
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o /tmp/remote_lora_stage_batch_cuda_server_check

结果：pass
产物：/tmp/remote_lora_stage_batch_cuda_server_check
```

Jetson 编译：

```text
cd /mnt/ssd/vllm
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_20260706
```

结果：

```text
-rwxr-xr-x 1 root root 876K Jul  6 10:57 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_20260706
```

编译仅有既有 unused parameter warning：

```text
warning: parameter "rows" was declared but never referenced
```

### Jetson smoke

启动 Jetson worker：

```text
cd /mnt/ssd/vllm
multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_20260706 \
  --host 0.0.0.0 \
  --port 9790 \
  --max-connections 0
```

5090 侧运行：

```text
cd /home/hucc/vllm
.venv/bin/python multiLora/experiments/stage_batch_numpy_worker_smoke.py \
  --host 100.119.106.3 \
  --port 9790 \
  --rounds 2 \
  --no-start-worker \
  --timeout-s 10
```

输出：

```json
{"execution": "stage_batch_worker", "ok": true, "persistent_socket": true, "provider_roundtrip_ms": 56.69153097551316, "response_decoded": true, "rounds": 2, "segment_count": 2, "shapes": [[[1, 4], [1, 5]], [[1, 4], [1, 5]]], "worker_backend": "cuda_stage_batch_worker"}
```

测试后已停止临时 9790 worker，端口释放。

### 阶段结论

现在 stage-batch worker 已经跨过了三个 gate：

1. fake socket provider contract；
2. NumPy worker 真实 TCP smoke；
3. Jetson CUDA worker 真实 TCP smoke。

这说明 `stage_batch_worker` 的 request/response protocol、云侧 decode、persistent
socket、Jetson CUDA worker parser/executor 都已经连通。

仍未完成：

- CUDA worker 当前是 segment-serial，不是 single-kernel fused；
- 还没有加载真实 qkv/o/gate_up/down 多模块 LoRA 权重；
- 还没有把 8016/8020 serving 配置切到 `stage_batch_host/stage_batch_port`；
- 还没有在 full-module/quality-gated policy 下复跑质量与 TTFT/TPOT/e2e；
- 还需要比较：
  - `routed_child_futures`
  - `coalesced_proxy_provider`
  - `stage_batch_worker`
  - 未来真正 `fused_provider`

## 实验 43：Stage-batch serving config gate and cuda_fused trace fix

日期：2026-07-06

### 目标

实验 42 已经证明 Jetson CUDA worker 可以消费 `edge_lora_stage_batch_v1`，但
serving 复跑还需要一个可复现配置入口。本轮检查并收敛：

- policy -> materializer -> provider group 是否能透传 `stage_batch_host/port`；
- OpenAI extra_body 是否能直接生成 stage-batch 配置；
- provider trace 中 `cuda_fused` 是否从 worker meta 读取。

### 代码/配置状态

当前配置链路已经存在：

`vllm/lora/edge_lora_metadata.py` 支持以下字段进入
`edge_lora_provider_groups[group_id]`：

- `stage_batch_host` / `edge_lora_stage_batch_host`
- `stage_batch_port` / `edge_lora_stage_batch_port`
- `stage_batch_timeout_s` / `edge_lora_stage_batch_timeout_s`
- `stage_batch_codec_backend` / `edge_lora_stage_batch_codec_backend`

`multiLora/experiments/write_openai_edge_lora_extra_body.py` 支持：

- `--stage-batch-host`
- `--stage-batch-port`
- `--stage-batch-timeout-s`
- `--stage-batch-codec-backend`

本轮生成 serving artifact：

```text
multiLora/experiments/openai_edge_lora_extra_body_layer0_stage_batch_20260706.json
```

生成命令：

```text
.venv/bin/python multiLora/experiments/write_openai_edge_lora_extra_body.py \
  --stage-batch-port 9790 \
  --stage-batch-host 100.119.106.3 \
  --stage-batch-timeout-s 120 \
  --stage-batch-codec-backend torch_cuda \
  --output multiLora/experiments/openai_edge_lora_extra_body_layer0_stage_batch_20260706.json
```

该 artifact 已同步到：

- 5090：`/home/hucc/vllm/multiLora/experiments/openai_edge_lora_extra_body_layer0_stage_batch_20260706.json`
- Jetson：`/mnt/ssd/vllm/multiLora/experiments/openai_edge_lora_extra_body_layer0_stage_batch_20260706.json`

### Trace 修正

`vllm/lora/edge_lora_provider.py`：

- `request_scope_stage_batch_plan_cuda_fused` 现在从
  `response_meta["worker_meta"]["cuda_fused"]` 读取；
- 之前读取 response 顶层 `cuda_fused`，会漏掉 CUDA worker 在 worker meta 中
  返回的 fused 状态。

当前 Jetson CUDA stage-batch worker 返回：

```text
worker_meta.backend=cuda_stage_batch_worker
worker_meta.cuda_fused=false
```

这符合当前实现：真实 CUDA worker 已接入 stage-batch 协议，但仍是
segment-serial，不是 single-kernel fused。

### 测试

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  vllm/lora/edge_lora_metadata.py \
  multiLora/experiments/write_openai_edge_lora_extra_body.py

结果：pass
```

5090 focused：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  vllm/lora/edge_lora_metadata.py \
  multiLora/experiments/write_openai_edge_lora_extra_body.py

.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'edge_lora_stage_batch_plan_uses_stage_batch_worker or edge_lora_materializer_adds_stage_batch_provider_group_transport or edge_lora_materializer_adds_coalesced_provider_group_transport' -q

结果：3 passed, 373 deselected
```

测试覆盖：

- `test_edge_lora_materializer_adds_stage_batch_provider_group_transport`
  - 验证 stage-batch host/port/timeout/codec 能进入 provider group；
- `test_edge_lora_stage_batch_plan_uses_stage_batch_worker`
  - fake worker meta 设置 `cuda_fused=true`；
  - 验证 `request_scope_stage_batch_plan_cuda_fused=true` 从 worker meta 透出；
- coalesced materializer 测试继续通过，说明没有破坏旧配置入口。

### 阶段结论

现在 stage-batch worker 已经具备 serving 复跑所需的配置入口：

1. extra_body 可以写入 `edge_lora_stage_batch_*`；
2. materializer 可以把它转成 provider group；
3. routed provider 可以选择 `stage_batch_worker`；
4. trace 可以区分 `stage_batch_worker` 与真正 `cuda_fused`。

下一步可以进入真实 serving gate：

- 启动 Jetson 9790 stage-batch CUDA worker；
- 用 `openai_edge_lora_extra_body_layer0_stage_batch_20260706.json` 调 8016/8020；
- trace gate 检查：
  - `request_scope_stage_batch_plan_execution=stage_batch_worker`
  - `request_scope_stage_batch_response_decoded=true`
  - `request_scope_stage_batch_plan_cuda_fused=false`（当前预期）
- 然后再比较 TTFT/TPOT/e2e/SLO。

## 补充实验：Stage/coalesced persistent socket gate

日期：2026-07-06

### 目标

实验 40 已经把 stage-batch worker socket path 接到 routed provider，但如果每个
stage plan 都重新 `create_connection()`，TTFT/TPOT 测量会混入 TCP 建连成本，
也不符合 warmed serving 的常驻 provider 口径。本轮目标是把这部分收敛成
provider-level persistent socket：

- `stage_batch_worker` 按 `(kind, host, port)` 复用 socket；
- `coalesced_proxy_provider` 也按同样 key 复用 socket；
- 每个 socket 使用独立 lock，避免同一个 TCP stream 上的 frame 交错；
- 只有 `LayerRoutedEdgeLoRAResidualProvider.close()` 时发送 request id `0`
  的关闭帧；
- 失败时 drop 当前 socket，下次重新连接。

这一步仍是 provider contract gate，不是最终性能数据。它的意义是：后续真实
serving 复跑时，per-request residual latency 不应再包含重复建连成本。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- 新增 `_stage_sockets`、`_stage_socket_locks`、`_stage_socket_guard`；
- 新增 `_stage_socket_key()`、`_stage_socket_lock()`、`_stage_socket()`、
  `_drop_stage_socket()`；
- `_try_submit_stage_batch_worker_plan()` 改为复用 persistent socket；
- `_try_submit_coalesced_stage_batch_plan()` 改为复用 persistent socket；
- `close()` 统一关闭 stage/coalesced persistent sockets，再关闭 child
  providers。

新增/更新 meta：

- `stage_batch_worker_persistent_socket=true`
- `coalesced_stage_persistent_socket=true`

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090 focused：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'coalesced_proxy_provider or stage_batch_plan_uses_stage_batch_worker' -v

结果：2 passed, 373 deselected
```

5090 broader stage/ready-group set：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_batch_worker or coalesced_proxy_provider or stage_batch_plan or ready_group_accumulator' -v

结果：13 passed, 362 deselected
```

新增/修正的测试语义：

- `test_edge_lora_stage_batch_plan_uses_coalesced_proxy_provider`
  - 连续两次 `run_once()`；
  - 验证只调用一次 `socket.create_connection()`；
  - 验证两次 request frame 都走同一个 fake socket；
  - 验证 `close()` 才发送 `(0, b"")` 关闭帧。
- `test_edge_lora_stage_batch_plan_uses_stage_batch_worker`
  - 同样验证两次 stage-batch worker submit 只建一次连接；
  - 验证 `stage_batch_worker_persistent_socket=true`；
  - 验证 close frame 只在 provider close 时发送。

### 阶段结论

现在 stage/coalesced provider 已经更接近 warmed serving 口径：

1. request-scope residual 仍然不跨请求缓存 activation residual；
2. 可以跨请求复用 provider 控制连接；
3. stage plan 的 single external frame 与 persistent socket 已经能分开记录；
4. 后续真实 TTFT 优化可以把注意力放到 worker 内多 segment execution、
   request 内 overlap 和 scheduler ready-work grouping，而不是重复 TCP 建连。

剩余工作：

- Jetson worker 实现 `edge_lora_stage_batch_v1` parser/executor；
- provider trace 记录真实 persistent socket 下的 RTT、payload bytes 和 hidden
  fraction；
- request 内 overlap：provider submit 提前、真正需要 residual 时 finish；
- full-module/quality-gated policy 下复跑质量 smoke，不能再用 qkv-only 当质量结论；
- 同场比较 `routed_child_futures`、`coalesced_proxy_provider`、
  `stage_batch_worker`、未来 `fused_provider` 的 TTFT/TPOT/e2e/SLO。

## 补充实验：Stage-batch worker 异步 submit/finish overlap gate

日期：2026-07-06

### 目标

上一轮已经把 `stage_batch_worker` 做成 single external frame 和 persistent
socket，但代码里 `_try_submit_stage_batch_worker_plan()` 仍然在 submit 阶段同步
执行 `send -> recv -> decode`。这会导致一个问题：

- trace 上看起来是 stage-batch；
- 实际上 provider RTT 已经卡在 submit 点；
- 后续本地计算无法隐藏这段 RTT；
- `provider_hidden_ms/provider_hidden_fraction` 也无法真实反映 request 内 overlap。

本轮目标是把 stage-batch worker 改成真正的 request-scope async future：

- submit 阶段只构造 payload，并把 worker RPC 提交到 provider executor；
- finish 阶段才等待 result future；
- finish 时记录 `provider_ready_ms`、`provider_wait_ms`、
  `provider_hidden_ms`、`provider_hidden_fraction`；
- 仍保持 `cache_policy=execute_only_no_activation_cache`，不引入跨请求
  activation residual cache。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- `EdgeLoRABatchFuture` 新增 `result_future`，用于保存 stage-batch worker 的
  后台 RPC future；
- `_try_submit_stage_batch_worker_plan()` 不再同步等待 response，而是提交
  `_run_stage_batch_worker_plan()`；
- `_run_stage_batch_worker_plan()` 负责原来的 persistent socket
  `send/recv/decode` 逻辑，并返回 `(residuals, meta)`；
- `finish_batch_plan()` 在遇到 `EdgeLoRAStageBatchPlan + result_future` 时等待
  future，并补充 overlap trace 字段；
- 新增 `request_scope_stage_batch_overlap_future=true`。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_batch_worker_submit_overlaps_until_finish or stage_batch_plan_uses_stage_batch_worker or stage_batch_plan_does_not_group_cross_request_modules' -q

结果：3 passed, 374 deselected, 16 warnings in 3.10s
```

新增测试：

- `test_edge_lora_stage_batch_worker_submit_overlaps_until_finish`
  - fake worker response 人为 sleep 50ms；
  - 验证 `flush_submit_stage()` 在 30ms 内返回；
  - 验证等待发生在 `finish()`；
  - 验证 trace 中：
    - `request_scope_stage_batch_plan_execution=stage_batch_worker`
    - `request_scope_stage_batch_overlap_future=true`
    - `provider_hidden_ms > 0`
    - `provider_hidden_fraction > 0`

### 阶段结论

这一步把 stage-batch 从“单 frame 但同步阻塞”推进到“单 frame + persistent
socket + async submit/finish”。它直接对应 TTFT/TPOT 优化里的 request 内
overlap 目标：远端 residual 可以在 request 内提前提交，后续本地计算继续前进，
直到依赖点需要 residual 时再 finish。

当前仍然不是最终性能结论：

- 测试证明的是 provider contract 和 overlap trace gate；
- 真实 Jetson serving 还需要复跑，确认 `provider_hidden_fraction` 在实际
  model forward 中是否足够高；
- 当前 CUDA stage-batch worker 仍是 segment-serial，不是单 kernel fused
  unpack/dequant/GEMM；
- full-module/quality-gated policy 下的 TTFT/TPOT/e2e/SLO 仍需实测。

## 补充实验：Coalesced proxy 异步 submit/finish overlap gate

日期：2026-07-06

### 目标

上一轮只把 `stage_batch_worker` 改成 async submit/finish，但
`coalesced_proxy_provider` 这条 single external frame 路径仍在
`_try_submit_coalesced_stage_batch_plan()` 内同步执行 `send -> recv -> decode`。
这会造成同样的问题：虽然外部已经合成一个 frame，provider RTT 仍然卡在 submit
阶段，无法被 request 内后续计算隐藏。

本轮目标是把 coalesced proxy 也纳入同一个 request-scope overlap contract：

- submit 阶段构造 coalesced payload 后立刻提交后台 RPC；
- finish 阶段等待 result future；
- 复用 `EdgeLoRABatchFuture.result_future` 与 stage-batch worker 的 finish
  逻辑；
- 保持 `coalesced_proxy_provider` 的语义：一个外部 frame，proxy 内仍拆给
  旧 worker；
- 仍然不读写跨请求 activation residual cache。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- `_try_submit_coalesced_stage_batch_plan()` 不再同步等待 proxy response；
- 新增 `_run_coalesced_stage_batch_plan()`，承接原来的 persistent socket
  `send/recv/decode` 逻辑；
- coalesced proxy 返回 `EdgeLoRABatchFuture(result_future=...)`；
- `finish_batch_plan()` 复用上一轮新增的 result-future wait path，统一记录：
  - `request_scope_stage_batch_overlap_future=true`
  - `provider_ready_ms`
  - `provider_wait_ms`
  - `provider_hidden_ms`
  - `provider_hidden_fraction`

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'coalesced_stage_submit_overlaps_until_finish or stage_batch_plan_uses_coalesced_proxy_provider or stage_batch_worker_submit_overlaps_until_finish or stage_batch_plan_uses_stage_batch_worker' -q

结果：4 passed, 374 deselected, 16 warnings in 1.86s
```

新增测试：

- `test_edge_lora_coalesced_stage_submit_overlaps_until_finish`
  - fake coalesced proxy response 人为 sleep 50ms；
  - 验证 `flush_submit_stage()` 在 30ms 内返回；
  - 验证等待发生在 `finish()`；
  - 验证 trace 中：
    - `request_scope_stage_batch_plan_execution=coalesced_proxy_provider`
    - `request_scope_stage_batch_overlap_future=true`
    - `provider_hidden_ms > 0`
    - `provider_hidden_fraction > 0`

### 阶段结论

现在两条 single-frame provider path 都具备 request 内 overlap gate：

1. `coalesced_proxy_provider`：
   - single external frame；
   - persistent socket；
   - async submit/finish；
   - proxy 内仍拆旧 worker。
2. `stage_batch_worker`：
   - single external frame；
   - persistent socket；
   - async submit/finish；
   - worker 直接消费 stage-batch v1 payload。

这比上一轮更完整：后续真实 serving benchmark 可以同时比较
`routed_child_futures`、`coalesced_proxy_provider` 和 `stage_batch_worker`，并用
`provider_hidden_fraction` 判断 request 内 overlap 是否真的隐藏了 provider
latency。

仍然需要注意：

- coalesced proxy 不是最终 fused compute，它主要验证单连接/单 frame/overlap；
- 当前 `stage_batch_worker` 的 CUDA 实现仍是 segment-serial；
- 真正要把 TTFT/TPOT 拉近 cloud，还需要 worker 内 grouped/fused encode/decode
  与 GEMM，以及真实 serving 复跑。

## 补充实验：Stage-batch async timeout fallback guard

日期：2026-07-06

### 触发背景

准备进入真实 serving gate 前，先检查当前远端环境：

- Jetson worker：
  - `9180/9181/9182/9183` open；
  - `9210/9212/9213` open；
  - `9214/9790` closed。
- 5090：
  - GPU0/1/2 有进程占用；
  - `8016/8020/8019` 的 `/v1/models` 均返回 `000`；
  - 当前没有可直接复跑的 OpenAI server。

因此本轮没有直接做真实 serving trace，而是先补真实 serving 前必须具备的可靠性
guard：异步 stage/coalesced future 如果在 finish 阶段遇到 timeout/断连/RuntimeError，
不能把异常继续抛到上层，避免 provider timeout 杀死 request 或 EngineCore。

### 目标

当 `EdgeLoRABatchFuture.result_future` 失败时：

- 不向上抛出 provider 异常；
- 返回与 stage plan item 数一致的 `None` residual；
- 上层按已有语义 skip residual；
- trace 中明确记录 fallback 与错误类型；
- 仍保留 overlap wait/hidden 统计，便于后续定位 tail。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- `finish_batch_plan()` 在处理 `EdgeLoRAStageBatchPlan + result_future` 时捕获：
  - `OSError`
  - `TimeoutError`
  - `ConnectionError`
  - `RuntimeError`
- 失败时生成 fallback meta：
  - `provider_fallback=true`
  - `provider_fallback_reason=stage_batch_remote_failed`
  - `provider_error_type`
  - `provider_error`
  - `request_scope_stage_batch_plan_execution=stage_batch_failed`
  - `request_scope_stage_batch_plan_execution_kind=fallback_skip_residual`
  - `request_scope_stage_batch_fallback_skip_residual=true`
  - `request_scope_stage_batch_fallback_result_count`
  - `request_scope_stage_batch_overlap_future=true`
  - `provider_ready_ms/provider_wait_ms/provider_hidden_ms/provider_hidden_fraction`
- 返回 `tuple(None for _ in plan.items)`。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_batch_future_timeout_falls_back_to_skip_residual or coalesced_stage_submit_overlaps_until_finish or stage_batch_worker_submit_overlaps_until_finish or stage_batch_plan_uses_stage_batch_worker' -q

结果：4 passed, 375 deselected, 16 warnings in 3.45s
```

新增测试：

- `test_edge_lora_stage_batch_future_timeout_falls_back_to_skip_residual`
  - fake `_recv_frame` 抛 `TimeoutError("stage worker timed out")`；
  - 验证 `accumulator.finish()` 不抛异常；
  - 验证结果为 `[(None, None)]`；
  - 验证 fallback meta：
    - `provider_fallback=true`
    - `provider_fallback_reason=stage_batch_remote_failed`
    - `provider_error_type=TimeoutError`
    - `request_scope_stage_batch_fallback_skip_residual=true`
    - `request_scope_stage_batch_plan_execution_kind=fallback_skip_residual`
    - `request_scope_stage_batch_overlap_future=true`

### 阶段结论

现在 request-scope grouped/stage path 多了一个真实 serving 必须有的安全边界：
provider worker timeout 不再直接杀死请求，而是 bounded fallback 到 skip residual，并把
错误显式写入 trace。

这不是质量最终方案；skip residual 只能作为故障降级。正常性能/质量结论仍必须在
provider 成功返回 residual 的路径上复跑：

1. 启动 5090 OpenAI server；
2. 启动或复用 Jetson stage-batch/coalesced worker；
3. 用 full-module/quality-gated extra_body；
4. 检查 trace：
   - `request_scope_stage_batch_plan_execution`
   - `request_scope_stage_batch_overlap_future`
   - `provider_hidden_fraction`
   - `provider_fallback=false`
5. 再统计 TTFT/TPOT/e2e/SLO。

## 补充实验：Stage/coalesced overlap trace validator

日期：2026-07-06

### 目标

前面已经补了 async submit/finish、persistent socket 和 timeout fallback，但真实
serving 复跑后还需要一个自动 gate，确认 trace 真的走了目标路径。否则很容易出现
两类假阳性：

1. benchmark 表格有 TTFT/TPOT，但 provider trace 其实仍是旧
   `request_scope_batch_plan`；
2. trace 走了 stage/coalesced，但全部 fallback/skip residual，不能作为正常性能或
   质量证据。

本轮新增 validator，只检查 provider trace 的执行路径和 overlap/fallback 证据，不替代
最终 benchmark。

### 新增脚本

`multiLora/experiments/validate_stage_overlap_trace_20260706.py`

输入：

```text
--trace <provider_trace.jsonl>
--output <summary.json>
--min-stage-rows
--min-overlap-coverage
--min-hidden-fraction
--max-fallback-rows
--max-p95-wait-ms
```

核心 pass 条件：

- trace 非空；
- 至少有 `request_scope_stage_batch_plan=true`；
- `request_scope_stage_batch_plan_execution` 必须是：
  - `stage_batch_worker`，或
  - `coalesced_proxy_provider`；
- stage/coalesced row 必须有 `request_scope_stage_batch_overlap_future=true`；
- fallback row 数量不超过阈值，默认必须为 0；
- `provider_hidden_fraction` 不低于阈值，默认 `0.5`；
- 可选检查 `p95(provider_wait_ms)` 上限。
- 默认要求每条 stage/coalesced row 的
  `request_scope_stage_batch_plan_request_ids` 只包含一个 request id，确保
  stage/coalesced path 仍是 request-scope；如需诊断旧实验，可显式传
  `--allow-cross-request-stage`。

输出：

- `status=pass/fail`
- 每个 pass condition 的布尔结果；
- row counts；
- executions；
- hidden fraction / wait / ready 的摘要；
- fallback samples。

### Negative gate 验证

用已有旧 trace 验证 validator 是否能挡住错误路径：

```text
.venv/bin/python multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  --trace multiLora/experiments/openai_edge_8020_wait_stage_retry_provider_trace_20260706.jsonl \
  --output multiLora/experiments/stage_overlap_negative_gate_20260706.json
```

结果符合预期：`status=fail`。

关键输出：

```json
{
  "status": "fail",
  "counts": {
    "rows": 36,
    "stage_rows": 0,
    "expected_execution_rows": 0,
    "overlap_rows": 0,
    "fallback_rows": 0
  },
  "pass_conditions": {
    "has_rows": true,
    "has_stage_rows": false,
    "has_expected_execution": false,
    "overlap_coverage": false,
    "no_fallback": true,
    "hidden_fraction": false,
    "p95_wait_ms": true
  }
}
```

这说明旧 trace 虽然有 provider RTT 和 batch plan 字段，但没有 stage/coalesced
async overlap 证据，不能作为当前阶段目标的通过结果。

随后补充 no-cross-request gate：

- validator 新增 `request_scope_only` pass condition；
- 输出新增 `cross_request_stage_rows` 和 `cross_request_stage_samples`；
- 默认 `allow_cross_request_stage=false`；
- synthetic cross-request stage trace 会 fail；
- 只有显式 `--allow-cross-request-stage` 才能放行诊断用途。

### 测试

本地：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py

结果：pass
```

5090：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_overlap_trace_validator or stage_batch_future_timeout_falls_back_to_skip_residual' -q

结果：2 passed, 378 deselected, 16 warnings in 3.21s
```

补充 no-cross-request gate 后复测：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_overlap_trace_validator' -q

结果：1 passed, 379 deselected, 16 warnings in 1.66s
```

新增测试：

- `test_edge_lora_stage_overlap_trace_validator`
  - synthetic positive trace：stage-batch + overlap + hidden fraction 足够，应 pass；
  - synthetic negative trace：只有旧 `request_scope_batch_plan`，应 fail。
  - synthetic cross-request stage trace：默认应 fail；
  - `allow_cross_request_stage=true` 时只作为诊断用途放行。

### 阶段结论

现在下一次真实 serving 复跑不只要看 TTFT/TPOT 表，还必须先通过
`validate_stage_overlap_trace_20260706.py`：

```text
status=pass
provider_fallback=false
request_scope_stage_batch_overlap_future=true
execution in {stage_batch_worker, coalesced_proxy_provider}
request_scope_stage_batch_plan_request_ids contains exactly one request id
hidden fraction 达标
```

这个 gate 让后续结论更干净：只有真正走到 request-scope stage/coalesced async
overlap 的 trace，才能进入性能对比；旧 batch-plan 路径或 fallback-only 路径会被
自动挡掉。

## 补充实验：Accumulator 层 request-scope stage plan fail-closed

日期：2026-07-06

### 目标

上一轮 validator 已能挡住跨请求 stage/coalesced trace，但更好的边界应在 scheduler
构造阶段就 fail-closed：`EdgeLoRAReadyGroupAccumulator.flush_submit_stage()` 不应
构造 cross-request `EdgeLoRAStageBatchPlan`。

此前代码按 `(group_id, dependency_stage, unique_request_ids)` 分组。如果两个
runtime module 都覆盖同一组多个 request，理论上可能先构造一个
`unique_request_ids=("req_a", "req_b")` 的 stage plan，再依赖 routed provider
拒绝。这样虽然最终不会走 fused stage worker，但边界太靠后，不利于证明 scheduler
设计本身满足 request-scope 质量约束。

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- `flush_submit_stage()` 只有在 `len(request_ids) == 1` 时才把多个 batch plan 合成
  `EdgeLoRAStageBatchPlan`；
- 如果 `request_ids` 长度大于 1，即使多个 module 同 stage/group，也只保留为各自的
  `EdgeLoRABatchPlan`；
- 这样 stage/coalesced/fused provider 入口天然只接收单 request-scope plan；
- cross-request batching 若存在，只能停留在旧 same-layer `EdgeLoRABatchPlan`
  语义，不进入 multi-module activation stage fusion。

### 测试

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地 pytest 不可用：

```text
/Users/gaofz/Desktop/胡cunchen/Phd/LLM/vllm/.venv/bin/python: No module named pytest
```

5090：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'accumulator_does_not_create_cross_request_stage_plan or stage_batch_plan_does_not_group_cross_request_modules or stage_overlap_trace_validator' -q

结果：3 passed, 378 deselected, 16 warnings in 3.40s
```

新增测试：

- `test_edge_lora_accumulator_does_not_create_cross_request_stage_plan`
  - 构造 qkv/out 两个 module；
  - 两者都带 `request_ids=("req_a", "req_b")`；
  - 调用 `flush_submit_stage("attention_input")`；
  - 验证返回两个 `EdgeLoRABatchFuture`；
  - 验证没有任何 `EdgeLoRAStageBatchPlan`；
  - 验证两个 batch plan 仍各自标记 `is_cross_request=true`，但不会进入 multi-module
    stage/coalesced path。

### 阶段结论

现在 request-scope 约束有两层：

1. 构造阶段：
   - accumulator 不构造 cross-request stage plan。
2. 验证阶段：
   - validator 默认拒绝 `request_scope_stage_batch_plan_request_ids` 长度大于 1 的
     trace row。

这让后续 grouped/fused provider 的边界更明确：可以跨 module、跨 ready item 做
stage fusion，但必须限定在同一个 request scope 内；不能把多请求 activation
residual 混成 stage/coalesced/fused residual。

## 补充实验：Stage-batch worker real-weight / quality-safe gate

日期：2026-07-06

### 目标

在继续做 grouped/fused provider 之前，先把质量边界钉住：当前 CUDA
stage-batch worker 不能被误当成 full-module 质量安全路径。它可以作为协议、
overlap、persistent socket 和 serving pipeline 的性能 smoke，但质量结论必须要求
worker 明确证明每个 segment 都使用真实 LoRA 权重。

### 代码审查结论

`multiLora/experiments/remote_lora_block_persistent_cuda_server.cu` 中普通单
request worker 会通过 `--weight-a/--weight-b` 加载真实权重到 `buffers`。
但 stage-batch frame 走的是独立的 `stage_batch_buffers`：

```text
std::vector<Buffers> stage_batch_buffers;
...
run_stage_batch_cuda(stage_batch_buffers, handle, payload, &response)
```

这些 per-segment buffer 目前没有从 CLI 真实权重初始化。因此 stage-batch CUDA
路径虽然会执行 CUDA GEMM/encode，并返回合法的 segmented response，但 segment
权重是 synthetic fill，不是对应 qkv/o/gate/down 的真实 LoRA 权重。

### 代码改动

`remote_lora_block_persistent_cuda_server.cu`：

- 在 stage-batch response `worker_meta` 中显式报告：
  - `quality_safe=false`
  - `quality_safe_reason="stage_batch_worker_uses_synthetic_segment_weights"`
  - `segment_serial=true`
  - `real_weight_segments`
  - `synthetic_weight_segments`
  - `real_weight_mode="stage_batch_segments_unloaded"`
- 这样后续 trace 可以区分：
  - performance/protocol smoke；
  - quality-safe real-weight serving path。

`multiLora/experiments/validate_stage_overlap_trace_20260706.py`：

- 新增 `--require-quality-safe-worker`；
- 打开该 gate 时，validator 要求所有 stage execution row 的
  `stage_batch_response_worker_meta.quality_safe == true`；
- 同时要求 `real_weight_segments >= segment_count`；
- 当前 synthetic stage-batch worker 会被判定为 fail。

`tests/lora/test_layers.py`：

- 扩展 `test_edge_lora_stage_overlap_trace_validator`；
- 增加 quality-safe trace 通过用例；
- 增加 synthetic/unsafe worker trace 在 `require_quality_safe_worker=True` 下失败用例。

### 测试

本地：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py

结果：pass
```

5090：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py \
  -k 'stage_overlap_trace_validator' -q

结果：1 passed, 380 deselected, 16 warnings in 1.61s
```

5090 CUDA worker 编译：

```text
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_qualitymeta_20260706

结果：pass
```

### 阶段结论

现在 grouped/stage-batch provider 的质量边界更清楚：

1. 默认 overlap validator 仍可用于性能 smoke，验证 request-scope、overlap、
   fallback 和 cross-request 边界；
2. 用于质量结论时必须打开 `--require-quality-safe-worker`；
3. 当前 CUDA stage-batch worker 会在该 gate 下失败，因为它是 synthetic segment
   权重、segment-serial worker；
4. 下一步若要把 stage-batch 纳入最终 serving claim，需要实现 real-weight
   multi-segment worker：
   - 每个 segment 绑定真实 module 权重；
   - worker_meta 报告 `quality_safe=true`；
   - `real_weight_segments == segment_count`；
   - 再跑 quality-safe validator 和 copy/GSM8K/CSC 质量实验。

## 补充实现：Stage-batch real-weight manifest 接口

日期：2026-07-06

### 目标

上一节只把 synthetic stage-batch worker 从质量结论里挡掉；本节继续往
quality-safe stage-batch 前进一步：让 CUDA stage-batch worker 可以按 manifest
为每个 segment 加载真实 LoRA A/B 权重。

### 接口设计

沿用已有真实 LoRA 权重导出 manifest 格式。每个 entry 至少包含：

```text
layer, module, in_features, out_features, rank, scaling, a.file, b.file
```

新增 worker 参数：

```text
--stage-weight-manifest <manifest.json>
--stage-weight-dir <weight_dir>
```

没有传 `--stage-weight-manifest` 时，旧行为保持不变：stage-batch worker 仍是
synthetic segment 权重，只能用于 performance/protocol smoke。

传入 manifest 后，worker 会对每个 `edge_lora_stage_batch_v1` segment：

1. 从 `layer_name` 解析 layer index 和 module；
2. 在 manifest entries 中匹配 layer/module/in/out/rank；
3. 把对应 A/B 权重加载进该 segment 的 `Buffers`；
4. 如果任一 segment 找不到真实权重，直接抛错，避免 silent synthetic fallback；
5. response `worker_meta` 在所有 segment 都使用真实权重时报告：
   - `quality_safe=true`
   - `quality_safe_reason="all_stage_batch_segments_use_real_weights"`
   - `real_weight_mode="stage_batch_manifest"`
   - `real_weight_segments == segment_count`
   - `synthetic_weight_segments == 0`

### 代码改动

`remote_lora_block_persistent_cuda_server.cu`：

- `Buffers::load_real_weights()` 增加 `weight_key`，支持 per-segment 重复请求时
  复用已加载权重；
- 新增 `StageWeightEntry`；
- 新增轻量 manifest 解析函数 `load_stage_weight_manifest()`；
- 新增 `find_stage_weight_entry()`，按 stage-batch segment 的 `layer_name`、
  shape 和 rank 选择真实权重；
- `run_stage_batch_cuda()` 接收 `stage_weight_entries`；
- 有 manifest 时，segment 未匹配真实权重会 fail-closed；
- `worker_meta.quality_safe` 从固定 false 改成根据真实权重覆盖情况计算。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py

结果：pass
```

5090 CUDA 编译：

```text
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_manifest_20260706

结果：pass
```

### 当前边界

这一步只是把 real-weight stage-batch worker 的接口补上，并通过编译检查。还没有
完成真实 serving 质量实验，因此仍不能 claim stage-batch 已经 quality-safe。

下一步需要在 Jetson 上用真实 layer0 qkv/o/gate_up/down manifest 启动：

```text
remote_lora_block_persistent_cuda_server_stage_batch_manifest_20260706 \
  --host 0.0.0.0 \
  --port <port> \
  --stage-weight-manifest <manifest.json> \
  --stage-weight-dir <weight_dir>
```

然后用 5090 OpenAI/vLLM 路径复跑：

1. stage-batch provider trace；
2. `validate_stage_overlap_trace_20260706.py --require-quality-safe-worker`；
3. copy-quality smoke；
4. 后续再扩到 CSC/GSM8K。

## 阶段性真实 E2E 验证：减少 smoke，直接验证 OpenAI/vLLM 路径

日期：2026-07-06

### 目标

上一阶段已经有较多协议级 smoke，本阶段收敛到一个问题：在真实
OpenAI/vLLM serving 请求下，5090 云侧 base + Jetson 端侧 full-module LoRA
worker 是否真的能被请求触发，并把 residual 注入 vLLM LoRA hook。

### 环境与配置

- 云侧：5090 GPU3，vLLM OpenAI server，端口 `8021`；
- base：`Qwen3-0.6B`；
- adapter：`qwen3_0p6b_meow`，静态 `--lora-modules` 加载；
- Jetson full-module worker：
  - `9180`: `qkv_proj`，real weight，INT8 wire；
  - `9181`: `o_proj`，real weight，INT4 wire；
  - `9182`: `gate_up_proj`，real weight，INT8 wire；
  - `9183`: `down_proj`，real weight，FP16 wire；
- request 使用 `extra_body` 传入 layer0 四个 provider；
- 测试请求：4 requests，request rate 1.0，max tokens 8。

### 第一次问题

旧的 `8021` server 没有带 `--enable-lora`。结果是 `/v1/models` 可用，
benchmark 也能完成，但没有真正进入 LoRA layer hook，也没有 provider trace。

修正方式：

```text
--enable-lora
--max-loras 16
--max-lora-rank 64
--lora-modules qwen3_0p6b_meow=<Meow LoRA snapshot>
```

同时 benchmark 使用：

```text
--model-field adapter_name
--adapter-manifest qwen3_0p6b_single_meow_manifest_20260629.json
```

这样请求的 `model` 字段会命中静态加载的 LoRA adapter，而不是只打 base model。

### 真实 E2E 结果

artifact：

- `openai_8021_e2e_fullmodules_9180_req4_lora_enabled_20260706.json`
- `openai_edge_8021_e2e_fullmodules_9180_trace_20260706.jsonl`
- `openai_edge_8021_e2e_fullmodules_9180_debug_20260706.jsonl`

benchmark summary：

| 指标 | 数值 |
|---|---:|
| completed / failed | 4 / 0 |
| mean TTFT | 12084.53 ms |
| p95 TTFT | 12573.48 ms |
| mean TPOT | 696.36 ms |
| p95 TPOT | 714.90 ms |
| mean e2e | 16442.54 ms |
| p95 e2e | 17474.41 ms |
| throughput | 0.23 req/s |
| SLO attainment | 0.00 |

provider trace：

| Jetson port | module | calls | mean RTT | p95 RTT | mean compute | mean wire |
|---:|---|---:|---:|---:|---:|---:|
| 9180 | qkv_proj | 9 | 339.14 ms | 285.41 ms | 0.594 ms | 55.8 KB |
| 9181 | o_proj | 9 | 172.64 ms | 574.32 ms | 0.436 ms | 16.9 KB |
| 9182 | gate_up_proj | 9 | 514.52 ms | 1363.91 ms | 0.596 ms | 78.1 KB |
| 9183 | down_proj | 9 | 777.89 ms | 1954.35 ms | 0.399 ms | 89.2 KB |

debug trace 证据：

- `scheduler_metadata` 中请求有 routed providers，layer count 为 4；
- `lora_hook_metadata` 中 `has_metadata=true`、`has_provider=true`；
- `lora_hook_result` 中 `residual_applied=true`；
- provider type 为 `LayerRoutedEdgeLoRAResidualProvider`；
- provider trace 共 36 行，说明 4 个 module 在真实 OpenAI request 中被触发。

### 当前结论

这一步证明了真实 E2E 路径已经打通：

1. OpenAI request 能激活静态 LoRA adapter；
2. `extra_body` 能传到 scheduler metadata；
3. layer0 四个真实权重 Jetson provider 能被 vLLM LoRA hook 调用；
4. residual 确实被注入，而不是只跑 base 或只跑协议 smoke。

但当前性能不能作为最终 claim：

1. provider CUDA compute 只有约 `0.4-0.6 ms`，但 provider RTT 达到百毫秒到秒级；
2. 主要瓶颈不是 Jetson GEMM，而是远端调用路径、串行等待、响应传输或 worker
   调度；
3. benchmark summary 里的 `edge_residual_* = 0` 是统计脚本没有聚合真实
   provider trace/debug 字段，不代表 provider 没跑；
4. 当前没有 overlap meta，说明 request-scope full-module path 仍主要是同步等待，
   TTFT/TPOT 因此被 provider RTT 拉高。

### 下一步只保留必要任务

后续不要继续增加协议 smoke。下一阶段直接围绕真实 E2E 做三件事：

1. 修 benchmark 聚合：从 debug/provider trace 提取真实
   `edge_residual_ttft/tpot/overlap`，避免 summary 误导；
2. 优化 full-module request path：把四个 module 的 provider 调用做 request 内
   overlap 或 grouped/fused provider，避免逐层同步等待；
3. 复跑同场对比：`ours_edge_owned`、`all-cloud hot-cache`、
   `all-cloud cache-limited`，统一输出 TTFT、TPOT、e2e、throughput、SLO 和
   provider RTT。

## 补充：测量阶段 provider trace 聚合与 coordinator overlap 复跑

日期：2026-07-06

### 为什么补这一步

上一节真实 E2E 已经证明 provider 被调用，但 benchmark summary 仍显示
`edge_residual_* = 0`，容易误解为 edge provider 没跑。原因是 benchmark 只在
prewarm gate 里读取 provider trace，测量阶段没有聚合
`VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL`。

### 代码修正

`multi_adapter_request_rate_benchmark.py` 增加：

- `--provider-trace-jsonl`；
- 测量阶段开始前记录 trace offset；
- 测量结束后只读取本轮新增 provider trace；
- `provider_trace_summary` 写入结果 JSON；
- summary 顶层暴露 trace-derived 指标：
  - `provider_trace_events`
  - `provider_trace_mean_provider_roundtrip_ms`
  - `provider_trace_p95_provider_roundtrip_ms`
  - `provider_trace_overlap_future_events`
  - `provider_trace_mean_provider_hidden_fraction`
  - `provider_trace_fallback_events`

本地验证：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/multi_adapter_request_rate_benchmark.py

结果：pass
```

使用已有 E2E trace 验证聚合：

```text
rows=36
events=36
mean_provider_roundtrip_ms=451.05
provider_port_counts={'9180': 9, '9181': 9, '9182': 9, '9183': 9}
provider_trace_overlap_future_events=0
```

### 真实 E2E 验证：旧同步路径

在旧 `8021` server 上复跑 2 requests，仅验证 summary 聚合是否生效。

artifact：

- `openai_8021_e2e_fullmodules_9180_req2_trace_summary_20260706.json`

结果：

| 指标 | 数值 |
|---|---:|
| completed / failed | 2 / 0 |
| p95 TTFT | 3913.00 ms |
| p95 TPOT | 432.03 ms |
| p95 e2e | 5189.30 ms |
| provider trace events | 20 |
| mean provider RTT | 233.72 ms |
| p95 provider RTT | 988.89 ms |
| overlap future events | 0 |

结论：统计修正生效；旧 server 没开 request-scope overlap，所以 trace 中没有
overlap future。

### 真实 E2E 验证：开启 request-scope coordinator

新启动 `8022` server，额外开启：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=8
```

artifact：

- `openai_8022_e2e_fullmodules_9180_req2_overlap_20260706.json`
- `openai_edge_8022_overlap_fullmodules_9180_trace_20260706.jsonl`
- `openai_edge_8022_overlap_fullmodules_9180_debug_20260706.jsonl`

结果：

| 指标 | 数值 |
|---|---:|
| completed / failed | 2 / 0 |
| p95 TTFT | 7276.40 ms |
| p95 TPOT | 420.02 ms |
| p95 e2e | 8516.15 ms |
| provider trace events | 36 |
| mean provider RTT | 424.84 ms |
| p95 provider RTT | 1928.43 ms |
| overlap future events | 16 |
| mean provider hidden fraction | 0.0017 |

### 阶段结论

这次复跑说明 coordinator/overlap 机制确实被真实 E2E 激活：

- `provider_trace_overlap_future_events` 从 `0` 变成 `16`；
- provider trace 中出现 `provider_ready_ms/provider_wait_ms/hidden_ms`；
- 没有 fallback。

但当前 overlap 没有带来有效性能收益：

- hidden fraction 只有约 `0.17%`；
- TTFT 没降，反而从旧同步路径的 p95 `3913 ms` 变成 `7276 ms`；
- 原因是当前 stage flush 边界太近，provider submit 后很快就在同一依赖阶段
  等待，几乎没有足够的云侧计算可以覆盖 Jetson RTT。

因此，下一步优化重点不应只是“打开 coordinator”，而应做以下二选一或组合：

1. grouped/fused provider：减少四个 module 分别 RPC 的 RTT；
2. 更粗粒度 request 内调度：把 provider submit 提前，并把 wait 推迟到真正依赖
   residual 的边界；
3. 保持 request-scope 质量约束：不能跨请求复用 activation residual，不能把
   stale/global cache 当作质量结论。

## 补充：grouped/fused provider 的质量边界

日期：2026-07-06

### 问题

上一轮 E2E 已经说明单纯打开 request-scope coordinator 不能有效隐藏 RTT。自然的
下一步是 grouped/fused provider，但这里有一个容易误做的点：不能把 layer0 的
`qkv/o/gate_up/down` 四个 module 直接当成一个可任意合并的 stage-batch frame。

### 当前 full-module 的真实依赖关系

Qwen3 layer0 runtime module 的 dependency stage 是：

| module | dependency stage | 说明 |
|---|---|---|
| qkv_proj | attention_input | attention 前，输入是 layer hidden states |
| o_proj | attention_output | attention 后，输入是 attn output |
| gate_up_proj | mlp_input | MLP 前，输入是 post-attn hidden states |
| down_proj | mlp_output | MLP 激活后，输入是 gated activation |

这四个 module 的 activation 来源不同，不能共享同一个 activation，也不能把它们
提前成一个跨依赖 stage 的 fused request。否则即使协议上能跑，质量语义也是错的。

### 代码约束与诊断

为避免后续实验误读，本轮增加了 provider group 诊断字段：

- `dependency_stage_count`
- `stage_batch_safe`
- `edge_lora_provider_group_dependency_stages`
- `edge_lora_provider_group_dependency_stage_count`
- `edge_lora_provider_group_stage_batch_safe`

materializer 规则：

- 只有 group 内所有 module 都属于同一个 dependency stage 时，
  `stage_batch_safe=true`；
- layer0 full modules 因为跨 `attention_input/attention_output/mlp_input/mlp_output`
  四个 stage，所以 `stage_batch_safe=false`；
- validator 默认把跨 dependency stage 的 stage-batch 视为不安全，除非显式
  `--allow-cross-dependency-stage-batch`。

### 验证

本地编译：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_metadata.py \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/layers/base_linear.py \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  multiLora/experiments/multi_adapter_request_rate_benchmark.py

结果：pass
```

5090 focused pytest：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k "materializer_adds_provider_group_metadata or \
      materializer_adds_stage_batch_provider_group_transport or \
      materializer_marks_single_stage_group_stage_batch_safe or \
      stage_overlap_trace_validator"

结果：4 passed, 378 deselected
```

### 阶段结论

下一步 grouped/fused provider 不能以“跨 qkv/o/gate_up/down 四个依赖阶段合成一个
frame”为目标。更合理的优化路线是：

1. 对同一 dependency stage 内的 module 做 stage-batch 或 coalesced frame；
2. 对 full-module path，减少每个 stage 内的 RPC/encode/decode 开销；
3. 让 request 内 overlap 的 submit 更早、wait 更晚，但 wait 不能越过 residual
   真正被后续算子消费的边界；
4. 如果要做跨 dependency stage 的 worker，需要它在 worker 内按真实模型依赖顺序
   消费每个 stage 的真实 activation，而不是把多个 stage 当作独立同输入 segment。

## 补充：真实 E2E provider trace 验证门

日期：2026-07-06

### 为什么需要新的验证门

现在有两类 trace：

1. 普通 provider trace：证明 OpenAI/vLLM 请求确实触发了 Jetson provider；
2. stage-batch/coalesced trace：证明 grouped/fused provider 以 request-scope safe 的
   方式执行。

之前只有 `validate_stage_overlap_trace_20260706.py`，它适合验证第二类，但不适合
判断普通 E2E provider trace。比如 `8022` 的 coordinator overlap trace 有
`overlap_future_events`，但没有 stage-batch row；旧 validator 会直接 fail，无法
区分“provider 没跑”和“provider 跑了但不是 stage-batch”。

### 新增脚本

新增：

```text
multiLora/experiments/validate_e2e_provider_trace_20260706.py
```

它用于验证真实 E2E provider trace，分三层：

1. provider real path gate：
   - trace 非空；
   - provider rows 数量满足阈值；
   - 无 fallback；
   - request-scope safe；
2. overlap present gate：
   - 使用 `--require-overlap`；
   - 要求存在 request-scope future / grouped future / stage-batch overlap event；
3. effective overlap / fused claim gate：
   - 使用 `--require-effective-overlap`；
   - 要求 hidden fraction 达到阈值；
   - 使用 `--require-fused` 时要求存在 fused stage/coalesced rows。

### 用已有 E2E artifact 回放

8021 同步路径：

```text
.venv/bin/python multiLora/experiments/validate_e2e_provider_trace_20260706.py \
  --trace multiLora/experiments/openai_edge_8021_e2e_fullmodules_9180_trace_20260706.jsonl

结果：pass
provider_rows=36
overlap_rows=0
mean_roundtrip_ms=451.05
p95_roundtrip_ms=2053.33
```

含义：8021 能证明 provider 真实跑过，但不能 claim overlap。

8022 coordinator overlap：

```text
.venv/bin/python multiLora/experiments/validate_e2e_provider_trace_20260706.py \
  --trace multiLora/experiments/openai_edge_8022_overlap_fullmodules_9180_trace_20260706.jsonl \
  --require-overlap

结果：pass
provider_rows=36
overlap_rows=16
mean_hidden_fraction=0.0017
```

含义：8022 能证明 request-scope future/overlap 路径被激活。

8022 effective overlap：

```text
.venv/bin/python multiLora/experiments/validate_e2e_provider_trace_20260706.py \
  --trace multiLora/experiments/openai_edge_8022_overlap_fullmodules_9180_trace_20260706.jsonl \
  --require-overlap \
  --require-effective-overlap

结果：fail
原因：overlap_effective=false
min_hidden_fraction=0.0003
mean_hidden_fraction=0.0017
```

含义：当前 coordinator overlap 只是“路径被激活”，还不能作为 TTFT 优化成功的
证据。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  multiLora/experiments/validate_e2e_provider_trace_20260706.py \
  multiLora/experiments/validate_stage_overlap_trace_20260706.py \
  tests/lora/test_layers.py

结果：pass
```

5090：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k "e2e_provider_trace_validator or stage_overlap_trace_validator"

结果：2 passed, 381 deselected
```

### 后续实验门槛

之后每次真实 E2E 至少需要同时给出：

1. benchmark JSON；
2. provider trace；
3. `validate_e2e_provider_trace_20260706.py` 结果；
4. 如果 claim grouped/fused/stage-batch，还需要
   `validate_stage_overlap_trace_20260706.py`；
5. 如果 claim 性能优化成功，必须通过 `--require-effective-overlap` 或给出
   fused provider 的 p95 RTT 显著下降证据。

## 补充：减少 smoke 后的阶段性 E2E 收束

日期：2026-07-06

### 本轮目标

本轮不再继续做局部 smoke，而是尽快回到真实 OpenAI/vLLM -> Jetson provider
端到端路径。重点验证两件事：

1. full-module layer0 policy 在质量语义上不能继续用一个跨依赖阶段的
   `layer0_full` group 冒充 grouped/fused；
2. 改成 dependency-stage-aware group 后，真实请求仍然能触发 Jetson provider。

### 代码与实验配置修正

新增 `edge_lora_split_provider_groups_by_stage`：

- qkv -> `attention_input`
- o -> `attention_output`
- gate_up -> `mlp_input`
- down -> `mlp_output`

打开该开关后，原来的 `layer0_full` 会被拆成：

- `layer0_full__attention_input`
- `layer0_full__attention_output`
- `layer0_full__mlp_input`
- `layer0_full__mlp_output`

每个子 group 都只有一个 dependency stage，因此 `stage_batch_safe=True`。

同时更新 `write_openai_edge_lora_extra_body.py`：

- 显式支持 `--split-provider-groups-by-stage`；
- 当使用 coalesced/stage-batch transport 时自动打开 stage-aware split，避免再次生成
  跨 qkv/o/gate_up/down 的 unsafe grouped 配置。

另外修了一个真实 E2E blocker：

- `VLLM_EDGE_LORA_DEBUG_JSONL` 的文件写入会被 TorchDynamo 捕获；
- Dynamo 不允许在 fullgraph 中 trace `open(...)`；
- 因此 `trace_edge_lora_debug_event(...)` 在 `torch.compiler.is_compiling()` 时直接
  跳过 debug 写入。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_metadata.py \
  multiLora/experiments/write_openai_edge_lora_extra_body.py \
  tests/lora/test_layers.py

结果：pass
```

本地 pytest 未跑，因为本地 `.venv` 没有安装 pytest。

5090 focused tests：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k "materializer_adds_provider_group_metadata or \
      materializer_adds_stage_batch_provider_group_transport or \
      materializer_marks_single_stage_group_stage_batch_safe or \
      materializer_splits_provider_group_by_dependency_stage"

结果：4 passed, 380 deselected
```

补充验证：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k "materializer_splits_provider_group_by_dependency_stage or \
      materializer_marks_single_stage_group_stage_batch_safe"

结果：2 passed, 382 deselected
```

### 真实 E2E 过程中遇到的问题

第一轮 8023 启动失败：

- 带 debug trace 启动时，EngineCore 初始化阶段被 TorchDynamo 捕获到
  `trace_edge_lora_debug_event -> open(...)`；
- 结论：debug 文件写入不能进入 compile capture 路径；
- 修正：compile 捕获中跳过 debug 写入。

第二轮 8023 启动失败：

- GPU3 上 warmup sampling 触发 FlashInfer sampler；
- 报错：`FlashInfer requires GPUs with sm75 or higher`；
- 修正：启动时设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。

第三轮非 eager 8023：

- 请求能完成，LoRA model 字段也命中 `qwen3_0p6b_meow`；
- 但 `provider_trace_rows=0`；
- 这说明该启动口径下不能证明真实 provider path，不能作为本轮成功结果。

第四轮 eager 8023：

- 启动加入 `--enforce-eager`，同时保留
  `VLLM_USE_FLASHINFER_SAMPLER=0`；
- 单请求 debug trace 证明 scheduler metadata、LoRA hook、Jetson provider 都被触发；
- 随后运行 2-request benchmark，作为本轮阶段性 E2E 节点。

### 阶段性 E2E 结果

artifact：

- `openai_edge_lora_extra_body_layer0_stage_split_9180_20260706.json`
- `openai_8023_e2e_stage_split_9180_eager_req2_20260706.json`
- `openai_edge_8023_stage_split_9180_trace_20260706.jsonl`
- `openai_8023_e2e_stage_split_9180_eager_req2_validate_20260706.json`

benchmark summary：

| 指标 | 数值 |
|---|---:|
| completed / failed | 2 / 0 |
| p95 TTFT | 5691.16 ms |
| p95 TPOT | 467.26 ms |
| p95 e2e | 8938.77 ms |
| provider trace rows | 36 |
| provider fallback rows | 0 |
| provider ports | 9180, 9181, 9182, 9183 |
| mean provider RTT | 214.20 ms |
| p95 provider RTT | 951.31 ms |
| max provider RTT | 1244.84 ms |

provider trace 分布：

| 项 | 结果 |
|---|---|
| qkv / 9180 | 9 rows |
| o / 9181 | 9 rows |
| gate_up / 9182 | 9 rows |
| down / 9183 | 9 rows |

`validate_e2e_provider_trace_20260706.py`：

```text
status: pass
provider_rows: 36
fallback_rows: 0
unsafe_scope_rows: 0
provider_ports: 4
modules: 4
```

### 当前结论

本阶段已经证明：

1. 真实 OpenAI/vLLM 请求可以在 stage-aware split policy 下触发 Jetson provider；
2. qkv/o/gate_up/down 四个 module 都真实走到了对应 Jetson 端口；
3. request-scope cache key 生效，没有跨请求 global activation residual 复用；
4. full-module path 的质量语义边界已经更清楚：跨 dependency stage 的
   stage-batch/fused 仍不能 claim safe。

本阶段还不能证明：

1. 性能优化成功；
2. grouped/fused provider 成功；
3. overlap 有效隐藏 provider RTT；
4. non-eager/compiled serving 下的 stage-aware policy 稳定触发 provider。

### 下一步任务

优先级 1：修 non-eager provider trace 为 0 的问题。

- 对比 eager 和 non-eager 的 debug/scheduler metadata；
- 确认是 compile/cudagraph 跳过 hook、metadata 没进入 mapping，还是 trace 元数据遗漏；
- 修到 non-eager 下也能看到 provider rows。

优先级 2：把 group/stage 元数据写入普通 provider trace。

- 当前 debug trace 中能看到 `edge_lora_provider_group_*`；
- 但普通 provider trace 中没有这些字段；
- 后续 validator 和论文表格应该依赖 provider trace，而不是 debug trace。

优先级 3：真正做 grouped/fused provider。

- 只对同一 dependency stage 内做 grouped/fused；
- full-module path 需要按真实依赖顺序消费真实 activation；
- 完成后必须同时通过：
  - `validate_e2e_provider_trace_20260706.py`
  - `validate_stage_overlap_trace_20260706.py`
  - `--require-effective-overlap` 或显著 p95 RTT 降低证据。

## 补充：修复 non-eager/compiled serving 下 provider trace 为 0

日期：2026-07-06

### 问题复盘

上一节中第三轮 non-eager 8023 的结果是：

- 请求成功；
- LoRA model 字段命中 `qwen3_0p6b_meow`；
- 但是 `provider_trace_rows=0`。

这不是 Jetson provider 端口问题，也不是 extra-body 没带 policy。根因更接近
compiled graph 语义：

- edge LoRA provider hook 是请求态 Python/socket 副作用；
- 编译/预热阶段没有 request-scope edge metadata；
- 如果后续继续走 compiled model，provider hook 可能被“无 metadata 的 no-op 分支”
  固化掉；
- 原先 `edge_lora_requires_eager_cudagraph(...)` 只影响 cudagraph eager 选择，
  没有同步设置 `ForwardContext.skip_compiled=True`。

### 修正

把 edge LoRA metadata 的 eager 要求同时用于：

1. cudagraph eager/force_eager；
2. compiled model bypass，也就是 `skip_compiled=True`。

涉及两个 runner：

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu_model_runner.py`

含义：只要当前 batch 有 edge LoRA execution metadata，就不走已经编译好的
model call，而是走 eager forward，让 Python provider hook 在每个 request-scope
step 真正执行。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/v1/worker/gpu/model_runner.py \
  vllm/v1/worker/gpu_model_runner.py \
  vllm/v1/worker/gpu/lora_utils.py

结果：pass
```

5090 focused test：

```text
.venv/bin/python -m py_compile \
  vllm/v1/worker/gpu/model_runner.py \
  vllm/v1/worker/gpu_model_runner.py

.venv/bin/python -m pytest tests/v1/worker/test_gpu_model_runner.py -q \
  -k "edge_lora_metadata_requires_eager_cudagraph or \
      lora_state_forwards_edge_lora_metadata"

结果：1 passed, 38 deselected
```

### non-eager 8024 E2E 结果

启动口径：

- 端口：`8024`
- 不加 `--enforce-eager`
- 保留 `VLLM_USE_FLASHINFER_SAMPLER=0`，这是 GPU3 的 sm75 限制所需；
- 同样使用 stage-aware split extra-body；
- Jetson provider：`9180/9181/9182/9183`。

单请求验证：

- status 200；
- provider trace 8 rows；
- qkv/o/gate_up/down 均触发。

2-request benchmark artifact：

- `openai_8024_e2e_stage_split_9180_compiled_req2_20260706.json`
- `openai_edge_8024_stage_split_9180_trace_20260706.jsonl`
- `openai_8024_e2e_stage_split_9180_compiled_req2_validate_20260706.json`

benchmark summary：

| 指标 | 数值 |
|---|---:|
| completed / failed | 2 / 0 |
| p95 TTFT | 5509.52 ms |
| p95 TPOT | 478.10 ms |
| p95 e2e | 8832.40 ms |
| provider trace rows | 36 |
| provider fallback rows | 0 |
| provider ports | 9180, 9181, 9182, 9183 |
| mean provider RTT | 195.23 ms |
| p95 provider RTT | 967.16 ms |
| max provider RTT | 1434.03 ms |

`validate_e2e_provider_trace_20260706.py`：

```text
status: pass
provider_rows: 36
fallback_rows: 0
unsafe_scope_rows: 0
provider_ports: 4
modules: 4
```

### 更新后的结论

现在可以把“non-eager/compiled serving 下 provider trace 为 0”从 blocker 中移除。
当前真实 serving 口径已经能证明：

1. OpenAI/vLLM non-eager 服务可触发 Jetson provider；
2. request-scope edge metadata 会绕过 compiled model call，避免 provider hook 被
   warmup graph 消掉；
3. provider trace gate 通过。

仍然不能 claim：

1. grouped/fused provider 已完成；
2. request 内 overlap 已有效隐藏 RTT；
3. stage-batch/coalesced worker 已通过质量安全验证。

下一步最高优先级变为：

1. 把 `edge_lora_provider_group_*` 元数据写入普通 provider trace；
2. 做同一 dependency stage 内的 grouped/fused provider；
3. 复跑 `validate_stage_overlap_trace_20260706.py` 和
   `validate_e2e_provider_trace_20260706.py --require-effective-overlap`。

## 补充：普通 provider trace 已写入 group/stage 元数据

### 目标

上一阶段已经能在 non-eager/compiled serving 下触发 Jetson provider，但普通
provider trace 仍然缺少 `edge_lora_provider_group_*` 字段。这会导致后续无法
从真实 trace 判断一次 provider 调用到底属于哪个 group、哪个 dependency
stage，也无法可靠验证 grouped/fused 是否只发生在同一 stage 内。

### 改动

代码改动：

- `vllm/lora/edge_lora_provider.py`
  - 在 `EdgeLoRAResidualFuture` 中记录 `trace_meta_overlay`；
  - 在 `EdgeLoRAResidualProvider` 中加入 thread-local trace overlay；
  - `_trace_provider_meta()` 写普通 provider trace 时合并 overlay；
  - `submit_request_scope_residual()` 把 overlay 传入后台 future；
  - `finish_request_scope_residual()` 的 finish-time trace 也合并同一份 overlay；
  - `LayerRoutedEdgeLoRAResidualProvider` 在调用 child provider 前，根据
    `group_by_layer/provider_groups` 生成 group/stage overlay。

测试改动：

- `tests/lora/test_layers.py`
  - `test_layer_routed_child_provider_trace_includes_group_meta`
  - `test_layer_routed_request_scope_trace_includes_group_meta`

这两个测试分别覆盖同步 provider trace 和 request-scope overlap future 的
trace。重点验证：正常 provider trace 行本身带有 group id、dependency stage
和 `stage_batch_safe`，而不是只在 routed summary 行里出现。

### 验证

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

结果：pass
```

本地没有安装 pytest：

```text
.venv/bin/python: No module named pytest
```

5090 远端：

```text
cd /home/hucc/vllm
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k "child_provider_trace_includes_group_meta or \
      request_scope_trace_includes_group_meta or \
      layer_routed_grouped_future_traces_summary"

结果：3 passed, 383 deselected
```

### 真实 E2E smoke

重启 8024 non-eager serving，保留：

- GPU3；
- `VLLM_USE_FLASHINFER_SAMPLER=0`；
- Qwen3-0.6B base；
- Meow LoRA；
- stage-split extra-body；
- Jetson provider `9180/9181/9182/9183`。

artifact：

- `openai_8024_e2e_stage_split_9180_groupmeta_req1_20260706.json`
- `openai_edge_8024_stage_split_9180_trace_groupmeta_20260706.jsonl`
- `openai_8024_e2e_stage_split_9180_groupmeta_req1_validate_20260706.json`

benchmark summary：

| 指标 | 数值 |
|---|---:|
| completed / failed | 1 / 0 |
| TTFT | 3001.89 ms |
| TPOT | 389.64 ms |
| e2e | 5339.74 ms |
| provider trace rows | 32 |
| provider fallback rows | 0 |
| mean provider RTT | 89.81 ms |
| p95 provider RTT | 259.97 ms |
| max provider RTT | 591.61 ms |

这次单请求 smoke 只用于验证 trace 字段，不作为最终性能结论。

真实 trace 汇总：

```text
rows: 32
group_ids:
  layer0_full__attention_input: 8
  layer0_full__attention_output: 8
  layer0_full__mlp_input: 8
  layer0_full__mlp_output: 8
stage_safe:
  True: 32
stages:
  attention_input: 8
  attention_output: 8
  mlp_input: 8
  mlp_output: 8
missing_group_rows: 0
ports:
  9180: 8
  9181: 8
  9182: 8
  9183: 8
```

`validate_e2e_provider_trace_20260706.py`：

```text
status: pass
provider_rows: 32
fallback_rows: 0
unsafe_scope_rows: 0
provider_ports: 4
modules: 4
```

注意：这次 validator 没有打开 `--require-effective-overlap` 或
`--require-fused`，所以不能 claim overlap/fused 已完成。当前完成的是
“真实 trace 具备 stage-safe grouped/fused 验证所需字段”。

### 当前结论

已经完成：

1. non-eager/compiled serving 可以触发真实 Jetson provider；
2. 普通 provider trace 已带有 group/stage 元数据；
3. stage-split group 在真实 trace 中分布正确；
4. 没有 fallback，没有跨 request-scope 的 unsafe 行。

仍未完成：

1. 真正的同一 dependency stage 内 grouped/fused provider；
2. request 内 overlap 的有效 RTT 隐藏；
3. 带 `--require-effective-overlap` / `--require-fused` 的最终验证；
4. grouped/fused 后与 all-cloud hot-cache、all-cloud cache-limited 的同场对比。

## 补充：stage-batch provider 通道打通，但 effective overlap 未达标

### 目标

在上一阶段普通 provider trace 已经带有 group/stage 元数据之后，本阶段继续验证
真正的 grouped/fused provider 路径：

1. 同一 request-scope 内按 dependency stage flush；
2. 不跨 request 缓存 activation residual；
3. provider trace 中出现 `stage_batch_worker` / fused rows；
4. worker 使用真实 LoRA 权重，质量安全；
5. 后续再把 provider RTT 通过 request 内 overlap 隐藏掉。

### 发现的问题

第一次用 stage-batch 配置跑真实 OpenAI serving 时，仍然没有
`stage_batch_events`。

原因分成三层：

1. 之前使用的
   `openai_edge_lora_extra_body_layer0_stage_split_9180_20260706.json`
   只有普通模块 worker `9180/9181/9182/9183`，没有
   `edge_lora_stage_batch_port`；
2. 本地已有的
   `openai_edge_lora_extra_body_layer0_stage_batch_20260706.json`
   使用的是旧端口 `9210/9211/9212/9213 + 9790`，与当前 Jetson
   worker `9180/9181/9182/9183` 不匹配；
3. `EdgeLoRAReadyGroupAccumulator.flush_submit_stage()` 旧逻辑只有在同一
   dependency stage 下有多个 `EdgeLoRABatchPlan` 时才生成
   `EdgeLoRAStageBatchPlan`。但 Qwen3-0.6B 的 layer0 stage-split 后，
   `attention_input/attention_output/mlp_input/mlp_output` 每个 stage 只有一个
   merged module，所以永远退回普通 grouped child future。

此外，第一次启动 8024 时漏开了：

```text
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
```

因此 `force_batch_plan=False`，scheduler 也会优先走 grouped future。

### 代码/配置改动

新增 stage-batch extra-body：

```text
multiLora/experiments/openai_edge_lora_extra_body_layer0_stage_batch_9180_20260707.json
```

端口口径：

- qkv: `9180`
- o: `9181`
- gate_up: `9182`
- down: `9183`
- stage-batch proxy: `9220`

修复 `remote_lora_stage_batch_proxy_worker.py`：

1. 探活连接断开时只关闭当前连接，不让 proxy 进程退出；
2. response `worker_meta` 增加质量安全标记：

```text
quality_safe=true
quality_safe_reason=all_stage_batch_segments_forward_to_real_workers
real_weight_segments=<segment_count>
```

修复 `vllm/lora/edge_lora_provider.py`：

1. `flush_submit_stage()` 对单 segment stage 也允许生成
   `EdgeLoRAStageBatchPlan`，但只在以下条件同时满足时启用：
   - group 显式 `stage_batch_safe=true`；
   - group 配置了 `stage_batch_port` 或 `coalesced_port`；
   - request id 仍然只有一个；
2. stage-batch 成功/失败/已有 residual 分支都补
   `edge_lora_provider_group_*` 元数据，保证 validator 能识别 stage-safety。

新增测试：

```text
test_edge_lora_single_segment_stage_batch_uses_stage_batch_worker
```

### 单元测试

本地：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  multiLora/experiments/remote_lora_stage_batch_proxy_worker.py

结果：pass
```

本地 pytest 仍不可用：

```text
.venv/bin/python: No module named pytest
```

5090：

```text
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k 'single_segment_stage_batch_uses_stage_batch_worker or \
      stage_batch_plan_uses_stage_batch_worker or \
      stage_batch_worker_submit_overlaps_until_finish'

结果：3 passed, 384 deselected
```

### 真实 E2E 配置

Jetson：

- 普通 CUDA module worker：`9180/9181/9182/9183`
- stage-batch proxy：`9220`
- proxy backend：`python_stage_batch_proxy_to_cuda_workers`
- proxy 转发到真实 CUDA worker，不使用 synthetic weights。

5090 8024 启动关键环境变量：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=4
```

### 真实 E2E 结果

artifact：

- `openai_8024_e2e_stagebatch_bp_9220_req1_20260707.json`
- `openai_edge_8024_stagebatch_bp_9220_trace_20260707.jsonl`
- `openai_8024_e2e_stagebatch_bp_9220_quality_req1_20260707.json`
- `openai_edge_8024_stagebatch_bp_9220_trace_quality_filtered_20260707.jsonl`
- `openai_8024_stagebatch_bp_9220_quality_stage_validate_20260707.json`
- `openai_8024_stagebatch_bp_9220_quality_e2e_validate_20260707.json`

第一次 stage-batch req1：

| 指标 | 数值 |
|---|---:|
| completed / failed | 1 / 0 |
| provider trace rows | 32 |
| stage_batch_events | 32 |
| fused rows | 32 |
| overlap rows | 32 |
| fallback rows | 0 |
| mean provider RTT | 110.51 ms |
| p95 provider RTT | 419.35 ms |
| mean hidden fraction | 0.0237 |

更新 proxy `quality_safe` 后，过滤出新的 quality request trace：

```text
rows: 32
stage_batch_worker rows: 32
quality_safe: True x 32
real_weight_segments: 1 x 32
fallback: 0
hidden_fraction mean: 0.0088
```

stage validator：

```text
status: fail
has_stage_rows: true
has_expected_execution: true
overlap_coverage: true
no_fallback: true
request_scope_only: true
quality_safe_worker: true
dependency_stage_safe: true
hidden_fraction: false
mean_hidden_fraction: 0.0088
p95_provider_wait_ms: 61.72 ms
```

E2E provider validator：

```text
status: fail
provider_exercised: true
no_fallback: true
request_scope_safe: true
overlap_present: true
fused_present: true
overlap_effective: false
mean_hidden_fraction: 0.0088
p95_wait_ms: 61.72 ms
```

### 当前结论

已经完成：

1. stage-batch worker 通道在真实 OpenAI/vLLM serving 中被触发；
2. 真实 trace 中出现 `request_scope_stage_batch_plan_execution=stage_batch_worker`；
3. 32/32 行是 fused/stage-batch rows；
4. 32/32 行是 request-scope overlap future rows；
5. 不跨 request，不跨 dependency stage；
6. 没有 fallback；
7. worker_meta 已证明走真实 CUDA worker 权重，quality-safe gate 通过。

仍未完成：

1. effective overlap 未达标：
   - validator 要求 hidden fraction >= 0.5；
   - 当前 mean hidden fraction 只有约 0.009；
2. provider wait 仍接近 provider ready，说明 stage flush 后几乎立即等待；
3. 当前 stage-split 后每个 stage 只有一个 segment，因此 stage-batch worker 是
   “single external frame / request-scope fused path”验证，不是多 module 同 stage
   的聚合收益；
4. 性能数值仍不能 claim 优于 hot-cache cloud。

下一步应该聚焦：

1. 调整 request 内 flush/wait 位置，让 stage-batch submit 更早发生，消费点更晚等待；
2. 在 Qwen3 的 attention/MLP 边界中检查是否仍存在“submit 后立即 finish”的路径；
3. 让 validator `--require-effective-overlap` 通过；
4. 通过 2/4/8 request 小压力复测 hidden fraction、TTFT、TPOT、e2e；
5. 再与 all-cloud hot-cache / cache-limited 做同场对比。

## 2026-07-07 补充：pre-base submit 与 enqueue-submit 验证

### 目标

上一轮已经证明 stage-batch/fused provider 通路可以在真实 serving 中触发，
但 `hidden_fraction` 很低。进一步检查后发现，旧路径虽然有 request-scope
future，但 submit 发生在 base linear 之后，且 coordinator 只提前入队，真正
向 Jetson stage-batch worker 发请求仍在 `flush_stage` 时发生。

本轮目标是验证两件事：

1. LoRA residual 请求是否可以在 base GEMM 之前提交；
2. coordinator 是否可以在 enqueue 时就真正发送远端请求，而不是等 stage flush。

### 代码改动

本轮新增两个实验开关：

```text
VLLM_EDGE_LORA_PRE_BASE_SUBMIT=1
VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE=1
```

主要实现：

1. `vllm/lora/layers/base_linear.py`
   - 新增 `maybe_submit_edge_lora_remote_residual_pre_base()`；
   - 用 `x + output_size` 构造 `output_template`，在 base linear 之前提交；
   - 新增 `maybe_bind_edge_lora_remote_residual_output()`，在真实 output 生成后
     将 coordinated future 重新绑定到真实 output，保证 stage flush 时 residual
     加到真实 tensor 上，而不是加到 template 上。

2. `vllm/lora/layers/column_parallel_linear.py`
   - 在 column/merged column 显式 LoRA 路径中接入 pre-base submit。

3. `vllm/lora/layers/row_parallel_linear.py`
   - 在 row sharded LoRA 路径中接入 pre-base submit。

4. `vllm/lora/edge_lora_provider.py`
   - 新增 `VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE`；
   - `EdgeLoRARequestScopeCoordinator.enqueue_ready()` 可以在 enqueue 后立即
     flush 当前 batch key，并提交 stage-batch worker future；
   - `flush_stage()` 优先 finish 已经提交的 future，只在没有提前提交时才走旧的
     flush-submit 路径。

### 单测

在 5090 上运行：

```bash
.venv/bin/python -m pytest tests/lora/test_layers.py -q -k \
'pre_base_submit_can_send_on_enqueue or \
pre_base_submit_rebinds_stage_flush_output or \
hook_waits_for_model_stage_flush or \
single_segment_stage_batch_uses_stage_batch_worker or \
stage_batch_plan_uses_stage_batch_worker or \
stage_batch_worker_submit_overlaps_until_finish'
```

结果：

```text
6 passed, 383 deselected
```

新增测试覆盖：

1. pre-base submit 可以先用 output template 创建 future；
2. 真实 output 生成后可以重新绑定；
3. `flush_edge_lora_request_scope_stage()` 会把 residual 加到真实 output；
4. `VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE=1` 时，enqueue 阶段已经触发远端调用。

### 真实 E2E 复跑

5090 8024 重新启动关键环境变量：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_PRE_BASE_SUBMIT=1
VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=4
```

Jetson：

```text
9180/9181/9182/9183: open
9220 stage-batch proxy: open
```

artifact：

- `openai_8024_e2e_prebase_submit_stagebatch_bp_9220_req1_20260707.json`
- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_trace_20260707.jsonl`
- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_stage_validation_20260707.json`
- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_e2e_validation_20260707.json`

结果：

| 指标 | 数值 |
|---|---:|
| completed / failed | 1 / 0 |
| TTFT | 2619.14 ms |
| TPOT | 416.85 ms |
| e2e | 5120.26 ms |
| provider trace rows | 32 |
| stage-batch rows | 32 |
| fused rows | 32 |
| fallback rows | 0 |
| mean provider RTT | 84.97 ms |
| p95 provider RTT | 171.77 ms |
| max provider RTT | 650.16 ms |
| mean hidden fraction | 0.0427 |
| p95 provider wait | 198.10 ms |

validator：

```text
stage validator: fail
has_stage_rows: true
has_expected_execution: true
overlap_coverage: true
no_fallback: true
request_scope_only: true
quality_safe_worker: true
dependency_stage_safe: true
hidden_fraction: false
mean_hidden_fraction: 0.0427

e2e validator: fail
provider_exercised: true
no_fallback: true
request_scope_safe: true
overlap_present: true
fused_present: true
overlap_effective: false
```

### 关键诊断

这次已经证明“提前提交”机制本身生效，但还没有把 TTFT 降下来。trace 显示：

1. Jetson CUDA worker 本地计算很快：
   - `local_worker_roundtrip_sum_ms` 基本为 `0.5-1.0 ms`；
   - worker backend 为 `cuda_real_weight_fused_xa_cublas_b`。

2. 5090 侧看到的 provider RTT 有明显地板：
   - decode 阶段多数小 payload 约 `59 ms`；
   - prefill 首 token 较大 payload 更高；
   - 首 token `down_proj` 出现 `650.16 ms`。

3. 因此当前瓶颈不是 Jetson GEMM，也不是是否用了 CUDA fused worker，而是：
   - 每个 dependency stage 都要一次 5090 -> Jetson -> 5090 roundtrip；
   - stage 消费点很近，即使提前 submit，也只能隐藏几十 ms；
   - 首 token payload 大，`down_proj` 的 activation payload 最大，远程往返被放大。

按 trace 展开，首 token几项为：

| layer | request payload | response payload | provider RTT | worker local |
|---|---:|---:|---:|---:|
| qkv_proj | 18.1 KiB | 70.1 KiB | 235.51 ms | 1.01 ms |
| o_proj | 18.1 KiB | 10.6 KiB | 60.19 ms | 0.65 ms |
| gate_up_proj | 18.1 KiB | 104.1 KiB | 119.62 ms | 0.98 ms |
| down_proj | 103.1 KiB | 36.1 KiB | 650.16 ms | 0.65 ms |

### 当前结论

好的结论：

1. request-scope 质量约束仍成立；
2. stage-batch worker 真实触发；
3. fallback 为 0；
4. worker 端使用真实权重和 CUDA fused 路径；
5. pre-base submit 和 enqueue-submit 两个机制已经有单测证明。

坏的结论：

1. effective overlap 仍未达标；
2. TTFT 没有改善，反而仍处于秒级；
3. 当前 external residual 是“每层/每阶段一次远程往返”，RTT 地板会吞掉收益；
4. 继续只优化 Jetson worker kernel 或做更多 smoke，不能解决主瓶颈。

### 下一步收敛方向

后续不应该继续扩大 smoke，而应该直接减少远程 roundtrip 数：

1. 优先做 request 内更粗粒度 coalescing：
   - 不再 qkv/o/gate_up/down 分别 external roundtrip；
   - 尽量把同一 request 的多个 segment 合成单个外部请求；
   - 目标是从每 token 4 次远程 RTT 降到 1 次或更少。

2. 重新评估 dependency 边界：
   - qkv residual 必须在 attention 前完成；
   - gate_up residual 必须在 activation 前完成；
   - 但 decode token 中是否可以跨若干层或跨阶段提前 pipeline，需要单独设计。

3. 对 payload 做压缩/传输路径优化：
   - 首 token大 activation payload 是最坏点；
   - 需要继续比较 fp16/int8/int4 wire dtype；
   - 但压缩必须避免 NumPy/Python unpack 成为新瓶颈。

4. validator gate 保持不变：
   - `request_scope_safe=true`
   - `fused_present=true`
   - `no_fallback=true`
   - `quality_safe_worker=true`
   - 最终必须让 `overlap_effective=true`

## 2026-07-07 补充：RTT floor 归因

### 新问题

pre-base submit 和 enqueue-submit 已经证明“更早提交”机制成立，但真实 E2E
仍然没有通过 effective overlap。为了判断问题到底在 Jetson compute、proxy
协议还是网络路径，本轮补做了 5090 -> Jetson 的裸 TCP connect RTT 测量。

### 测量结果

在 5090 上对 Jetson 端口重复建立 TCP 连接：

| port | 用途 | mean connect RTT | p95 | 备注 |
|---:|---|---:|---:|---|
| 9180 | qkv worker | 58.04 ms | 58.66 ms | 有少量 connect 超时 |
| 9181 | o worker | 125.01 ms | 142.52 ms | 抖动更大 |
| 9182 | gate_up worker | 57.94 ms | 58.25 ms | 稳定 |
| 9183 | down worker | 57.82 ms | 57.94 ms | 稳定 |
| 9220 | stage-batch proxy | 82.03 ms | 104.83 ms | 最小值约 57.60 ms |

Jetson proxy 日志显示，每次 stage-batch proxy 内部转发到本地 CUDA worker
只需要约 `0.5-1.1 ms`：

```text
proxy_elapsed_ms: 0.49-1.12 ms
local_worker_roundtrip_sum_ms: 0.43-1.01 ms
```

这说明 5090 侧 trace 中稳定出现的 `~59 ms provider RTT` 不是 Jetson GEMM
慢，也不是 proxy 本地转发慢，而是当前 5090 -> Jetson 网络路径的真实 RTT floor。

### 新 artifact

新增脚本：

```text
multiLora/experiments/analyze_stage_batch_rtt_floor_20260707.py
```

对最新 trace 生成：

- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_rtt_floor_20260707.json`
- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_rtt_floor_20260707.md`

核心输出：

| 指标 | 数值 |
|---|---:|
| provider rows | 32 |
| measured TCP floor | 58.00 ms |
| provider RTT sum | 2718.97 ms |
| TCP floor sum | 1856.00 ms |
| local worker RTT sum | 17.04 ms |
| best-case saving if one external frame | 1798.00 ms |
| dominant bottleneck | external_roundtrip_floor |

这给出一个更硬的下界判断：

1. 当前 32 个 provider row 光网络 floor 就至少约 `1.856 s`；
2. 实测 provider RTT 总和为 `2.719 s`；
3. Jetson worker 总本地计算/转发只有 `17.04 ms`；
4. 因此只优化 Jetson CUDA kernel 或 Python worker 不可能把 TTFT 拉回 cloud 级别；
5. 如果能把外部请求数大幅减少，理论上这组 req1 最多可以省约 `1.798 s`
   的 RTT floor。

### 和历史 coalescing 负结果的关系

此前已经做过：

- Python coalesced proxy；
- C++ `dtype_id=6` coalesced worker；
- buffer-pool variant；
- naive module-level parallel dispatch。

这些普通 coalescing/parallel probe 都没有带来 mean speedup。新的 RTT floor
测量并不推翻这些负结果，而是解释了为什么下一步不能只是“把 frame 包在一起”：

1. 普通 coalescing 减少了外部 frame，但仍然保留 per-module compute/encode/
   delta payload；
2. 当前真实 serving 的主要问题是外部 RTT 次数和 dependency wait 太密；
3. 下一步需要的是 request-scope scheduler 级别的粗粒度 residual operation，
   或 serving-level overlap/batch scheduler，而不是继续做单 worker kernel smoke。

### 更新后的下一步

下一步目标应收敛为三个 gate：

1. **RTT count gate**：
   - 将每 token 的外部 provider roundtrip 从 qkv/o/gate_up/down 多次，减少到
     1 次左右；
   - artifact 中的 `best-case saving if one external frame` 用作收益上界。

2. **effective overlap gate**：
   - 继续使用 validator；
   - 必须让 `overlap_effective=true`；
   - 不能通过 stale/cross-request activation residual 作弊。

3. **serving pressure gate**：
   - 在 req1 通过后，再跑 2/4/8 request 或更高 request-rate；
   - 观察 TTFT、TPOT、e2e、throughput、SLO 是否比 cache-limited cloud 有实质优势。

当前阶段的结论是：pre-base/submit-on-enqueue 修复了“提交太晚”的调度问题，
但真实瓶颈已经转移为 `external_roundtrip_floor`。当前目标仍未完成。

## 2026-07-07 补充：request-scope coalescing 可行性边界

### 为什么不能把单请求 qkv/o/gate_up/down 简单合成一帧

进一步审查 Qwen3/Qwen2 的真实 forward 代码后，四个 residual 的消费点是
不同的：

| module | dependency stage | 必须 flush 的位置 |
|---|---|---|
| qkv_proj | attention_input | q/k/v split、q/k norm、rope、attention 之前 |
| o_proj | attention_output | attention block 返回 decoder layer 之前 |
| gate_up_proj | mlp_input | SiLU-and-multiply activation 之前 |
| down_proj | mlp_output | MLP 输出返回之前 |

对应代码中已经有明确 flush：

```text
qkv_proj -> flush_edge_lora_request_scope_stage("attention_input")
o_proj -> flush_edge_lora_request_scope_stage("attention_output")
gate_up_proj -> flush_edge_lora_request_scope_stage("mlp_input")
down_proj -> flush_edge_lora_request_scope_stage("mlp_output")
```

因此，在 exact request-scope quality 约束下，单请求内不能把
`qkv/o/gate_up/down` 延迟到同一个 response 再一起 apply。这样会让 qkv 或
gate_up residual 晚于真实消费点，等价于改变模型计算图；除非引入预测/近似，
但那会进入质量损伤问题，不属于当前 exact-quality 目标。

### 新 artifact

新增脚本：

```text
multiLora/experiments/analyze_request_scope_coalescing_feasibility_20260707.py
```

生成：

- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_coalescing_feasibility_20260707.json`
- `openai_edge_8024_prebase_submit_stagebatch_bp_9220_coalescing_feasibility_20260707.md`

核心结论：

```text
same_request_cross_stage_safe: false
cross_request_same_stage_safe: true
```

当前 req1 trace：

| stage | rows | unique requests | safe batching |
|---|---:|---:|---|
| attention_input | 8 | 1 | true |
| attention_output | 8 | 1 | true |
| mlp_input | 8 | 1 | true |
| mlp_output | 8 | 1 | true |

这里的 `safe batching=true` 指的是：同一个 dependency stage 可以跨多个
concurrent requests 做 batch 传输/执行，但每个 activation/residual 仍然必须
返回给自己的 request item，不能跨请求缓存或复用 activation residual。

### 对下一步优化路线的修正

之前说“把每 token 的 qkv/o/gate_up/down 多次 external roundtrip 降到一次”
在 exact-quality 单请求语义下并不成立。更准确的下一步是：

1. **同 stage 跨请求 admission batching**
   - 等多个请求同时到达同一个 dependency stage；
   - 形成一个 request-scope-safe batch plan；
   - 一次 provider operation 携带多个 request item；
   - response 按 item_id 拆回各自请求。

2. **request 内 overlap 仍然保留**
   - pre-base submit 和 enqueue-submit 仍有价值；
   - 它们用于把同 stage item 更早放入 batch/admission queue。

3. **不做 unsafe cross-stage coalescing**
   - 不把 qkv/o/gate_up/down 延迟到同一 response；
   - 不跨请求缓存 activation residual；
   - 不用 stale residual 来通过性能 gate。

4. **压力测试必须从 req1 转向 concurrent requests**
   - req1 没有跨请求 batch 空间；
   - 下一步真实验证应使用 request-rate / max-concurrency 产生同 stage batch；
   - 观察 external RTT count 是否按 batch amortize，而不是只看单请求。

新的阶段目标应改写为：

```text
在 request-scope exact-quality 下，实现同 dependency-stage、跨 request 的
provider batch/admission scheduler；用真实 serving 压力验证 external RTT 被
batch amortize，同时保持 no fallback、quality_safe_worker、request_scope_safe。
```

## 2026-07-07 补充：小并发 r4/c4 暴露的 scheduler 缺口

### 实验

在当前 8024 pre-base / submit-on-enqueue server 上跑：

```text
requests=4
request_rate=20.0
max_concurrency=4
max_tokens=4
```

artifact：

- `openai_8024_e2e_prebase_submit_stagebatch_bp_9220_r4_c4_20260707.json`

结果异常：

| 指标 | 数值 |
|---|---:|
| completed / failed | 4 / 0 |
| mean TTFT | 120500.75 ms |
| p95 TTFT | 120552.08 ms |
| provider trace rows | 4 |
| stage-batch events | 4 |
| mean provider RTT | 58.97 ms |

server log 显示 EngineCore 中出现：

```text
EdgeLoRABatchPlanUnsupportedError:
edge LoRA batch plan remote request failed
```

异常路径：

```text
maybe_submit_edge_lora_remote_residual_pre_base
-> coordinator.enqueue_ready
-> accumulator.flush_submit_key
-> runtime.submit_ready_outputs
-> _submit_batch_plan
-> LayerRoutedEdgeLoRAResidualProvider.submit_batch_plan
-> EdgeLoRAResidualProvider.submit_batch_plan
-> edge LoRA batch plan remote request failed
```

### 解释

这说明当前 `VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE=1` 在并发场景里还没有形成
真正可用的“同 dependency-stage、跨 request stage-batch worker plan”。
它会在某些路径落到普通 `EdgeLoRABatchPlan`，而普通 child provider 的 remote
batch request 当前并不可靠，失败后曾经会冒泡到 EngineCore。

换句话说：

1. req1 证明了 stage-batch worker 可以安全执行单 request item；
2. r4/c4 证明了当前 scheduler/admission 还不能安全地把多个 concurrent
   request 的同 stage item 合成可用 provider batch；
3. 当前实现还缺少一个真正的 same-stage cross-request admission/batch consumer。

### 修复

新增 fail-closed 防护：

1. `EdgeLoRARequestScopeCoordinator.enqueue_ready()` 中，submit-on-enqueue
   如果遇到 `EdgeLoRABatchPlanUnsupportedError`，不再把异常抛给 EngineCore；
2. coordinator 将该 item 标记为 bounded fallback / skip residual；
3. `flush_stage()` 会把已经记录的 bounded failure item 作为 completed item
   返回，避免重复提交；
4. trace 中记录：
   - `provider_fallback=true`
   - `provider_fallback_reason=submit_on_enqueue_failed`
   - `request_scope_batch_plan_fallback_skip_residual=true`

远端 focused tests：

```text
4 passed, 386 deselected
```

覆盖：

- `submit_on_enqueue_failure_is_bounded`
- `pre_base_submit_can_send_on_enqueue`
- `pre_base_submit_rebinds_stage_flush_output`
- `hook_waits_for_model_stage_flush`

### 当前结论

这个修复只解决稳定性，不解决性能。后续复跑 r4/c4 时，预期不应再杀
EngineCore，但如果出现 fallback，validator 仍应失败；这正是正确行为。

下一步真正要做的是：

1. 设计 same-stage cross-request admission queue；
2. 让同一 dependency stage 的多个 request item 形成一个明确的 stage-batch
   worker plan，而不是落到普通 child batch plan；
3. batch response 按 item_id 拆回各自 request；
4. 保持 no cross-request activation residual cache；
5. 再复跑 r4/c4，看 provider rows 是否从 `requests * stages * tokens`
   被 batch amortize。

## 2026-07-07 补充：关闭 submit-on-enqueue 后的 cross-request 诊断

### 实验目的

验证 r4/c4 并发场景下，`submit-on-enqueue` 是否过早把 ready item 单独
flush，导致同 dependency-stage 的 cross-request stage batch 无法形成。

### 设置

保持以下开关：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_PRE_BASE_SUBMIT=1
VLLM_EDGE_LORA_ALLOW_CROSS_REQUEST_STAGE_BATCH=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=4
```

但去掉：

```text
VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE
```

benchmark：

```text
requests=4
request_rate=20.0
max_concurrency=4
max_tokens=4
```

artifact：

- `openai_8024_e2e_crossreq_nosubmit_r4_c4_20260707.json`
- `openai_edge_8024_crossreq_nosubmit_trace_20260707.jsonl`

### 结果

| 指标 | 数值 |
|---|---:|
| completed / failed | 4 / 0 |
| mean TTFT | 10267.45 ms |
| p95 TTFT | 10468.01 ms |
| mean TPOT | 855.16 ms |
| p95 TPOT | 862.30 ms |
| mean e2e | 12186.34 ms |
| p95 e2e | 12237.00 ms |
| throughput | 0.33 req/s |
| provider trace rows | 20 |
| stage-batch events | 20 |
| fallback events | 0 |
| cross-request stage events | 16 / 20 |

trace 说明：

- 关闭 `submit-on-enqueue` 后，cross-request stage batch 确实能形成；
- 20 条 provider trace 中 16 条为 `request_scope_stage_batch_plan_cross_request=true`；
- 没有 fallback，说明 bounded fallback 修复后不会再杀 EngineCore；
- 但性能仍然很差，尤其 prefill 阶段的大 activation/residual payload。

典型慢 frame：

| layer | rows | request payload | response payload | provider RTT | Jetson worker |
|---|---:|---:|---:|---:|---:|
| qkv_proj | 38 | 40186 B | 157935 B | 1514.82 ms | 1.45 ms |
| gate_up_proj | 38 | 40160 B | 235728 B | 2061.12 ms | 1.64 ms |
| down_proj | 38 | 234719 B | 80072 B | 2610.15 ms | 0.82 ms |

### 解释

这轮给出一个很重要的分解：

1. **scheduler 方向是对的**：同 stage、跨 request batching 可以在真实 serving
   中形成。
2. **性能瓶颈不是 Jetson 计算**：Jetson proxy 内部 worker roundtrip 仍只有
   1-2 ms。
3. **TTFT/TPOT 仍高的主要原因在云侧到端侧的 frame 路径**：
   - activation encode / CPU 拷贝；
   - 大 request/response payload 传输；
   - 单 stage socket lock 下的串行外部 RPC；
   - response decode 和回填。
4. req1 中看到的 57-60 ms RTT floor 在 prefill 大 payload 下会被放大到秒级。

因此，“能 cross-request batch”还不等于“性能已经接近 cloud”。下一步必须继续
减少主执行路径上的 payload build/encode/decode 和 socket wait。

## 2026-07-07 补充：async payload build 优化

### 实验目的

上面的 no-submit 诊断显示，stage-batch payload build / activation encode 仍在
submit 主路径中完成。这样即使 RPC 是 async 的，模型执行线程也会先被 payload
构建挡住，request 内 overlap 窗口无法充分利用。

本轮修改目标：

```text
把 build_stage_batch_payload() 和 activation encode 从 submit 主路径移动到
stage-batch async worker 线程中执行。
```

### 代码改动

文件：

- `vllm/lora/edge_lora_provider.py`

改动：

1. `_try_submit_stage_batch_worker_plan()` 不再同步调用
   `build_stage_batch_payload()`；
2. 该函数只选择 executor 并提交 `_run_stage_batch_worker_plan()`；
3. `_run_stage_batch_worker_plan()` 在线程内完成：
   - `build_stage_batch_payload()`；
   - segment enrichment；
   - request frame encode；
   - stage-batch worker RPC；
   - response parse/decode；
4. trace 新增：
   - `stage_batch_worker_payload_build_ms`

### 已完成验证

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py
```

结果：通过。

5090 远端同步后：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k 'stage_batch_plan_can_batch_cross_request_when_enabled or \
      stage_batch_plan_does_not_group_cross_request_modules or \
      submit_on_enqueue_failure_is_bounded or \
      pre_base_submit_can_send_on_enqueue'
```

结果：

```text
4 passed, 387 deselected
```

2026-07-08 恢复远端后补充 focused tests：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k 'stage_batch_payload_build_runs_after_submit or \
      stage_batch_worker_submit_overlaps_until_finish or \
      stage_batch_plan_can_batch_cross_request_when_enabled or \
      stage_batch_plan_does_not_group_cross_request_modules or \
      submit_on_enqueue_failure_is_bounded or \
      pre_base_submit_can_send_on_enqueue'
```

结果：

```text
6 passed, 386 deselected
```

新增覆盖：

- `stage_batch_payload_build_runs_after_submit`
- `stage_batch_worker_submit_overlaps_until_finish`

### 真实 r4/c4 复跑

设置：

```text
requests=4
request_rate=20.0
max_concurrency=4
max_tokens=4
no VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE
```

artifact：

- `openai_8024_e2e_crossreq_asyncbuild_r4_c4_20260708.json`
- `openai_edge_8024_crossreq_asyncbuild_trace_20260708.jsonl`

结果：

| 指标 | async payload build |
|---|---:|
| completed / failed | 4 / 0 |
| mean TTFT | 10121.30 ms |
| p95 TTFT | 10413.64 ms |
| mean TPOT | 741.40 ms |
| p95 TPOT | 835.08 ms |
| mean e2e | 11818.64 ms |
| p95 e2e | 11870.54 ms |
| throughput | 0.34 req/s |
| provider trace rows | 20 |
| cross-request stage events | 16 / 20 |
| fallback events | 0 |
| mean provider RTT | 480.11 ms |
| p95 provider RTT | 2286.05 ms |

trace 中 `stage_batch_worker_payload_build_ms` 已写入。多数 payload build 已降到
约 1 ms 内，但端到端改善有限，因为大 payload 的 stage RPC 仍然占主导。

最慢 frame：

| layer | rows | wire | request payload | response payload | provider RTT |
|---|---:|---|---:|---:|---:|
| down_proj | 38 | fp16 | 234727 B | 80079 B | 2504.31 ms |
| gate_up_proj | 38 | int8 | 40168 B | 235737 B | 2274.56 ms |
| qkv_proj | 38 | int8 | 40194 B | 157943 B | 1271.40 ms |

### 当前结论

当前阶段已经证明：

1. `submit-on-enqueue=1` 会阻碍并发 cross-request batch 形成；
2. 关闭它后，真实 serving 可以形成 same-stage cross-request stage batch；
3. 但性能仍受大 payload 的外部 RPC 和主路径 encode/decode 影响；
4. async payload build 是下一步必须验证的修正，它直接服务于 request 内
   overlap，而不引入跨请求 activation residual cache。

补充结论：

- async payload build 让 submit 主路径更干净，但没有解决核心瓶颈；
- 当前核心瓶颈已经从“payload build 是否同步”进一步收敛到“wire dtype /
  payload 体积 / socket stage RPC”。

## 2026-07-08 补充：down_proj int8 传输诊断

### 目的

asyncbuild trace 显示最慢 frame 经常是 `down_proj`，其输入 activation 使用
`fp16` wire dtype，request payload 明显大于其他模块。为验证“payload 体积是否
是主要杠杆”，构造一个只把 `down_proj` wire dtype 从 `fp16` 改成 `int8` 的
诊断配置。

配置文件：

- `openai_edge_lora_extra_body_layer0_stage_batch_9180_down_int8_20260708.json`

变更：

```text
wire_dtypes_by_module.down_proj: fp16 -> int8
qkv_proj: int8
gate_up_proj: int8
o_proj: int4
```

注意：这只是性能诊断，不能直接作为最终质量结论；后续必须补质量 gate。

### 非固定 seed 快速诊断

artifact：

- `openai_8024_e2e_crossreq_asyncbuild_down_int8_r4_c4_20260708.json`

结果：

| 指标 | asyncbuild baseline | down_proj int8 |
|---|---:|---:|
| mean TTFT | 10121.30 ms | 3918.01 ms |
| p95 TTFT | 10413.64 ms | 4150.56 ms |
| mean TPOT | 741.40 ms | 581.83 ms |
| p95 TPOT | 835.08 ms | 658.71 ms |
| mean e2e | 11818.64 ms | 5251.01 ms |
| p95 e2e | 11870.54 ms | 5306.33 ms |
| throughput | 0.34 req/s | 0.75 req/s |

这轮提示 down_proj int8 很有效，但两轮 prompt rows 不完全一致，因此只能作为
方向性证据。

### 同 seed 对比

为避免 prompt 长度差异，使用 `--seed 123` 复跑 baseline 和 down_proj int8。
每轮前清空 provider trace。

artifacts：

- `openai_8024_e2e_crossreq_asyncbuild_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_crossreq_asyncbuild_down_int8_seed123_r4_c4_20260708.json`

| 指标 | baseline seed123 | down_proj int8 seed123 | 变化 |
|---|---:|---:|---:|
| mean TTFT | 4302.90 ms | 3519.74 ms | -18.2% |
| p95 TTFT | 4546.98 ms | 3775.43 ms | -17.0% |
| mean TPOT | 723.18 ms | 709.93 ms | -1.8% |
| p95 TPOT | 742.03 ms | 737.85 ms | -0.6% |
| mean e2e | 5935.87 ms | 5125.80 ms | -13.6% |
| p95 e2e | 6020.17 ms | 5203.15 ms | -13.6% |
| throughput | 0.66 req/s | 0.77 req/s | +15.5% |
| mean provider RTT | 232.63 ms | 193.06 ms | -17.0% |
| p95 provider RTT | 1170.98 ms | 770.72 ms | -34.2% |
| max provider RTT | 1533.73 ms | 1097.95 ms | -28.4% |
| fallback events | 0 | 0 | unchanged |

### 解释

同 seed 对比确认：降低 `down_proj` payload 体积确实能降低 TTFT/e2e 和 provider
RTT tail。收益主要出现在 TTFT/e2e 和 provider RTT，TPOT 改善较小，说明当前
prefill 大 payload 仍是首要问题。

这也解释了为什么 async payload build 本身改善有限：payload build 多数已经在
1 ms 级别，而大 frame 的外部 stage RPC 是数百毫秒到秒级。

### 下一步

1. 补 down_proj int8 质量实验，确认不会明显损伤任务输出；
2. 如果质量可接受，再系统比较 `fp16 / int8 / int4` per-module wire dtype；
3. 对最慢模块做 payload-aware policy：
   - prefill 大 rows 优先用更低 wire dtype；
   - decode 小 rows 可以保守使用更高精度；
4. 继续优化 stage RPC：
   - 减少单 socket lock 下的串行等待；
   - 评估多 proxy worker / 多连接 / module-level port 拆分；
   - 保持 no cross-request activation residual cache。

## 2026-07-08 补充：sensitivity-aware 最小实验

### 目标

按最小版本验证 sensitivity-aware compression 的可行性：

1. 补 `down_proj int8` 质量实验；
2. 做 Q/K/V slice 的 int8/int4 sensitivity profiling；
3. 形成初步静态 sensitivity table；
4. 用已可落地的 `down_proj int8` 策略复跑 r4/r8/r16 性能。

### 实现说明

新增离线 quality/sensitivity runner：

- `multiLora/experiments/run_qkv_slice_sensitivity_quality.py`

它加载 Qwen3-0.6B + Meow LoRA，并在 PEFT LoRA 模块上注册 hook：

- module-level：`q_proj/k_proj/v_proj/o_proj/gate_up_proj/down_proj`
  的 LoRA residual 输出量化；
- fused qkv 兼容：如果存在 `qkv_proj`，按 Q/K/V slice 量化；
- separate q/k/v 兼容：当前 Meow PEFT adapter 实际是 `q_proj/k_proj/v_proj`
  分开，因此 Q/K/V sensitivity 会映射到对应模块。

这一步是离线质量 profiling，不等价于真实 serving 已经支持同一个 qkv segment 内
不同 slice wire dtype。真实 serving 当前仍是 module/segment-level wire dtype。

### 质量实验

模型与 adapter：

```text
base: /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
adapter: /root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7
```

artifacts：

- `qwen3_meow_qkv_slice_sensitivity_animal_20260708.json`
- `qwen3_meow_qkv_slice_sensitivity_copy_20260708.json`

policies：

| policy | 含义 |
|---|---|
| `fp16` | LoRA residual 不压缩 |
| `mixed_baseline` | q/k/v=int8, o=int4, gate_up=int8, down=fp16 |
| `mixed_down_int8` | baseline + down=int8 |
| `qkv_q_int8/int4` | 只压 Q |
| `qkv_k_int8/int4` | 只压 K |
| `qkv_v_int8/int4` | 只压 V |
| `mixed_q/k/v_int4` | mixed baseline 中把单个 Q/K/V 从 int8 降到 int4 |

结果：

| prompt set | total | policy 范围 | target hit | text match vs fp16 |
|---|---:|---|---:|---:|
| animal_noise_meow | 3 | 全部 12 个 policy | 3/3 | 1.00 |
| copy_exact | 10 | 全部 12 个 policy | 10/10 | 1.00 |

解释：

- 在这两个小任务上，`down_proj int8` 没有造成可见质量损失；
- Q/K/V 的 int8/int4 profiling 也没有造成 target hit 或输出文本变化；
- 但这仍是弱质量证据：animal/copy 都偏简单，不能作为最终 quality proof；
- 它足以支持下一步把 `down_proj int8` 作为性能候选继续测，并把 Q/K/V
  slice-level compression 作为后续协议实现方向。

### 初步 sensitivity table

基于当前小样本结果：

| unit | 当前建议 | 证据强度 | 说明 |
|---|---|---|---|
| down_proj | int8 candidate | 中 | 有真实 serving 性能收益，小质量集无损 |
| q_proj / Q | int4 candidate | 弱 | 离线小质量集无损，serving 尚无 slice-level 协议 |
| k_proj / K | int4 candidate but cautious | 弱 | K 进入 attention matching，应扩大任务验证 |
| v_proj / V | int4 candidate but cautious | 弱 | V 影响内容聚合，应扩大任务验证 |
| o_proj | int4 keep | 中 | baseline 已使用 int4，小质量集无损 |
| gate_up_proj | int8 keep | 中 | baseline 已使用 int8，仍是大 response payload 来源 |

当前可落地策略：

```text
q/k/v=int8, o=int4, gate_up=int8, down=int8
```

后续待实现策略：

```text
q=int4, k=int8/int4, v=int8/int4
```

但这需要 stage-batch worker response 支持 qkv slice-level mixed codec。

### r4/r8/r16 性能复跑

设置：

```text
seed=123
max_tokens=4
r4/c4 request_rate=20
r8/c8 request_rate=40
r16/c16 request_rate=80
no VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE
```

artifacts：

- `openai_8024_e2e_crossreq_asyncbuild_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_crossreq_asyncbuild_down_int8_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_sensitivity_baseline_seed123_r8_c8_20260708.json`
- `openai_8024_e2e_sensitivity_down_int8_seed123_r8_c8_20260708.json`
- `openai_8024_e2e_sensitivity_baseline_seed123_r16_c16_20260708.json`
- `openai_8024_e2e_sensitivity_down_int8_seed123_r16_c16_20260708.json`

| pressure | policy | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT | fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| r4/c4 | baseline | 4546.98 ms | 742.03 ms | 6020.17 ms | 0.66 req/s | 1170.98 ms | 0 |
| r4/c4 | down_int8 | 3775.43 ms | 737.85 ms | 5203.15 ms | 0.77 req/s | 770.72 ms | 0 |
| r8/c8 | baseline | 15155.75 ms | 1314.20 ms | 18104.95 ms | 0.44 req/s | 3736.47 ms | 0 |
| r8/c8 | down_int8 | 7425.70 ms | 1320.57 ms | 10024.97 ms | 0.80 req/s | 1496.25 ms | 0 |
| r16/c16 | baseline | 18703.21 ms | 2271.40 ms | 24860.62 ms | 0.64 req/s | 5058.95 ms | 0 |
| r16/c16 | down_int8 | 15208.37 ms | 1858.58 ms | 20167.88 ms | 0.79 req/s | 3017.66 ms | 0 |

结论：

1. `down_proj int8` 在 r4/r8/r16 都降低了 p95 TTFT/e2e/provider RTT；
2. r8 改善最大，p95 TTFT 从 15.16s 降到 7.43s，p95 provider RTT 从
   3.74s 降到 1.50s；
3. TPOT 改善不稳定，r8 中 p95 TPOT 基本持平甚至略差，说明 decode 阶段仍受
   socket/RPC tail 与调度串行影响；
4. 高并发下仍是秒级 tail，说明仅靠 down_proj int8 不足以完成 TTFT/TPOT 目标；
5. fallback 全部为 0，说明该策略没有触发 fail-closed 路径。

### 下一步

1. 扩大质量集：
   - 至少 50 条 copy/math/animal mixed prompts；
   - 更好是换成 1.5B/3B/7B 已有任务 adapter 做同类 sensitivity；
2. 实现真实 qkv slice-level mixed response codec：
   - qkv residual response 支持 Q/K/V 不同 dtype；
   - trace 记录 slice payload bytes 和 slice dtype；
3. 做 payload cap：
   - 限制单个 stage batch 的 rows 或 payload bytes；
   - 避免 r8/r16 prefill 大 frame 把 tail 放大到秒级；
4. 优化 socket/RPC 并发：
   - 多连接池；
   - 按 module/stage 分离 socket lock；
   - 或多 proxy worker；
5. 复跑 r4/r8/r16，并同时报告质量、TTFT、TPOT、e2e、throughput、provider RTT。

## 2026-07-08 补充：full LoRA payload cap 端到端反证

### 目的

上一节提出用 payload/rows cap 避免 r8/r16 的 prefill 大 frame 把 TTFT tail
放大到秒级。本轮按“减少 smoke、尽量端到端”的原则，先不做大量离线探针，
而是在真实 OpenAI/vLLM + Jetson stage-batch proxy 路径上直接做一个最小
端到端验证：

```text
full modules: qkv/o/gate_up/down
wire policy: qkv=int8, o=int4, gate_up=int8, down=int8
seed=123
r4/c4, request_rate=20, max_tokens=4
VLLM_EDGE_LORA_STAGE_BATCH_MAX_ROWS=32
fallback=0 required
provider trace required
```

### 代码改动

文件：

- `vllm/lora/edge_lora_provider.py`
- `tests/lora/test_layers.py`

实现：

1. 新增 stage-batch cap 配置：
   - `VLLM_EDGE_LORA_STAGE_BATCH_MAX_ROWS`
   - `VLLM_EDGE_LORA_STAGE_BATCH_MAX_ACTIVATION_BYTES`
   - provider group 中也可设置 `stage_batch_max_rows` /
     `stage_batch_max_activation_bytes`
2. 当 cap 生效时，cloud 侧把一个 stage-batch item 的 flattened rows 切成多个
   子 frame，逐个发送到真实 Jetson stage-batch worker；
3. 每个子 frame 都走原有 `edge_lora_stage_batch_v1` encode/send/recv/decode；
4. 返回后按原 item row order 拼回 residual，不引入跨请求 activation cache；
5. trace 新增：
   - `stage_batch_worker_capped`
   - `stage_batch_worker_subframe_count`
   - `stage_batch_worker_subframe_row_counts`
   - `stage_batch_worker_subframe_roundtrip_ms`
   - `stage_batch_worker_subframe_*_payload_bytes`

验证：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py tests/lora/test_layers.py

.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k 'stage_batch_worker_splits_large_item_by_row_cap or \
      stage_batch_payload_build_runs_after_submit or \
      stage_batch_worker_submit_overlaps_until_finish or \
      stage_batch_plan_can_batch_cross_request_when_enabled or \
      stage_batch_plan_does_not_group_cross_request_modules or \
      stage_batch_future_timeout_falls_back_to_skip_residual'

结果：6 passed, 387 deselected
```

### 端到端结果

artifact：

- `openai_8024_e2e_payloadcap32_down_int8_seed123_r4_c4_20260708.json`
- `openai_edge_8024_payloadcap32_trace_20260708.jsonl`

对比同 seed 的 no-cap down_int8：

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT | max provider RTT | fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| down_int8 no cap | 3775.43 ms | 737.85 ms | 5203.15 ms | 0.77 req/s | 770.72 ms | 1097.95 ms | 0 |
| down_int8 cap rows=32 | 8695.61 ms | 678.15 ms | 10083.38 ms | 0.40 req/s | 1360.05 ms | 2312.48 ms | 0 |

trace 里的关键 frame：

| module | original rows | capped rows | subframe RTT | summed RTT |
|---|---:|---:|---:|---:|
| qkv_proj | 38 | 32 + 6 | 925.55 + 374.90 ms | 1300.45 ms |
| o_proj | 38 | 32 + 6 | 590.04 + 58.20 ms | 648.24 ms |
| gate_up_proj | 38 | 32 + 6 | 1656.13 + 656.35 ms | 2312.48 ms |
| down_proj | 38 | 32 + 6 | 1136.63 + 173.29 ms | 1309.92 ms |

### 结论

这个结果是一个重要反证：

1. 单纯把大 frame 串行拆小不会降低 TTFT，反而会叠加额外 RTT floor；
2. cap=32 虽然降低了单个子 frame 的 rows，但每个子 frame 仍要走一次
   5090 -> Jetson -> 5090 RPC；
3. 当前 Jetson stage-batch proxy 对一个 cloud 连接是串行处理，cloud 侧也用
   同一个 stage socket lock，因此 cap 后没有并发隐藏；
4. fallback 仍为 0，说明这是有效的真实端到端负结果，不是错误路径；
5. 后续不应继续做大量 rows cap sweep，除非同时加入 subframe/module 并发。

### 下一步修正

payload cap 只有在下面任一条件成立时才可能有正收益：

1. 多 subframe 可以并发发到 stage proxy；
2. stage proxy 可以并发处理多个连接或多个 segment；
3. 同一 module worker 支持多连接并发，或者每个 module 有独立 worker pool；
4. cap 与 pre-base submit/overlap 结合，子 frame 在模型真正 wait 前已经完成。

因此下一步优先级调整为：

```text
1. 先实现 stage/subframe 并发或多连接 stage proxy；
2. 再重新测试 rows/bytes cap；
3. 如果并发后 cap 仍不能降低 TTFT，再转向 fused encode/decode 和更细粒度 mixed precision；
4. 暂不扩大到 r8/r16，避免在已知串行 cap 负结果上消耗机器时间。
```

## 2026-07-08 补充：cap subframe 并发尝试与 worker 侧约束

### 目的

上一节证明串行 payload cap 会变差。本轮继续按端到端优先原则，只做一个
最小并发修正：

```text
cloud capped runner: subframe 并发发送
Jetson stage proxy: 新端口 9221，threaded accept
Jetson stage proxy: --worker-per-call，尝试每个 subframe 独立连接 module worker
r4/c4, seed=123, cap rows=32, down_int8
```

### 代码改动

`vllm/lora/edge_lora_provider.py`：

- 新增 `VLLM_EDGE_LORA_STAGE_BATCH_PARALLEL_SUBFRAMES=1`；
- cap 生效且 parallel 开启时，cloud 侧用临时 socket 并发发送多个 subframe；
- trace 记录 `stage_batch_worker_parallel_subframes`。

`multiLora/experiments/remote_lora_stage_batch_proxy_worker.py`：

- 新增 `--threaded`，每个 cloud connection 用一个 thread 处理；
- 新增 `--worker-per-call`，每次 worker RPC 尝试建立独立 worker socket；
- 新增 `--segment-parallelism`，允许一个 stage frame 内多个 segment 并发转发。

验证：

```text
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  tests/lora/test_layers.py \
  multiLora/experiments/remote_lora_stage_batch_proxy_worker.py

.venv/bin/python -m pytest tests/lora/test_layers.py -q \
  -k 'stage_batch_worker_splits_large_item_by_row_cap or \
      stage_batch_payload_build_runs_after_submit or \
      stage_batch_worker_submit_overlaps_until_finish or \
      stage_batch_plan_can_batch_cross_request_when_enabled or \
      stage_batch_plan_does_not_group_cross_request_modules or \
      stage_batch_future_timeout_falls_back_to_skip_residual'

结果：6 passed, 387 deselected
```

### 端到端现象

启动 Jetson proxy：

```text
remote_lora_stage_batch_proxy_worker.py \
  --port 9221 \
  --threaded \
  --worker-per-call \
  --segment-parallelism 4
```

启动 8024：

```text
VLLM_EDGE_LORA_STAGE_BATCH_MAX_ROWS=32
VLLM_EDGE_LORA_STAGE_BATCH_PARALLEL_SUBFRAMES=1
```

运行同一个 r4/c4 benchmark 时，服务端已经收到请求，但 benchmark 未能正常完成。
Jetson 9221 proxy 日志显示：

```text
socket.timeout: timed out
  WorkerSocket(... socket.create_connection((host, port), timeout=timeout_s))
```

也就是说，stage proxy 本身可以 threaded accept cloud connections，但底层
单模块 CUDA worker（9180/9181/9182/9183）不能在当前口径下接受额外的
per-call worker socket。此前 9220 的稳定路径依赖每个 worker 的既有持久连接。

### 结论

这轮没有生成有效 latency 表，但它给出一个真实系统约束：

1. cap 后的 subframe 并发不能只改 cloud 侧；
2. stage proxy 多连接也不够；
3. 如果每个 subframe 最终仍要打到同一个单连接 module worker，那么并发会被
   worker 连接模型卡住；
4. `--worker-per-call` 在当前 Jetson worker 上触发 connect timeout，说明需要
   worker 侧多连接支持或多 worker replica；
5. 因此下一步不应继续在单 worker/单 socket 上尝试 cap 并发。

### 修正后的下一步

full LoRA 的下一步应从“切分大包”收敛到“减少需要外部 RPC 的次数或让 worker
真正并行”：

```text
1. module worker replica：
   - 为同一 module 启动多个 worker port；
   - stage proxy 按 subframe round-robin 到不同 worker；
   - 再复测 cap rows=32。

2. stage worker fused execution：
   - 不再把 stage proxy 转发到单模块 worker；
   - 直接在一个 worker 内消费 stage-batch payload；
   - 减少 cloud<->Jetson frame 和 worker socket 数。

3. fused encode/decode：
   - 如果 worker replica 仍受 payload decode 限制，再做 CUDA/C++ fused
     unpack + dequant + GEMM / direct consume。

4. mixed precision 继续作为 payload 减量手段：
   - down=int8 已确认有效；
   - q/k/v slice-level mixed 需要协议支持后再端到端复测。
```

本轮到此停止，不继续 r8/r16，因为 r4 已经证明当前 cap 并发前置条件不成立。

## 2026-07-08 补充：manifest stage worker 端到端验证

### 目的

上一节指出 proxy -> 单模块 worker 的转发链路会限制 cap/subframe 并发。本轮改用
Jetson 端 `stage_batch_manifest` CUDA worker，直接让一个 stage-batch worker 根据
真实权重 manifest 执行 full LoRA layer0 的 qkv/o/gate_up/down 模块，减少 proxy
转发层，并验证它在真实 OpenAI/vLLM serving 下是否能改善 steady-state 性能。

### 实现与启动

Jetson 重新编译 manifest 版 worker：

```text
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_manifest_20260708
```

结果：编译通过，仅有既有 unused parameter warning。

Jetson 启动：

```text
remote_lora_block_persistent_cuda_server_stage_batch_manifest_20260708 \
  --host 0.0.0.0 \
  --port 9790 \
  --stage-weight-manifest multiLora/experiments/qwen3_meow_layer0_stage_batch_manifest_20260706.json \
  --stage-weight-dir multiLora/experiments \
  --max-connections 0
```

日志确认：

```text
{"event":"listening","backend":"cuda","port":9790,"real_weights":false,"stage_weight_entries":4}
```

5090 侧保留原 down_int8 策略，只把 stage-batch 端口从 9220 proxy 改到 9790：

```text
openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_down_int8_20260708.json
```

server 环境仍沿用：

```text
VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP=1
VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR=1
VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH=1
VLLM_EDGE_LORA_PRE_BASE_SUBMIT=1
VLLM_EDGE_LORA_ALLOW_CROSS_REQUEST_STAGE_BATCH=1
VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER=1
VLLM_EDGE_LORA_READY_GROUP_SIZE=4
```

benchmark：

```text
seed=123
requests=4
request_rate=20
max_concurrency=4
max_tokens=4
wire policy: qkv=int8, o=int4, gate_up=int8, down=int8
```

### 端到端结果

artifact：

- `openai_8024_e2e_manifest9790_down_int8_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_down_int8_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_down_int8_trace_cold_20260708.jsonl`
- `openai_edge_8024_manifest9790_down_int8_trace_20260708.jsonl`

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT | fallback |
|---|---:|---:|---:|---:|---:|---:|
| 9220 proxy down_int8 no-cap | 3775.43 ms | 737.85 ms | 5203.15 ms | 0.77 req/s | 770.72 ms | 0 |
| 9790 manifest cold | 8341.73 ms | 647.94 ms | 9667.78 ms | 0.41 req/s | 1540.69 ms | 0 |
| 9790 manifest warm2 | 4029.91 ms | 690.55 ms | 5236.14 ms | 0.76 req/s | 773.65 ms | 0 |

### 关键观察

1. 第一轮 cold 明显更慢，主要是 manifest worker 首次按 segment 加载/拷贝真实
   权重进入 CUDA buffer；这不应计入 steady serving，但需要作为 prewarm 任务记录。
2. 不重启 server、不重启 Jetson worker 后复跑 warm2，性能回到与 9220 proxy
   down_int8 基本同级。
3. trace 中 `quality_safe=true` 为 20/20，`synthetic_weight_segments=0`，
   `fallback=0`，说明这条路径是真实权重、质量安全、无 fallback。
4. 每个 stage-batch frame 的 `real_weight_segments=1`。这是因为 full LoRA 的
   qkv/o/gate_up/down 属于不同 dependency stage，当前 extra-body 也开启了
   `edge_lora_split_provider_groups_by_stage=true`。因此 manifest worker 不是把四个
   module 合成一个真正 fused frame，而是直接执行每个 stage 的单 module frame。
5. warm 后没有超过 proxy，说明当前瓶颈不在 proxy 转发层本身，而在大 residual
   payload 的 encode / socket / decode / wait 链路。

### warm trace 按模块分解

| module | events | mean RTT | max RTT | mean request payload | mean response payload | mean worker compute |
|---|---:|---:|---:|---:|---:|---:|
| qkv_proj | 5 | 117.03 ms | 232.96 ms | 8241 B | 28773 B | 1.511 ms |
| o_proj | 5 | 58.37 ms | 59.14 ms | 8242 B | 4399 B | 0.553 ms |
| gate_up_proj | 5 | 384.09 ms | 1216.91 ms | 8215 B | 42686 B | 1.411 ms |
| down_proj | 5 | 256.06 ms | 750.32 ms | 22143 B | 7866 B | 0.594 ms |

这再次说明 Jetson compute 只有毫秒级，tail 主要来自 provider frame 路径和 payload。

### 结论

manifest stage worker 完成了一个重要 gate：

```text
真实权重 full LoRA stage worker 可在 OpenAI/vLLM E2E 中 quality-safe 运行。
```

但它不是 full LoRA 性能突破点：

```text
去掉 proxy 转发层以后，steady-state 仍与 proxy 基本同级；
核心瓶颈仍是 full LoRA residual payload 和 wait 链。
```

### 下一步优化收敛

1. serving 前必须加入 manifest worker prewarm：
   - 预热 9790 worker，让 qkv/o/gate_up/down 真实权重先加载进 CUDA buffer；
   - 测量阶段只使用 warm steady-state。
2. 下一轮不再优先做 proxy 替换，而是优化 payload/codec：
   - gate_up/qkv response payload 是主要对象；
   - down request payload 也需要关注；
   - 继续推进更细粒度 mixed precision 或 response-side compression。
3. 如果要让 cap 生效，必须先有真正并行执行资源：
   - module replica；
   - 或 worker 内并发/多 stream；
   - 否则 cap 只是叠加 RTT。
4. full LoRA 的阶段性目标应改成：
   - `quality-safe + prewarmed`;
   - 在 r4/c4 先把 p95 provider RTT 从约 770 ms 继续压低；
   - 再扩到 r8/r16，而不是直接做更大压力 sweep。

## 2026-07-08 补充：manifest worker keyed weight cache

### 目的

上一节发现 manifest worker warm 后仍只是与 9220 proxy 基本同级。进一步检查代码后
发现一个实现问题：

```text
stage-batch manifest worker 用 segment index 选择 Buffers。
当前 full LoRA 被按 dependency stage 拆开后，每个 frame 通常只有 1 个 segment。
因此 qkv/o/gate_up/down 都复用 segment_buffers[0]，不同模块会互相顶掉 weight cache。
```

这会导致即使 worker 已经 warm，跨模块执行时仍可能反复切换真实权重 buffer。

### 代码改动

文件：

- `multiLora/experiments/remote_lora_block_persistent_cuda_server.cu`

改动：

1. 新增 `stage_weight_key(entry)`，以真实权重 A/B path 作为 cache key；
2. 新增 `stage_weight_buffer_for(...)`，manifest 模式下按 weight key 选择 buffer；
3. 新增 `prewarm_stage_weight_buffers(...)`，读取 manifest 后对每个 entry 做最小
   shape 的 `ensure()`，让权重在 worker listen 前进入 GPU buffer；
4. `run_stage_batch_cuda()` 中：
   - manifest 模式使用 keyed buffer；
   - synthetic/no-manifest 模式保持原来的 segment-index buffer 行为。

编译验证：

```text
5090:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o /tmp/remote_lora_stage_batch_manifest_keycache_check

Jetson:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_manifest_keycache_20260708
```

结果：两端编译通过。Jetson 仍只有既有 unused parameter warning。

### 端到端验证

Jetson 启动：

```text
remote_lora_block_persistent_cuda_server_stage_batch_manifest_keycache_20260708 \
  --host 0.0.0.0 \
  --port 9790 \
  --stage-weight-manifest multiLora/experiments/qwen3_meow_layer0_stage_batch_manifest_20260706.json \
  --stage-weight-dir multiLora/experiments \
  --max-connections 0
```

benchmark 仍为：

```text
seed=123
r4/c4
request_rate=20
max_tokens=4
wire policy: qkv=int8, o=int4, gate_up=int8, down=int8
```

artifact：

- `openai_8024_e2e_manifest9790_keycache_down_int8_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_keycache_down_int8_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_keycache_down_int8_trace_cold_20260708.jsonl`
- `openai_edge_8024_manifest9790_keycache_down_int8_trace_20260708.jsonl`

### 结果

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT | fallback |
|---|---:|---:|---:|---:|---:|---:|
| 9220 proxy down_int8 no-cap | 3775.43 ms | 737.85 ms | 5203.15 ms | 0.767 req/s | 770.72 ms | 0 |
| 9790 manifest warm2 | 4029.91 ms | 690.55 ms | 5236.14 ms | 0.762 req/s | 773.65 ms | 0 |
| 9790 manifest keyed-cache first run | 7816.16 ms | 665.89 ms | 9187.42 ms | 0.435 req/s | 1391.62 ms | 0 |
| 9790 manifest keyed-cache warm2 | 3598.17 ms | 584.23 ms | 4805.55 ms | 0.832 req/s | 770.56 ms | 0 |

trace 验证：

- `quality_safe=true`: 20/20；
- `synthetic_weight_segments=0`;
- `fallback=0`;
- 每个 frame 仍为 `real_weight_segments=1`，即按 dependency stage 单模块执行。

### keyed-cache warm trace 按模块分解

| module | events | mean RTT | max RTT | mean request payload | mean response payload | mean worker compute |
|---|---:|---:|---:|---:|---:|---:|
| qkv_proj | 5 | 116.53 ms | 232.87 ms | 8270 B | 28773 B | 0.386 ms |
| o_proj | 5 | 58.19 ms | 58.73 ms | 8271 B | 4399 B | 0.243 ms |
| gate_up_proj | 5 | 374.45 ms | 1326.20 ms | 8244 B | 42686 B | 0.348 ms |
| down_proj | 5 | 194.70 ms | 741.32 ms | 22172 B | 7866 B | 0.258 ms |

与上一版 manifest worker warm trace 相比，worker compute 明显下降，但 p95 provider
RTT 几乎不变。这说明 keyed cache 修复了 worker 内部反复切权重的问题，并带来
TPOT/e2e 改善；但全链路 tail 仍主要由大 payload 的 socket/encode/decode/wait 控制。

### 结论

keyed weight cache 是有效但不充分的优化：

```text
有效：warm steady-state 从 4029.91/690.55/5236.14 ms 改善到
      3598.17/584.23/4805.55 ms，throughput 从 0.762 提升到 0.832 req/s。

不充分：p95 provider RTT 仍约 770 ms，说明下一步必须继续压 payload 和 wait tail。
```

另外，keyed-cache first run 仍然很慢，说明只做 worker 启动预热还不够。真实
serving 测量前还需要一次完整 OpenAI/vLLM 请求级 warmup，把 server 首请求路径、
LoRA hook/provider path 和 TCP path 都走通后再开始统计。

### 下一步

1. 固化 benchmark 流程：
   - server ready 后先跑 1 轮 warmup request；
   - 正式测量使用 warm2 口径；
   - 文档中明确区分 worker prewarm 和 request-path warmup。
2. 继续 payload/codec 优化：
   - gate_up/qkv response payload 是主要 tail 来源；
   - down request payload 也需要压缩；
   - 优先做更细粒度 mixed precision 或 response compression。
3. 如果继续做 cap，必须先有并行执行资源：
   - module replica 或 worker 多 stream；
   - 否则 rows cap 会重复之前的串行负结果。

## 2026-07-08 补充：full LoRA mixed precision E2E sweep

### 目的

keyed-cache 后，p95 provider RTT 仍约 770 ms。按模块 trace 看，主要 tail 来自
大 residual payload：

- `gate_up_proj` response payload 大；
- `qkv_proj` response payload 大；
- `down_proj` request payload 大。

本轮不继续做 proxy/cap smoke，而是直接在真实 OpenAI/vLLM + Jetson
manifest keyed-cache worker 上做更激进的 mixed precision E2E 对比：

```text
base policy: qkv=int8, o=int4, gate_up=int8, down=int8
variant A:   qkv=int8, o=int4, gate_up=int4, down=int8
variant B:   qkv=int4, o=int4, gate_up=int4, down=int8
```

### 配置

Jetson：

```text
remote_lora_block_persistent_cuda_server_stage_batch_manifest_keycache_20260708
--port 9790
--stage-weight-manifest qwen3_meow_layer0_stage_batch_manifest_20260706.json
```

5090：

```text
GPU3
Qwen3-0.6B
Meow LoRA
r4/c4
request_rate=20
max_tokens=4
seed=123
```

每个 policy 先跑一轮 request-path warmup/cold 记录，再跑 warm2 作为正式对比。

### artifacts

- `openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_gateup_int4_20260708.json`
- `openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_qkv_gateup_int4_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_seed123_r4_c4_cold_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_seed123_r4_c4_warm2_20260708.json`
- `openai_8024_e2e_manifest9790_qkv_gateup_int4_seed123_r4_c4_cold_20260708.json`
- `openai_8024_e2e_manifest9790_qkv_gateup_int4_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_gateup_int4_trace_20260708.jsonl`
- `openai_edge_8024_manifest9790_qkv_gateup_int4_trace_20260708.jsonl`

### 结果

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT | fallback |
|---|---:|---:|---:|---:|---:|---:|
| down_int8 keyed-cache | 3598.17 ms | 584.23 ms | 4805.55 ms | 0.832 req/s | 770.56 ms | 0 |
| gate_up int4 | 2851.56 ms | 578.72 ms | 4213.02 ms | 0.947 req/s | 557.41 ms | 0 |
| qkv + gate_up int4 | 2515.24 ms | 403.66 ms | 3346.53 ms | 1.193 req/s | 222.65 ms | 0 |

trace gate：

```text
gate_up int4:      quality_safe=true 20/20, synthetic_weight_segments=0, fallback=0
qkv+gate_up int4:  quality_safe=true 20/20, synthetic_weight_segments=0, fallback=0
```

这里的 `quality_safe` 仍只表示真实权重、无 synthetic/fallback，不等价于任务质量无损。

### 按模块 payload / RTT

| policy | module | mean RTT | max RTT | mean request payload | mean response payload |
|---|---|---:|---:|---:|---:|
| down_int8 | qkv_proj | 116.53 ms | 232.87 ms | 8270 B | 28773 B |
| down_int8 | gate_up_proj | 374.45 ms | 1326.20 ms | 8244 B | 42686 B |
| down_int8 | down_proj | 194.70 ms | 741.32 ms | 22172 B | 7866 B |
| gate_up int4 | qkv_proj | 115.59 ms | 231.93 ms | 8248 B | 28773 B |
| gate_up int4 | gate_up_proj | 248.44 ms | 544.25 ms | 4739 B | 21795 B |
| gate_up int4 | down_proj | 208.25 ms | 807.50 ms | 22149 B | 7866 B |
| qkv+gate_up int4 | qkv_proj | 81.07 ms | 173.47 ms | 4778 B | 14845 B |
| qkv+gate_up int4 | gate_up_proj | 69.64 ms | 116.36 ms | 4752 B | 21795 B |
| qkv+gate_up int4 | down_proj | 277.87 ms | 1157.06 ms | 22162 B | 7866 B |

### 结论

这轮给出了当前最强的性能证据：

```text
full LoRA E2E 中，继续降低 qkv/gate_up 的 wire dtype 可以显著降低 provider RTT、
TTFT、TPOT 和 e2e。
```

相对 keyed-cache down_int8：

- `gate_up int4`：
  - p95 TTFT 降低约 746.61 ms；
  - p95 provider RTT 降低约 213.15 ms；
  - throughput 从 0.832 提到 0.947 req/s。
- `qkv+gate_up int4`：
  - p95 TTFT 降低约 1082.93 ms；
  - p95 TPOT 降低约 180.57 ms；
  - p95 e2e 降低约 1459.02 ms；
  - p95 provider RTT 从 770.56 ms 降到 222.65 ms；
  - throughput 从 0.832 提到 1.193 req/s。

但这还不能作为默认策略：

```text
qkv/gate_up int4 是性能候选；是否进入默认 policy，必须再通过真实任务质量集。
```

### 下一步

1. 用真实任务质量集验证：
   - 至少 copy/animal 之外，再加入中文纠错或 GSM8K-style；
   - 对比 `down_int8`、`gate_up_int4`、`qkv_gateup_int4` 的输出质量。
2. 如果 `qkv_gateup_int4` 质量可接受：
   - 将它作为 full LoRA r4/c4 默认性能候选；
   - 扩到 r8/c8、r16/c16 复跑压力测试。
3. 如果质量下降：
   - 保留 `gate_up int4`；
   - 对 qkv 做 slice-level mixed precision，而不是整个 qkv 一起 int4。

## 2026-07-08 补充：mixed precision 端到端质量小集验证

### 目的

上一节证明 `qkv+gate_up int4` 性能最好，但 `quality_safe=true` 只表示真实权重与
无 fallback，不表示任务输出无损。本轮直接用真实 OpenAI/vLLM + Jetson
manifest keyed-cache worker 跑一个最小端到端质量对比，避免只依赖离线 profiling。

### 设置

prompt set：

```text
multiLora/experiments/qwen3_meow_quality_copy_animal_13_20260708.jsonl
```

内容：

- 10 条 copy-exact；
- 3 条 Meow animal-noise；
- `max_tokens=16`;
- `temperature=0`;
- `--include-rows` 保存每条 `generated_text`。

对比 policy：

1. `down_int8`：qkv=int8, o=int4, gate_up=int8, down=int8；
2. `gateup_int4`：qkv=int8, o=int4, gate_up=int4, down=int8；
3. `qkv_gateup_int4`：qkv=int4, o=int4, gate_up=int4, down=int8。

artifact：

- `openai_8024_quality_manifest9790_down_int8_r13_20260708.json`
- `openai_8024_quality_manifest9790_gateup_int4_r13_20260708.json`
- `openai_8024_quality_manifest9790_qkv_gateup_int4_r13_20260708.json`
- `openai_8024_quality_manifest9790_mixed_precision_r13_summary_20260708.json`
- `openai_edge_8024_quality_manifest9790_down_int8_trace_20260708.jsonl`
- `openai_edge_8024_quality_manifest9790_gateup_int4_trace_20260708.jsonl`
- `openai_edge_8024_quality_manifest9790_qkv_gateup_int4_trace_20260708.jsonl`

### 结果

| policy | target hit | exact match vs down_int8 | normalized match vs down_int8 | p95 TTFT | p95 TPOT | p95 e2e | p95 provider RTT | fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| down_int8 | 8/13 | 13/13 | 13/13 | 10941.54 ms | 664.31 ms | 20212.16 ms | 675.75 ms | 0 |
| gate_up int4 | 8/13 | 9/13 | 9/13 | 8046.49 ms | 549.81 ms | 15560.34 ms | 591.93 ms | 0 |
| qkv + gate_up int4 | 7/13 | 10/13 | 11/13 | 6515.50 ms | 492.25 ms | 13066.25 ms | 636.19 ms | 0 |

### 解释

这轮质量小集给出的信号比上一节更保守：

1. `gate_up int4` 保持了和 `down_int8` 相同的 target hit：8/13；
2. `qkv+gate_up int4` 速度仍更快，但 target hit 从 8/13 掉到 7/13；
3. 两个 int4 policy 的输出文本都不完全等同于 `down_int8`，说明这里已经不是
   bitwise/exact 等价；
4. `qkv+gate_up int4` 的质量风险更明显，不能直接作为默认策略；
5. 这个 13-prompt 集仍然很弱，copy/animal 都不能代表最终任务质量，但足以阻止
   把最激进 qkv int4 直接写成默认 safe policy。

### 当前收敛结论

在 full LoRA 当前阶段：

```text
默认性能候选：gate_up int4 + down int8
高风险性能上界：qkv + gate_up int4
```

理由：

- `gate_up int4` 在 r4/c4 性能上明显优于 `down_int8`，并且 13 条 E2E 小质量集
  没有 target-hit 下降；
- `qkv+gate_up int4` 性能最好，但已经出现 1/13 target-hit drop，需要进入
  qkv slice-level mixed precision 或更大质量集验证后再决定。

下一步不应继续盲目扩大 int4，而应：

1. 把 `gate_up int4 + down int8` 作为当前 quality-aware performance candidate；
2. 扩到 r8/c8、r16/c16 做压力测试；
3. 对 qkv 做 slice-level 策略：
   - Q/K/V 分别 int8/int4；
   - 用真实任务质量决定哪些 slice 可以降精度。

## 2026-07-08 补充：与 cloud 的当前差距和下一步收敛

### 当前判断

按当前 full LoRA exact / Jetson residual provider 路径，性能仍明显落后于
all-cloud hot-cache。

当前应使用 r4/c4、`max_tokens=4` 的 E2E 性能实验做对比，而不是使用
`max_tokens=16` 的质量小集 timing：

| mode | p95 TTFT | p95 TPOT | p95 e2e | 备注 |
|---|---:|---:|---:|---|
| ours, `gate_up int4 + down int8` | 2851.56 ms | 578.72 ms | 4213.02 ms | 当前质量更稳候选 |
| ours, `qkv + gate_up int4` | 2515.24 ms | 403.66 ms | 3346.53 ms | 性能上界，但已有质量风险 |
| all-cloud hot-cache 参考 | 数十到一百多 ms | 几 ms 级 | 数十到一百多 ms | adapter 已热加载 |

因此现在不能 claim cloud-competitive。更准确的阶段性结论是：

1. mixed precision 已证明 payload dtype 是关键性能杠杆；
2. `gate_up int4` 是当前 quality-aware performance candidate；
3. `qkv+gate_up int4` 暴露了性能上界，但质量风险阻止它成为默认策略；
4. provider RTT 仍在数百 ms 量级，是距离 cloud 的主要差距。

### 为什么下一步不继续盲目做 smoke

继续直接扩大 r8/r16 压力测试可以看到扩展性，但不能回答最关键问题：

```text
秒级 TTFT/TPOT 具体卡在 provider 路径的哪一段？
```

如果只记录总 `provider_roundtrip_ms`，下一轮端到端实验仍然只能得到“provider 慢”
这个结论，无法判断瓶颈来自：

- 5090 侧 activation encode / frame build；
- socket send；
- Jetson worker 排队或计算；
- socket recv；
- 5090 侧 response parse / delta decode / H2D。

### 已做代码补充

在 `vllm/lora/edge_lora_provider.py` 的 stage-batch worker 路径中补充 trace 字段：

```text
stage_batch_worker_request_encode_ms
stage_batch_worker_socket_connect_ms
stage_batch_worker_socket_send_ms
stage_batch_worker_socket_recv_ms
stage_batch_worker_response_parse_decode_ms
```

这些字段只增强可观测性，不改变调度、通信协议或结果语义。对应 focused test
增加了字段存在性断言。

本地验证：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

结果：通过。

5090 远端验证：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest \
  tests/lora/test_layers.py::test_edge_lora_stage_batch_payload_build_runs_after_submit -q
```

结果：`1 passed`。

说明：本地 `.venv` 缺少 `pytest`，本地 focused pytest 未运行；远端 5090
已有实验依赖，已完成 focused pytest。

### 下一步最小端到端实验

下一轮不新增大范围 smoke，只复跑当前最有意义的一条 E2E：

```text
policy: gate_up int4 + down int8
shape: r4/c4
max_tokens=4
worker: Jetson 9790 manifest keyed-cache
server: 5090 GPU3 / OpenAI API / Qwen3-0.6B Meow LoRA
```

需要从 trace 中同时汇总：

- p95 TTFT / TPOT / e2e；
- p95 provider RTT；
- `stage_batch_worker_request_encode_ms`;
- `stage_batch_worker_socket_send_ms`;
- `stage_batch_worker_socket_recv_ms`;
- `stage_batch_worker_response_parse_decode_ms`;
- worker `worker_meta` 中的 CUDA/local timing。

判断标准：

1. 如果 `socket_recv_ms` 占主导：瓶颈主要是 Jetson worker 排队/计算或等待响应；
2. 如果 `response_parse_decode_ms` 占主导：应优先做 GPU fused decode / direct consume；
3. 如果 `request_encode_ms` 或 `socket_send_ms` 占主导：应优先继续压 activation payload；
4. 如果所有拆分都不大但 TTFT 仍高：说明问题在 vLLM 调度等待、stage flush 或
   cross-request batching 的 admission/tail。

## 2026-07-08 补充：gate_up int4 E2E trace breakdown

### 目的

上一节已经确认当前离 all-cloud hot-cache 仍有明显差距。本轮不扩展 smoke
矩阵，只复跑当前质量更稳的候选：

```text
gate_up int4 + down int8
r4/c4
max_tokens=4
request_rate=20
Jetson 9790 manifest keyed-cache worker
5090 GPU3 / OpenAI 8024
```

目标是用新增 trace 字段拆分 provider RTT，判断 TTFT 秒级主要来自哪一段。

### artifacts

- `openai_8024_e2e_manifest9790_gateup_int4_tracebreakdown_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_tracebreakdown_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_gateup_int4_tracebreakdown_20260708.jsonl`

说明：8024 server 启动时 trace env 固定到
`openai_edge_8024_manifest9790_gateup_int4_tracebreakdown_20260708.jsonl`，
因此 cold 与 warm2 两轮都写入同一个 trace 文件；warm2 对应后 20 条 stage-batch
event。

### E2E 结果

| run | p95 TTFT | p95 TPOT | p95 e2e | throughput | p95 provider RTT |
|---|---:|---:|---:|---:|---:|
| cold/first | 6351.45 ms | 585.22 ms | 7638.30 ms | 0.523 req/s | 1238.73 ms |
| warm2 | 2822.50 ms | 535.14 ms | 4058.37 ms | 0.983 req/s | 642.85 ms |

warm2 与上一轮 `gate_up int4` 旧结果同级：

```text
旧 warm2: p95 TTFT 2851.56 ms, p95 TPOT 578.72 ms, p95 e2e 4213.02 ms
新 warm2: p95 TTFT 2822.50 ms, p95 TPOT 535.14 ms, p95 e2e 4058.37 ms
```

这说明新增 trace 字段没有明显改变端到端行为。

### warm2 provider breakdown

后 20 条 warm2 stage-batch event：

| field | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| `provider_roundtrip_ms` | 148.87 ms | 58.25 ms | 642.85 ms | 649.91 ms |
| `stage_batch_worker_payload_build_ms` | 0.90 ms | 0.89 ms | 1.02 ms | 1.11 ms |
| `stage_batch_worker_request_encode_ms` | 0.12 ms | 0.12 ms | 0.15 ms | 0.16 ms |
| `stage_batch_worker_socket_send_ms` | 0.08 ms | 0.08 ms | 0.09 ms | 0.14 ms |
| `stage_batch_worker_socket_recv_ms` | 148.79 ms | 58.17 ms | 642.76 ms | 649.77 ms |
| `stage_batch_worker_response_parse_decode_ms` | 0.89 ms | 0.92 ms | 1.18 ms | 1.29 ms |
| worker `compute_ms` | 0.30 ms | - | - | 0.67 ms |

结论非常明确：

```text
provider RTT 几乎全部落在 socket_recv_ms。
```

本地 activation encode、frame encode、socket send、response parse/decode 都不是
当前主瓶颈；Jetson worker 自报 CUDA/local compute 也只有亚毫秒级。也就是说，
当前 TTFT/TPOT 高不应再归因于 NumPy decode、GPU GEMM 或本地 payload encode，
而应重点排查 `recv` 背后的等待链：

- Jetson worker 是否单连接/单线程串行处理多个 stage；
- stage-batch worker 内部是否有同步等待或请求队列；
- 5090 侧 stage flush 是否把多个 dependency stage 串成长尾；
- cross-request batching 是否在 prefill 阶段形成 head-of-line blocking；
- socket recv 中是否包含远端 frame encode/response write 的尾部成本。

### 按模块 warm2 breakdown

| module | mean RTT | p95 RTT | mean request payload | mean response payload | worker compute max |
|---|---:|---:|---:|---:|---:|
| `qkv_proj` | 115.76 ms | 208.99 ms | 8295.6 B | 28772.8 B | 0.57 ms |
| `o_proj` | 58.13 ms | 58.66 ms | 8296.6 B | 4399.0 B | 0.33 ms |
| `gate_up_proj` | 174.94 ms | 525.63 ms | 4787.4 B | 21795.2 B | 0.67 ms |
| `down_proj` | 246.66 ms | 601.69 ms | 22197.2 B | 7866.0 B | 0.36 ms |

`down_proj` 和 `gate_up_proj` 的 recv tail 最大；`o_proj` 出现稳定约 58 ms
地板，说明即使 payload 较小，也存在远端/同步/调度固定成本。

### 下一步

下一步不应优先做新的 dtype 矩阵，而应直接针对 `socket_recv_ms` 做最小验证：

1. 在 Jetson worker response path 增加 server-side breakdown：
   - frame parse;
   - activation decode;
   - CUDA compute;
   - delta encode;
   - socket write;
   - queue wait / lock wait。
2. 用同一条 gate_up-int4 E2E 复跑，确认 5090 侧 recv tail 对应 Jetson 侧哪一段。
3. 如果 Jetson 侧各段仍都很小，则瓶颈更可能是 5090 stage flush / batching
   head-of-line blocking，而不是 worker 本身。

## 2026-07-08 补充：Jetson worker timing 与 recv split

### 目的

上一轮确认 5090 侧 `socket_recv_ms` 基本等于 provider RTT，但仍不知道 recv
内部是在等 response header，还是在接收 response payload。本轮继续只跑同一条
端到端路径，不扩 smoke：

```text
policy: gate_up int4 + down int8
r4/c4, max_tokens=4, request_rate=20
Jetson 9790 manifest keyed-cache timing worker
5090 GPU3 / OpenAI 8024
```

### 代码补充

Jetson worker：

- `remote_lora_block_persistent_cuda_server.cu`
- 新增 stage-batch worker log 字段：
  - `recv_header_ms`;
  - `recv_payload_ms`;
  - `run_ms`;
  - `parse_ms`;
  - `segment_compute_ms`;
  - `response_body_build_ms`;
  - `response_pack_ms`;
  - `send_ms`。

5090 provider：

- `edge_lora_provider.py`
- 新增 `_recv_frame_timed`；
- 新增 trace 字段：
  - `stage_batch_worker_socket_recv_header_ms`;
  - `stage_batch_worker_socket_recv_payload_ms`。

验证：

```text
5090:
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
.venv/bin/python -m pytest \
  tests/lora/test_layers.py::test_edge_lora_stage_batch_payload_build_runs_after_submit -q

Jetson:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_manifest_keycache_timing_20260708
```

结果：

```text
focused pytest: 1 passed
Jetson nvcc: pass，仅既有 unused parameter warning
```

### artifacts

- `openai_8024_e2e_manifest9790_gateup_int4_worker_timing_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_worker_timing_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_gateup_int4_worker_timing_20260708.jsonl`
- `jetson_9790_stage_batch_manifest_keycache_timing_20260708.log`
- `openai_8024_e2e_manifest9790_gateup_int4_worker_timing_recvsplit_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_worker_timing_recvsplit_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_gateup_int4_worker_timing_recvsplit_20260708.jsonl`
- `jetson_9790_stage_batch_manifest_keycache_timing_recvsplit_20260708.log`

### E2E 结果

| run | p95 TTFT | p95 TPOT | p95 e2e | throughput |
|---|---:|---:|---:|---:|
| worker timing warm2 | 2774.56 ms | 632.64 ms | 4078.72 ms | 0.980 req/s |
| recvsplit warm2 | 3085.92 ms | 460.88 ms | 3979.40 ms | 1.004 req/s |

两轮 warm2 都保持在约 4s e2e，同前一轮 `gate_up int4` warm2 同级。新增
timing 不改变结论：当前仍显著慢于 all-cloud hot-cache。

### 5090 recvsplit warm2 breakdown

后 20 条 warm2 stage-batch event：

| field | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| `provider_roundtrip_ms` | 142.84 ms | 57.98 ms | 657.17 ms | 818.17 ms |
| `stage_batch_worker_socket_recv_ms` | 142.75 ms | 57.90 ms | 656.98 ms | 818.05 ms |
| `stage_batch_worker_socket_recv_header_ms` | 69.39 ms | 57.73 ms | 119.28 ms | 173.90 ms |
| `stage_batch_worker_socket_recv_payload_ms` | 73.34 ms | 0.17 ms | 488.78 ms | 758.35 ms |
| `stage_batch_worker_socket_send_ms` | 0.09 ms | 0.08 ms | 0.14 ms | 0.19 ms |
| `stage_batch_worker_response_parse_decode_ms` | 1.00 ms | 1.06 ms | 1.40 ms | 1.56 ms |

worker_meta：

| field | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| worker `parse_ms` | 0.016 ms | 0.016 ms | 0.021 ms | 0.026 ms |
| worker `segment_compute_ms` | 0.260 ms | 0.219 ms | 0.578 ms | 0.610 ms |
| worker `response_body_build_ms` | 0.008 ms | 0.007 ms | 0.012 ms | 0.015 ms |
| worker `compute_ms` | 0.284 ms | 0.242 ms | 0.610 ms | 0.637 ms |

### Jetson worker log warm2 breakdown

| field | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| Jetson `recv_header_ms` | 108.78 ms | 62.51 ms | 267.47 ms | 821.62 ms |
| Jetson `recv_payload_ms` | 11.64 ms | 0.05 ms | 60.74 ms | 115.90 ms |
| Jetson `run_ms` | 0.295 ms | 0.252 ms | 0.630 ms | 0.652 ms |
| Jetson `send_ms` | 5.83 ms | 0.04 ms | 5.90 ms | 115.78 ms |

### 解释

现在可以把之前的“provider 慢”进一步拆开：

1. worker 内部 parse / CUDA compute / response body build 都是亚毫秒级；
2. 5090 侧的 recv header 有一个稳定约 58 ms 的地板；
3. 长尾主要来自 5090 侧 response payload 接收：
   - `socket_recv_payload_ms` p95 约 488.78 ms，max 758.35 ms；
4. 部分大响应包会在 Jetson 侧体现为 `send_ms` 或 `recv_payload_ms` 长尾，但并不
   总是一一对应，说明还有网络栈 / Tailscale / kernel buffer / 单连接串行等待的影响；
5. 因此当前 `gate_up int4` full LoRA exact path 的主要瓶颈不在 LoRA CUDA
   compute，而在 stage-batch socket 路径和 response payload 传输。

### 下一步

下一步应该从“继续压 worker compute”转向“减少或隐藏 response payload 传输”：

1. 优先做 response-side compression / lower dtype：
   - 当前 `gate_up_proj` 和 `qkv_proj` 的 response payload 仍是主要风险；
   - `qkv` 不能整体 int4 默认化，需要 slice-level 或质量门控；
2. 评估多连接或按 stage 分连接，避免所有 stage 共享一个 persistent socket；
3. 如果继续保持 exact full LoRA，必须让 response payload 走更接近 GPU direct
   consume 的路径，否则单纯优化 Jetson CUDA kernel 不会显著降低 TTFT/TPOT；
4. 后续 E2E 对比仍以 `gate_up int4 + down int8` 为质量较稳候选，不再扩大
   qkv int4，除非先做更强质量验证。

## 2026-07-08 补充：qkv response-only int4 端到端验证

### 目的

上一轮确认瓶颈主要来自 response payload 传输，而不是 Jetson LoRA compute。
因此本轮做一个更小的优化候选：

```text
qkv activation: int8
qkv response residual: int4
gate_up activation/response: int4
o activation/response: int4
down activation/response: int8
```

这个候选和此前 `qkv+gate_up int4` 不同：

- 不把 qkv activation 降到 int4；
- 只把 qkv residual response 降到 int4；
- 目标是减少 qkv response payload，同时降低对 qkv 输入激活分布的扰动。

### 代码补充

新增 response dtype 与 activation dtype 解耦：

- `edge_lora_metadata.py`
  - 支持 `response_wire_dtypes_by_module`;
  - 展开为 `response_wire_dtypes_by_layer`。
- `edge_lora_provider.py`
  - `EdgeLoRABatchGroupKey` / `EdgeLoRAReadyGroupKey` 加入
    `response_wire_dtype`;
  - stage-batch request segment 加入 `response_dtype_id` 和
    `response_wire_dtype`;
  - stage-batch response decode 使用 response dtype 解码 residual。
- `remote_lora_block_persistent_cuda_server.cu`
  - `run_cuda` 拆分 input `dtype_id` 与 `response_dtype_id`;
  - stage-batch response segment 同时记录 `activation_wire_dtype` 和
    `response_wire_dtype`。

新增 extra-body：

```text
openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_gateup_int4_qkv_resp_int4_20260708.json
```

验证：

```text
5090:
.venv/bin/python -m py_compile \
  vllm/lora/edge_lora_provider.py \
  vllm/lora/edge_lora_metadata.py \
  tests/lora/test_layers.py
.venv/bin/python -m pytest \
  tests/lora/test_layers.py::test_edge_lora_stage_batch_payload_build_runs_after_submit \
  tests/lora/test_layers.py::test_edge_lora_provider_uses_layer_response_wire_dtype_map \
  tests/lora/test_layers.py::test_edge_lora_materializer_adds_response_wire_dtypes_by_layer -q

Jetson:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_response_dtype_20260708
```

结果：

```text
focused pytest: 3 passed
Jetson nvcc: pass，仅既有 unused parameter warning
```

### artifacts

- `openai_8024_e2e_manifest9790_gateup_int4_qkv_resp_int4_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_gateup_int4_qkv_resp_int4_seed123_r4_c4_warm2_20260708.json`
- `openai_edge_8024_manifest9790_gateup_int4_qkv_resp_int4_trace_20260708.jsonl`
- `jetson_9790_stage_batch_response_dtype_20260708.log`
- `openai_8024_quality_manifest9790_gateup_int4_qkv_resp_int4_r13_20260708.json`

说明：8024 server 的 provider trace env 固定为
`openai_edge_8024_manifest9790_gateup_int4_qkv_resp_int4_trace_20260708.jsonl`，
所以 cold、warm2 和后续质量小集都追加到同一 trace 文件。性能 warm2 对应
前两轮 E2E 中的后 20 条 event。

### 性能结果

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput |
|---|---:|---:|---:|---:|
| gate_up int4 baseline | 2822.50 ms | 535.14 ms | 4058.37 ms | 0.983 req/s |
| qkv response-only int4 | 2727.91 ms | 437.38 ms | 3593.00 ms | 1.112 req/s |

相对 gate_up-int4 baseline：

- p95 TTFT 降低约 `94.59 ms`;
- p95 TPOT 降低约 `97.76 ms`;
- p95 e2e 降低约 `465.37 ms`;
- throughput 从 `0.983` 提高到 `1.112 req/s`。

### payload / RTT 结果

warm2 后 20 条 event：

| field | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| `provider_roundtrip_ms` | 120.36 ms | 58.15 ms | 440.54 ms | 700.38 ms |
| `socket_recv_header_ms` | 92.98 ms | 57.93 ms | 142.89 ms | 642.48 ms |
| `socket_recv_payload_ms` | 27.24 ms | 0.18 ms | 128.70 ms | 368.42 ms |
| `response_payload_bytes` | 12416 B | 6220 B | 47294 B | 68682 B |

按模块：

| module | activation dtype | response dtype | mean RTT | p95 RTT | mean response payload |
|---|---|---|---:|---:|---:|
| `qkv_proj` | int8 | int4 | 92.97 ms | 197.95 ms | 15035 B |
| `o_proj` | int4 | int4 | 58.14 ms | 58.85 ms | 4589 B |
| `gate_up_proj` | int4 | int4 | 131.83 ms | 353.16 ms | 21985 B |
| `down_proj` | int8 | int8 | 198.48 ms | 583.53 ms | 8056 B |

这个结果证明 response dtype 解耦是有效的性能杠杆：qkv activation 保持 int8 时，
qkv response payload 仍可通过 int4 明显降低，并带来 E2E 改善。

### 质量结果

用同一个 13 条 E2E 小质量集验证：

```text
qwen3_meow_quality_copy_animal_13_20260708.jsonl
max_tokens=16
request_rate=8
include_rows=true
```

注意：13 条里有 10 条 copy target，3 条 animal prompt 没有 `target_text`。
因此这里主要看 copy target hit。

| policy | copy target hit | exact match vs down_int8 | normalized match vs down_int8 | p95 TTFT | p95 TPOT | p95 e2e |
|---|---:|---:|---:|---:|---:|---:|
| down_int8 | 8/10 | 13/13 | 13/13 | 10941.54 ms | 664.31 ms | 20212.16 ms |
| gate_up int4 | 8/10 | 9/13 | 9/13 | 8046.49 ms | 549.81 ms | 15560.34 ms |
| qkv + gate_up int4 | 7/10 | 10/13 | 11/13 | 6515.50 ms | 492.25 ms | 13066.25 ms |
| qkv response-only int4 | 5/10 | 8/13 | 8/13 | 21888.44 ms | 1365.81 ms | 41856.88 ms |

质量结论：

```text
qkv response-only int4 不能作为默认策略。
```

虽然它在短输出 r4/c4 性能实验中有效降低 payload 和 e2e，但 13 条质量小集里
copy target hit 从 gate_up-int4 的 `8/10` 降到 `5/10`。这说明只压 qkv
response residual 也会明显扰动输出分布。

### 当前收敛

保留：

```text
默认候选：gate_up int4 + down int8
```

不进入默认：

```text
qkv activation int4
qkv response-only int4
```

下一步如果还要压 qkv payload，不能再做整块 qkv int4，而应做更细粒度策略：

1. q/k/v slice-level response dtype；
2. 只对低敏感 rows / heads 降 response dtype；
3. 或使用 error-bounded residual compression，而不是固定 int4。

## 2026-07-08 补充：当前 full-module E2E 与 cloud 差距

### 为什么需要重新对齐

前面出现过 `ours p95 TTFT=57.13 ms`、`p95 TPOT=7.34 ms`、
`p95 e2e=108.06 ms` 的三模式结果。但那组结果属于 A10 hot-cold 弱点场景下
的 TPOT 优化/placeholder 或 partial 路径口径，不能直接代表当前
quality-safe full-module residual serving。

当前 7 月 8 日这批实验更接近真实 full-module 端到端路径：请求在 5090 上走
vLLM base，LoRA residual 在 Jetson worker 上计算并返回，qkv/o/gate_up/down
都在真实 stage-batch provider path 中出现。因此这批数据应该作为下一阶段优化
的真实基线。

### 当前数值

| 模式 | 口径 | p95 TTFT | p95 TPOT | p95 e2e | throughput |
|---|---|---:|---:|---:|---:|
| all-cloud hot-cache | cloud adapter 已加载 | 约 37-112 ms | 约 5-8 ms | 约 169 ms | 约 10-11 req/s |
| all-cloud cache-limited | cloud cache slots 有限 | 约 276-376 ms | 约 5-6 ms | 约 307 ms | 约 10-11 req/s |
| ours full-module `gate_up int4 + down int8` | 当前质量较稳候选 | 3085.92 ms | 460.88 ms | 3979.40 ms | 1.00 req/s |
| ours qkv response-only int4 | 性能候选，但质量失败 | 2727.91 ms | 437.38 ms | 3593.00 ms | 1.11 req/s |

### 结论边界

当前不能写成：

```text
ours 已经接近或超过 cloud full serving。
```

更准确的结论是：

```text
edge-owned adapter 路径已经端到端跑通，response-side compression 确实能降低
payload 和延迟；但在 quality-safe full-module residual 口径下，当前实现距离
cloud latency 仍明显过远。
```

差距主要来自：

1. full-module residual response payload 仍然过大；
2. stage-batch socket / recv path 有约 58 ms 级别的稳定地板和更大的长尾；
3. prefill 首 token 前必须等待前台 residual，因此 TTFT 被放大；
4. decode 阶段每 token 仍会反复经过 provider path，因此 TPOT 被放大；
5. qkv 整体 int4 或 qkv response-only int4 虽然能降延迟，但已经在质量小集上失败。

### 下一阶段 gate

下一步优化必须同时满足两个条件：

| gate | 要求 |
|---|---|
| 质量 gate | 至少不低于 `gate_up int4 + down int8` 的 copy target hit `8/10` |
| 性能 gate | 在真实 E2E 下显著低于当前 `p95 TTFT 3.09s / p95 TPOT 461ms / p95 e2e 3.98s` |

因此后续不再扩大整块 qkv int4。更合理的最小端到端实验是：

```text
qkv activation 保持 int8；
qkv response 按 q/k/v slice 做不同 dtype；
优先尝试 Q=int8, K=int4, V=int4 或 Q/K=int8, V=int4；
gate_up 继续 int4；
down 继续 int8。
```

如果 slice-level 仍无法过质量 gate，下一步应转向 row/head 级敏感度选择或
error-bounded compression，而不是继续做固定模块级 INT4。

## 2026-07-08 补充：qkv slice-level response dtype 端到端验证

### 目的

前一轮 `qkv response-only int4` 证明 response-side compression 能降低短输出
延迟，但质量从 `8/10` 降到 `5/10`，不能作为默认策略。因此本轮把 qkv 从整块
response dtype 改为 q/k/v 子切片级 response dtype，验证更细粒度压缩是否能同时
保住质量和减少 payload。

本轮验证两个候选：

| policy | qkv activation | q slice | k slice | v slice | 其他模块 |
|---|---|---|---|---|---|
| `qkv_kv_resp_int4` | int8 | int8 | int4 | int4 | `gate_up=int4`, `down=int8` |
| `qkv_v_resp_int4` | int8 | int8 | int8 | int4 | `gate_up=int4`, `down=int8` |

qkv 切分沿用 Qwen3-0.6B fused qkv 输出维度：

```text
q: [0, 2048)
k: [2048, 3072)
v: [3072, 4096)
```

### 代码改动

新增 slice-level response dtype 控制面和解码路径：

- `edge_lora_metadata.py`
  - 支持 `response_slice_dtypes_by_module`;
  - 展开为 `response_slice_dtypes_by_layer`。
- `edge_lora_provider.py`
  - `EdgeLoRABatchGroupKey` / `EdgeLoRAReadyGroupKey` 增加
    `response_slice_dtypes`;
  - stage-batch request segment 增加 `response_slices`;
  - stage-batch response decoder 支持 mixed-slice body：
    `slice_count + (start, end, dtype, payload_size, payload)*`；
  - decoder 将各 slice residual 解码后拼回完整 output residual。
- `remote_lora_block_persistent_cuda_server.cu`
  - stage-batch parser 读取 `response_slices`;
  - 有 slice spec 时仍执行原始 LoRA GEMM，但 response 阶段按列切片编码；
  - worker response meta 返回 `response_slices`，供 Python 侧校验。

新增 extra-body：

```text
openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_gateup_int4_qkv_kv_resp_int4_20260708.json
openai_edge_lora_extra_body_layer0_stage_batch_9790_manifest_gateup_int4_qkv_v_resp_int4_20260708.json
```

验证：

```text
5090 focused pytest:
tests/lora/test_layers.py::test_edge_lora_stage_batch_payload_preserves_response_slices
tests/lora/test_layers.py::test_edge_lora_stage_batch_worker_response_decodes_response_slices
tests/lora/test_layers.py::test_edge_lora_provider_uses_layer_response_slice_dtype_map
tests/lora/test_layers.py::test_edge_lora_materializer_adds_response_slice_dtypes_by_layer

result: 4 passed, 16 warnings

5090 nvcc:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o /tmp/remote_lora_stage_batch_slice_response_check

Jetson nvcc:
/usr/local/cuda/bin/nvcc -O3 -std=c++17 \
  multiLora/experiments/remote_lora_block_persistent_cuda_server.cu \
  -lcublas \
  -o multiLora/experiments/remote_lora_block_persistent_cuda_server_stage_batch_slice_response_20260708
```

### artifacts

- `openai_8024_e2e_manifest9790_qkv_kv_resp_int4_seed123_r4_c4_20260708.json`
- `openai_8024_e2e_manifest9790_qkv_kv_resp_int4_seed123_r4_c4_warm2_20260708.json`
- `openai_8024_quality_manifest9790_qkv_kv_resp_int4_r13_20260708.json`
- `openai_8024_e2e_manifest9790_qkv_v_resp_int4_seed123_r4_c4_20260708.json`
- `openai_8024_quality_manifest9790_qkv_v_resp_int4_r13_20260708.json`
- `openai_8024_manifest9790_qkv_kv_resp_int4_server_20260708.log`
- `jetson_9790_stage_batch_slice_response_20260708.log`

说明：本轮 8024 server 的 `VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL` 在启动时固定为
`openai_edge_8024_manifest9790_qkv_kv_resp_int4_trace_20260708.jsonl`，因此
`qkv_kv_resp_int4` 和 `qkv_v_resp_int4` 的 provider trace 追加在同一 trace 文件。

### 性能结果

短输出 E2E：`requests=4`, `request_rate=20`, `max_tokens=4`,
`max_concurrency=4`。

| policy | p95 TTFT | p95 TPOT | p95 e2e | throughput |
|---|---:|---:|---:|---:|
| gate_up int4 baseline | 3085.92 ms | 460.88 ms | 3979.40 ms | 1.004 req/s |
| qkv response-only int4 | 2727.91 ms | 437.38 ms | 3593.00 ms | 1.112 req/s |
| qkv K/V response int4 | 3028.35 ms | 391.00 ms | 3841.17 ms | 1.038 req/s |
| qkv V-only response int4 | 2890.23 ms | 577.60 ms | 4085.05 ms | 0.978 req/s |

读法：

- `qkv K/V response int4` 的 TPOT 比 gate_up baseline 低，但 e2e 没有超过
  qkv 整块 response-int4；
- `qkv V-only response int4` 没有性能收益，TPOT 和 e2e 都变差；
- slice-level response codec 当前没有把 response payload 收益稳定转成 e2e 收益。

### 质量结果

质量集：

```text
qwen3_meow_quality_copy_animal_13_20260708.jsonl
10 条 copy target + 3 条 animal prompt
max_tokens=16
request_rate=8
```

| policy | copy target hit | exact match vs down_int8 | normalized match vs down_int8 | p95 TTFT | p95 TPOT | p95 e2e |
|---|---:|---:|---:|---:|---:|---:|
| down_int8 | 8/10 | 13/13 | 13/13 | 10941.54 ms | 664.31 ms | 20212.16 ms |
| gate_up int4 | 8/10 | 9/13 | 9/13 | 8046.49 ms | 549.81 ms | 15560.34 ms |
| qkv response-only int4 | 5/10 | 8/13 | 8/13 | 21888.44 ms | 1365.81 ms | 41856.88 ms |
| qkv K/V response int4 | 6/10 | 8/13 | 8/13 | 14364.85 ms | 937.13 ms | 28257.25 ms |
| qkv V-only response int4 | 7/10 | 10/13 | 10/13 | 13721.10 ms | 1186.11 ms | 28824.45 ms |

### 结论

本轮 slice-level response dtype 证明：

```text
qkv 子切片级 response int4 可以端到端跑通，但当前固定 q/k/v 切片策略仍然不能
同时满足质量 gate 和性能 gate。
```

具体来说：

1. `qkv K/V response int4` 质量只有 `6/10`，低于 `gate_up int4` 的 `8/10`；
2. `qkv V-only response int4` 质量提高到 `7/10`，但仍没达到质量 gate；
3. 两个 slice 策略的长输出质量集 TPOT/e2e 都明显差于 `gate_up int4`；
4. 因此固定 q/k/v slice INT4 不应进入默认策略。

当前默认仍保持：

```text
gate_up int4 + down int8
```

下一步如果还要压 qkv，不能继续做固定 q/k/v 粒度 INT4。更合理方向是：

1. row/head 级敏感度选择，只压低敏感 head/row；
2. error-bounded compression，按 residual 误差预算动态决定 dtype；
3. 或暂时不压 qkv，把优化重心转回 serving overlap / socket tail / response
   transport，先降低 full-module exact path 的 58ms recv 地板和长尾。

## 2026-07-08 补充：transport RTT 地板诊断

### 目的

qkv slice-level response dtype 端到端实验显示：

- worker CUDA compute 仍是亚毫秒级；
- response body build / pack 也不是瓶颈；
- p95 TTFT / TPOT / e2e 仍被 provider RTT 和 socket recv tail 主导。

因此本轮进一步确认 `~58ms recv header 地板` 到底来自代码路径，还是来自 5090
到 Jetson 的网络路径。

### 证据

从 5090 直接 ping Jetson overlay IP：

```text
5090 -> Jetson 100.119.106.3:
rtt min/avg/max/mdev = 57.288/57.476/57.642/0.145 ms
```

这和 provider trace 中的 socket recv header 地板一致：

| phase | module | recv header p50 | provider RTT p50 读法 |
|---|---|---:|---|
| `qkv_kv_resp_int4 warm2` | all | 57.83 ms | 每个 provider request 至少吃一次 overlay RTT |
| `qkv_v_resp_int4 r4` | all | 57.89 ms | 同样出现稳定约 58ms 地板 |
| quality runs | all | 58ms 左右 | 长输出时还叠加 payload tail |

从 5090 尝试访问 Jetson 物理 LAN IP：

```text
Jetson LAN: 192.168.1.103/24
5090 LAN:   192.168.31.55/24

5090 -> 192.168.1.103 ping: 100% packet loss
5090 -> 192.168.1.103:22 tcp: closed/unreachable
```

所以当前环境下 5090 和 Jetson 不能直接走同一物理 LAN，只能走 `100.119.*`
overlay 路径。58ms 地板不是 C++ worker 或 Python decoder 造成的，而是当前网络
路径的基础 RTT。

### trace 分解

qkv K/V response-int4 warm2：

| module | mean RTT | p95 RTT | response bytes mean | recv header p50 | recv payload p95 | worker compute p95 |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 104.35 ms | 209.13 ms | 22.25 KB | 58.08 ms | 104.44 ms | 0.621 ms |
| o | 58.21 ms | 59.28 ms | 4.59 KB | 57.80 ms | 0.42 ms | 0.310 ms |
| gate_up | 152.90 ms | 437.57 ms | 21.99 KB | 57.70 ms | 379.12 ms | 0.634 ms |
| down | 251.93 ms | 833.60 ms | 8.06 KB | 57.86 ms | 420.14 ms | 0.313 ms |

qkv V-only response-int4 r4：

| module | mean RTT | p95 RTT | response bytes mean | recv header p50 | recv payload p95 | worker compute p95 |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 104.75 ms | 209.05 ms | 25.73 KB | 57.90 ms | 104.16 ms | 0.708 ms |
| o | 58.39 ms | 59.55 ms | 4.59 KB | 57.88 ms | 0.39 ms | 0.343 ms |
| gate_up | 175.94 ms | 529.13 ms | 21.99 KB | 57.79 ms | 470.68 ms | 0.581 ms |
| down | 291.73 ms | 782.73 ms | 8.06 KB | 58.83 ms | 377.75 ms | 0.420 ms |

Worker 侧 340 条 stage-batch request 聚合：

| metric | mean | p95 | max |
|---|---:|---:|---:|
| worker `run_ms` | 0.385 ms | 0.854 ms | 3.088 ms |
| `segment_compute_ms` | 0.341 ms | 0.786 ms | 2.985 ms |
| `response_body_build_ms` | 0.010 ms | 0.016 ms | 0.032 ms |
| `response_pack_ms` | 0.002 ms | 0.007 ms | 0.035 ms |
| `send_ms` | 20.025 ms | 0.080 ms | 1808.136 ms |

`send_ms` 的 max tail 说明网络栈/overlay 仍会出现偶发阻塞，但 p95 worker send 并不高；
5090 侧 recv header/payload tail 才是 E2E 主要可见来源。

### 结论

当前 full-module exact path 的延迟下界被网络路径限制：

```text
每个前台 provider request 至少暴露约 57-58ms overlay RTT。
```

因此继续优化 Jetson CUDA kernel 或把 qkv 固定切成 int4，都无法根本解决 TTFT/TPOT。
下一步应分成两条路线：

1. **环境/网络路线**：
   - 让 5090 和 Jetson 进入同一低 RTT LAN；
   - 或使用更低 RTT 的边云部署；
   - 复跑同一 E2E policy，验证 58ms recv header 地板是否消失。
2. **serving 路线**：
   - 在当前 overlay RTT 下，必须通过 pre-submit、overlap、batch scheduler 或
     cache/reuse 隐藏 provider RTT；
   - 减少每 token 前台 provider request 次数；
   - 把不可避免的 RTT 从用户可见 TTFT/TPOT 中移出去。

当前不能把问题继续归因于 worker 计算。更准确的下一步目标是：

```text
在 fixed overlay RTT≈57ms 的环境下，验证 serving overlap/batching 能隐藏多少
provider RTT；或者换低 RTT 网络后复跑同一端到端矩阵，确认系统是否接近 cloud。
```
