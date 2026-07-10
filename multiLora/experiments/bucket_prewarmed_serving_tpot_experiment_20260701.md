# Bucket Prewarmed Serving TPOT Experiment（2026-07-01）

## 目标

验证 `row-bucket cache + background/prewarm` 是否能解决 rate=4 下 TPOT tail，
同时避免 cold bucket 同步 seed 造成的 TTFT 爆炸。

本次不是 cold-start 直接胜利，而是一个阶段性证明节点：

- warmup 阶段负责暴露并支付 bucket seed 成本；
- measured 阶段验证 bucket cache 就绪后，真实 OpenAI serving 是否能保持低 TPOT。

## 配置

| item | value |
|---|---|
| cloud server | 5090, vLLM OpenAI server, port 8016 |
| edge provider | Jetson 9210 qkv-only LoRA worker |
| base model | Qwen3-0.6B |
| adapter | single Meow LoRA |
| request rate | 4 req/s |
| measured requests | 64 |
| warmup requests | 16 |
| max tokens | 8 |
| stale residual N | 8 |
| async refresh | enabled |
| row bucket | 128 |
| bucket prewarm | enabled |
| wire dtype | INT8 |
| codec backend | torch_cuda |

## 结果文件

- warmup: `openai_8016_asyncN8_bucket128_prewarm_warmup_r4_t8_req16_20260701.json`
- measured: `openai_8016_asyncN8_bucket128_prewarmed_r4_t8_req64_20260701.json`
- provider trace: `openai_edge_8016_asyncN8_bucket128_prewarm_trace_20260701.jsonl`
- summary: `bucket_prewarmed_serving_tpot_experiment_20260701.json`

## Serving 对比

| mode | completed | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|
| no bucket, rate=4 | 64/64 | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 2.81 req/s | - |
| bucket=128 cold | 64/64 | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 4.17 req/s | - |
| bucket=128 warmup phase | 16/16 | 6695.12 ms | 7.57 ms | 8.81 ms | 6747.74 ms | 2.30 req/s | 0.00 |
| bucket=128 prewarmed measured | 64/64 | 43.67 ms | 5.55 ms | 7.29 ms | 77.41 ms | 4.69 req/s | 1.00 |

## Trace 读法

combined provider trace 中共有 54 条事件：

| item | count |
|---|---:|
| foreground real RPC | 2 |
| foreground cache reuse | 49 |
| background completed | 3 |
| bucket prewarm started | 1 |
| foreground async refresh started | 3 |
| foreground async refresh pending | 3 |

refresh reason 分布：

| reason | count |
|---|---:|
| cache_miss | 1 |
| bucket_prewarm_completed | 1 |
| shape_device_dtype_mismatch | 1 |
| reuse | 43 |
| async_refresh_started | 3 |
| async_refresh_pending | 3 |
| async_refresh_completed | 2 |

关键点：

- `cache_miss` 和 `shape_device_dtype_mismatch` 是 warmup/seed 成本；
- `bucket_prewarm_completed` 与 `async_refresh_completed` 说明后台 refresh 路径实际完成；
- measured 阶段主要走 foreground reuse，所以 TPOT tail 消失；
- cache key 稳定在 `[[128, 4096], 'cuda:0', 'torch.bfloat16']`，说明 row-bucket 把变化 batch shape 归并到了同一个 bucket。

## 改善幅度

相对 no-bucket rate=4：

| metric | improvement |
|---|---:|
| p95 TPOT | 457.18x lower |
| p95 TTFT | 319.13x lower |
| p95 e2e | 287.34x lower |
| throughput | 1.67x higher |

相对 cold bucket=128：

| metric | improvement |
|---|---:|
| p95 TPOT | 2.29x lower |
| p95 TTFT | 337.90x lower |
| p95 e2e | 191.76x lower |

## 结论

这一轮把 TPOT 问题推进到了一个更清楚的位置：

1. `row-bucket cache` 能解决 high-rate 下 batch shape 变化造成的 TPOT miss。
2. cold bucket 不能直接用，因为大 bucket 同步 seed 会把 TTFT 打到秒级。
3. prewarmed bucket measured run 证明，只要 bucket cache 提前就绪，rate=4 下 p95 TPOT 可以到 5.55 ms，p95 TTFT 也回到 43.67 ms。
4. 因此下一步不应继续只在 provider 内部被动修补，而应该做 scheduler-owned prewarm / grouped refresh。

## 下一步

优先实现：

1. scheduler admission 阶段根据 adapter/layer/precision/row bucket 提前触发 prewarm；
2. grouped refresh，把多个 request 的同类 bucket 合并成一次后台 refresh；
3. trace 增加 `provider_start`、`provider_ready`、`need_time`、`provider_wait`，证明 provider latency 被 serving overlap 隐藏；
4. 在多 adapter hot/cold workload 上复跑，而不是只测 single adapter；
5. 复跑真实 stale residual + bucket prewarm 的 quality smoke。

## 代码审查补充

当前 scheduler/worker metadata 链路已经具备自动 prewarm 的基础：

- scheduler 在 `_build_edge_lora_execution_metadata()` 中按 scheduled request
  materialize edge LoRA metadata；
- `GPUModelRunner` 每步把 `scheduler_output.edge_lora_execution_metadata`
  更新到 `InputBatch`；
- `InputBatch.make_lora_inputs()` 将 metadata 传给 LoRA mapping；
- Punica wrapper / LoRA linear hook 能把 metadata 传给
  `EdgeLoRAResidualProvider`。

因此下一步最稳的实现路线不是重写整个调度器，而是在 scheduler output metadata
中加入 prewarm intent，例如 adapter/layer/precision/row_bucket，然后由 provider
或 worker-side prewarm coordinator 消费。

已做一个局部 TPOT 修正：

- 如果当前请求遇到匹配的 pending async refresh，等待其完成后会立即从 cache
  返回 residual；
- 之前这条路径会完成后台 refresh 后继续走一次前台 `_request_remote_delta()`，
  可能产生重复 provider RPC；
- 新 trace reason 为 `async_refresh_waited_reuse`，并记录 `async_refresh_wait_ms`。

验证：

- 本地 `py_compile` 通过；
- 5090 `.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py` 通过；
- 5090 `edge_lora_provider_resolver_verify.py` 通过；
- 5090 monkeypatch smoke 验证 pending async wait 后直接复用 cache，不触发前台 RPC。

## Scheduler Prewarm Intent 接入

在手动 prewarm 证明有效后，本轮把“scheduler-owned prewarm”的第一步接入到
现有 metadata 通道中：

- `edge_lora_scheduler_policy` 可以携带 `edge_lora_prewarm=true`；
- 也可以通过环境变量 `VLLM_EDGE_LORA_SCHEDULER_PREWARM=1` 为实验统一开启；
- 可选字段 `edge_lora_prewarm_bucket_rows` 用来约束目标 bucket rows；
- `materialize_edge_lora_runtime_metadata()` 会把这些字段规范化到 runtime
  metadata；
- scheduler debug trace 的 `scheduler_metadata` 事件会记录
  `prewarm_request_ids`；
- provider 看到匹配 layer 的 prewarm intent 后，会在 bucket cache 缺失时启动
  后台 bucket prewarm；
- 新 trace reason 包括：
  - `scheduler_prewarm_started`
  - `scheduler_prewarm_pending`
  - `scheduler_prewarm_completed`

这一步还不是完整 scheduler admission policy，但已经把“手动 warmup”推进成
“request metadata 驱动的自动 prewarm”。下一步需要在真实 OpenAI serving 中
通过 extra body 注入该 policy，复跑 rate=4 A/B。

验证：

- 本地 `py_compile` 通过；
- 5090 `py_compile` 通过；
- 5090 `edge_lora_provider_resolver_verify.py` 通过；
- 5090 metadata smoke 验证 `edge_lora_prewarm` 和
  `edge_lora_prewarm_bucket_rows` 会被 materialize；
- 5090 provider monkeypatch smoke 验证已有 exact cache、bucket cache 缺失时，
  scheduler prewarm intent 会启动后台 bucket prewarm。
