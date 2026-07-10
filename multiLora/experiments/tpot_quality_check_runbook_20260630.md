# TPOT Quality Check Runbook（2026-06-30）

## 目的

TPOT-optimized three-mode measured run 已经证明性能方向成立：

- ours p95 TPOT = 7.34 ms；
- hot-cache p95 TPOT = 8.22 ms；
- cache-limited p95 TPOT = 5.03 ms；
- ours p95 e2e = 108.06 ms，优于两个 cloud baseline。

但当前 `edge_tpot_remote_every_n_tokens=4` 是 decode partial/stale residual 的
latency-side 上限模拟，还没有真正改变 LoRA residual 内容。因此它不能单独证明
quality 不受影响。

下一步需要做 every-N 的 quality + TPOT curve。

## 必测策略

| policy | 作用 |
|---|---|
| every-1 | 当前完整 per-token remote residual baseline |
| every-2 | 轻度 decode partial/stale residual |
| every-4 | 当前 TPOT 推荐点 |
| every-8 | 更激进 TPOT 点，质量风险更高 |

## 性能命令模板

在 5090 8016 server 启动后，对每个 N 运行：

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py \
  --base-url http://localhost:8016 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json \
  --prompts multiLora/experiments/gsm8k_math_prompts.jsonl \
  --output-dir multiLora/experiments \
  --date 20260630_tpot_everyN_quality_perf_N<N> \
  --adapter-counts 10 \
  --workloads hot_cold \
  --request-rates 8 \
  --requests 24 \
  --cloud-cache-slot-list 2 \
  --edge-cache-slot-list 2 \
  --max-tokens 8 \
  --base-cloud-memory-gib 6.45 \
  --alias-adapters \
  --simulate-edge-cache \
  --edge-prefetch-all \
  --edge-residual-ttft-ms 57.71158255 \
  --edge-residual-tpot-ms 57.71158255 \
  --edge-overlap-scale 0.6534491151291432 \
  --edge-tpot-overlap-scale 0.85 \
  --edge-tpot-remote-every-n-tokens <N> \
  --edge-overlap-source tpot_everyN_quality_probe \
  --modes ours_edge_owned \
  --include-rows
```

`--include-rows` 是为了保存 generated text，方便后续做 target match。

## 已执行结果

已完成三组 every-N 实验，并汇总到：

- `tpot_everyN_curve_summary_20260630.md/json`
- `tpot_everyN_quality_eval_20260630.json`
- `tpot_everyN_quality_smoke_eval_20260630.json`
- `tpot_everyN_short_quality_eval_20260630.json`
- `tpot_everyN_copy_quality_eval_20260630.json`

### A10 hot-cold r8 performance curve（max_tokens=8）

| N | p95 TPOT | p95 e2e | throughput | SLO |
|---:|---:|---:|---:|---:|
| 1 | 15.02 ms | 190.73 ms | 10.16 req/s | 1.00 |
| 2 | 9.57 ms | 125.94 ms | 10.31 req/s | 1.00 |
| 4 | 7.65 ms | 105.85 ms | 10.35 req/s | 1.00 |
| 8 | 5.71 ms | 100.42 ms | 10.39 req/s | 1.00 |

### Short-answer quality smoke（max_tokens=16）

| N | exact match | text match vs N=1 | p95 TPOT | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 0/10 | 10/10 | 12.00 ms | 305.53 ms |
| 2 | 0/10 | 9/10 | 7.95 ms | 180.76 ms |
| 4 | 0/10 | 9/10 | 5.67 ms | 146.95 ms |
| 8 | 0/10 | 9/10 | 4.44 ms | 128.02 ms |

这次质量 smoke 的关键结论不是 exact-match，而是边界：

- exact-match 不能作为 every-N 质量失败证据，因为 N=1 baseline 也是 0/10。
- 失败原因是 Qwen3-0.6B raw completions 在这些数学题上先输出错误数字，再继续解释。
- N=2/4/8 与 N=1 的输出文本基本一致，说明当前 latency-side every-N 模拟没有改变生成路径。
- 真正质量验收需要换成 baseline accuracy 非零的任务/模型，或者在真实 stale residual 实现后复跑。

### Copy-quality smoke（max_tokens=8）

为避免只依赖 0/10 baseline，又补了一组 copy/exact prompts：

| N | accuracy | text match vs N=1 | p95 TPOT | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 1/10 | 10/10 | 12.33 ms | 200.76 ms |
| 4 | 1/10 | 10/10 | 6.75 ms | 102.95 ms |
| 8 | 1/10 | 10/10 | 5.50 ms | 91.65 ms |

这个结果说明：在一个 baseline 非零的轻量任务上，N=4/N=8 没有让已有正确样本丢失，accuracy drop 为 0，且生成文本与 N=1 完全一致。限制是 baseline 仍只有 1/10，因此它只能作为 smoke，不能作为最终论文质量结论。

### Token-based effective TPOT curve

已补 N=1/2/4/8 的 token-based effective TPOT curve，四个 suite validator 均为
`valid=true`：

- `real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N1_validation.json`
- `real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N2_validation.json`
- `real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N4_validation.json`
- `real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N8_validation.json`

| N | p95 TPOT | token p95 TPOT | p95 e2e | token p95 e2e | p95 generated tokens | chunk multiplier | token multiplier | token residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.35 ms | 13.35 ms | 217.26 ms | 217.26 ms | 8.00 | 1.0000 | 1.0000 | 8.66 ms |
| 2 | 8.98 ms | 9.32 ms | 123.71 ms | 123.71 ms | 8.00 | 0.5714 | 0.5714 | 4.95 ms |
| 4 | 7.63 ms | 7.49 ms | 109.28 ms | 109.28 ms | 8.00 | 0.3333 | 0.2857 | 2.47 ms |
| 8 | 5.99 ms | 5.85 ms | 98.86 ms | 98.86 ms | 8.00 | 0.1667 | 0.1429 | 1.24 ms |

解释：`p95_tpot_ms` 仍保留 streaming chunk 口径以便和旧实验比较；`token p95 TPOT/e2e` 用 generated-token 口径审计 every-N。N=4/N=8 下 token p95 TPOT 更低，说明 chunk 口径略保守；N=2 的 token p95 TPOT 略高，说明 tail request 的 chunk/token 分布会影响 p95。

## 质量检查方式

当前 prompt file `gsm8k_math_prompts.jsonl` 只有 10 条，每条有 `target` 字段。
最小 quality check 可以先做：

1. 读取每个 run 的 `rows`。
2. 按 `request_id % len(prompts)` 找到 target。
3. 从 `generated_text` 中抽取最后一个数字。
4. 计算 exact target hit rate。

这个 check 只能作为 smoke，因为 10 条太少。严谨版本应扩到 50-100 条 GSM8K/math prompts。

## 通过标准

建议先用保守标准：

| metric | pass threshold |
|---|---:|
| every-4 TPOT | p95 TPOT <= hot-cache p95 TPOT |
| every-4 e2e | p95 e2e <= hot-cache p95 e2e |
| every-4 quality | accuracy drop <= 1/10 in 10-prompt smoke |
| every-8 quality | 如果 drop > every-4，则不作为默认策略 |

## 当前边界

- 历史 every-N 曲线仍是 latency-side 模拟，没有改变真实 LoRA residual 内容。
- 已新增真实 provider-side stale residual 开关：
  `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=<N>`。当 N>1 时，socket
  provider 按 provider call 计数，每 N 次刷新一次 edge residual，中间复用
  上一次 residual；shape/device/dtype 不匹配时强制 refresh。
- provider trace 会记录 `stale_residual_reused`、
  `stale_residual_every_n`、`stale_residual_call_index` 和
  `stale_residual_refresh_reason`，用于审计是否真的跳过远程 provider。
- 真正的 quality proof 必须用这个 provider-side stale residual 实现复跑。
- 10 条 GSM8K-like prompts 太少，只能做 smoke，不足以支撑论文结论。
- 当前 Qwen3-0.6B raw completion 数学 smoke 的 baseline accuracy 是 0/10，因此不能用它判断 quality drop。
- copy-quality smoke baseline 是 1/10，能够证明本轮没有观察到 drop，但 baseline 太低，仍不足以当最终质量证据。
- TPOT 主表暂时仍用 streaming chunk 口径；tokenizer-side 字段已经可用，完整 N 曲线已复跑，但最终真实 stale residual 实现后仍需复测。

## 当前推荐

短期默认策略可以暂定为 every-4，因为 measured TPOT/e2e 已经很好：

- TPOT-optimized ours p95 TPOT = 7.34 ms；
- TPOT-optimized ours p95 e2e = 108.06 ms；
- every-N performance curve 中 N=4 p95 TPOT = 7.65 ms，N=1 为 15.02 ms；
- copy-quality smoke 中 N=4 p95 TPOT = 6.75 ms，N=1 为 12.33 ms，accuracy drop = 0；
- token metrics curve 中 N=4 的 p95 token-based multiplier = 0.2857，N=8 = 0.1429；
- SLO = 1.00；
- cloud adapter privacy exposure = 0.00。

但最终写作时必须标注：every-4 是 TPOT optimization candidate，需要 quality-validated policy 才能进入 final system。

## Provider-side stale residual 实现状态

代码入口：

- `vllm/lora/edge_lora_provider.py`
- 环境变量：`VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N`
- trace 环境变量：`VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL`

当前行为：

- 默认 `N=1`，完全保持原有每次调用 provider 的路径。
- `N>1` 时，provider 第 1、1+N、1+2N... 次调用真实 socket RPC。
- 中间调用如果 cached residual 的 shape/device/dtype 与当前 output 匹配，则直接复用 cached delta，provider roundtrip 记为 0。
- 如果 cached residual 不存在，或者 prefill/decode 造成 shape 变化，则不复用，回到真实 provider 调用。

已完成验证：

- 本地：`.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py` 通过。
- 5090：同一文件 py_compile 通过。
- 5090：`edge_lora_provider_resolver_verify.py` 通过，说明新增 every-N
  config key 后 provider reuse / switch 逻辑仍成立。
- 5090：`N=4` helper smoke 通过，序列为：
  `call1=scheduled_refresh`、`call2=reuse`、`call3=reuse`、
  `call4=shape_device_dtype_mismatch`、`call5=scheduled_refresh`。

已完成真实 serving smoke：

- summary: `provider_side_stale_residual_smoke_20260701.md/json`
- N=1 result: `openai_8016_staleN1_qkv_smoke_r2_t8_req8_20260630.json`
- N=4 result: `openai_8016_staleN4_qkv_smoke_r2_t8_req8_20260630.json`
- N=1 trace: `openai_edge_8016_staleN1_qkv_trace_20260630.jsonl`
- N=4 trace: `openai_edge_8016_staleN4_qkv_trace_20260630.jsonl`

真实 smoke 配置为 5090 `8016` + Jetson `9210`，layer0 `qkv_proj` only，
INT8 wire，torch_cuda codec，8 requests，2 req/s，max_tokens=8。

| N | completed | p95 TTFT | p95 TPOT | p95 e2e | trace rows | real provider calls | stale reuse calls | reuse ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8/8 | 9249.13 ms | 905.02 ms | 9768.46 ms | 4 | 4 | 0 | 0.000 |
| 4 | 8/8 | 1150.50 ms | 7.07 ms | 1173.48 ms | 8 | 3 | 5 | 0.625 |

读法：

- N=4 trace 中已经真实出现 `stale_residual_reused=true`，说明开关进入
  OpenAI serving + Jetson provider 路径。
- N=4 相比 N=1，p95 TPOT 从 905.02 ms 降到 7.07 ms；这个差异主要来自
  跳过/复用 provider RPC，避免 N=1 的 provider tail。
- 但当前 qkv-only graph-safe path 的 provider-call 粒度不等于严格
  request-token 粒度：N=1 只有 4 条 provider trace，N=4 有 8 条 trace。
  因此这次是 provider-side serving smoke，不是最终 token-path TPOT proof。

下一步真实验证：

1. 补 request/token-aware trace，区分 prefill、decode、request id 和 token step。
2. 在真实 vLLM serving 中实现 refresh step overlap / async refresh。
3. 再补 quality smoke，确认复用 residual 后不是靠牺牲输出质量换 TPOT。

## Token-step TPOT 曲线

为避免 OpenAI serving 中 provider-call 粒度不等于严格 token 粒度的问题，已补
一个可控 token-step benchmark：每一步都调用真实 `EdgeLoRAResidualProvider`
和 Jetson `9210` worker，直接测 N=1/2/4/8，以及 high-N 的 p95 阈值。

结果文件：

- `token_step_tpot_conclusion_20260701.md/json`
- `provider_side_token_step_stale_curve_20260701.md/json`
- `provider_side_token_step_stale_curve_highN_20260701.md/json`

| N | steps | real calls | reuse calls | reuse ratio | step mean | step p95 | reuse p95 | provider RTT p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 32 | 0 | 0.000 | 178.56 ms | 59.86 ms | 0.00 ms | 58.18 ms |
| 2 | 32 | 16 | 16 | 0.500 | 31.52 ms | 59.56 ms | 0.25 ms | 58.17 ms |
| 4 | 32 | 8 | 24 | 0.750 | 16.75 ms | 59.52 ms | 0.25 ms | 58.09 ms |
| 8 | 32 | 4 | 28 | 0.875 | 9.32 ms | 59.26 ms | 0.23 ms | 58.02 ms |
| 16 | 64 | 4 | 60 | 0.938 | 4.74 ms | 50.36 ms | 0.20 ms | 58.15 ms |
| 32 | 64 | 2 | 62 | 0.969 | 2.88 ms | 0.20 ms | 0.17 ms | 57.80 ms |

读法：

- every-N 已经真实降低 provider RPC 次数：N=4 是 8 次真实 RPC + 24 次
  reuse，N=8 是 4 次真实 RPC + 28 次 reuse。
- mean token-step latency 明显下降：N=1 为 178.56 ms，N=4 为 16.75 ms，
  N=8 为 9.32 ms。
- 但 N<=16 的 step p95 仍接近 58-60 ms，因为 p95 仍采样到 scheduled
  refresh step。
- N=32 把 refresh ratio 降到 3.125%，step p95 才降到 0.20 ms；但
  N=32 residual 过旧风险高，必须经过质量实验，不能直接作为默认策略。
- 因此下一步 TPOT p95 的主要方向不是盲目增大 N，而是
  `N=4/8 + serving overlap / async refresh / batch scheduler`，把 refresh
  step 从用户可见 token path 中隐藏掉。

## Async-refresh TPOT prototype

已补 controlled async-refresh benchmark，用后台线程执行真实 Jetson refresh，
前台 token path 只消费 cached residual，并用 `token_compute_ms=8` 模拟 base
decode compute。

结果文件：

- `async_refresh_token_step_benchmark_20260701.md/json`
- `async_refresh_tpot_conclusion_20260701.md/json`

| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.19 ms | 8.23 ms | 16 | 8 | 8 | 8 | 60.52 ms | 59.01 ms | 7.00 |
| 8 | 8.19 ms | 8.21 ms | 8 | 8 | 8 | 0 | 59.86 ms | 58.57 ms | 7.00 |
| 16 | 8.18 ms | 8.21 ms | 4 | 4 | 4 | 0 | 59.55 ms | 58.20 ms | 14.00 |

读法：

- async refresh 把真实 Jetson refresh p95 约 59-60 ms 留在后台，前台
  visible p95 降到约 8.2 ms。
- N=4 的 visible p95 也低，但 16 次 scheduled refresh 只有 8 次真正启动，
  另外 8 次因为上一次 refresh 仍 pending 被跳过，说明 `4 * 8 ms` 间隔
  不足以覆盖当前 provider RTT。
- N=8 是当前 controlled prototype 的第一个稳定点：scheduled refresh 全部
  启动并完成，没有 pending skip，visible p95=8.21 ms。
- 下一步 serving 实现建议优先做 `N=8 + async refresh/overlap`，再回到
  `N=4 + batch scheduler` 看能否吸收 pending refresh。

## Provider 内置 async refresh 实现与稳态 TPOT

在 prototype 证明方向可行之后，已把 async refresh 下沉到
`EdgeLoRAResidualProvider` 原型实现中：

- 代码入口：`vllm/lora/edge_lora_provider.py`
- 开关：`VLLM_EDGE_LORA_ASYNC_REFRESH=1`
- 仍然由 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` 控制 refresh 周期。
- 默认关闭 async refresh，因此不影响原有同步 provider 路径。
- provider config key 已包含 async 开关，避免同一 endpoint 在不同策略下被错误复用。

已完成验证：

- 本地 py_compile 通过。
- 5090 py_compile 通过。
- 5090 `edge_lora_provider_resolver_verify.py` 通过。
- Jetson `100.119.106.3:9210` 真实 worker 下完成 provider-side token-step smoke。

稳态 TPOT 对比使用 `warmup_steps=1`，把首次 cache seed 视为启动/TTFT 成本，
从后续 decode token-step 统计中排除。配置为 rows=1、INT8 wire、
torch_cuda codec、`token_compute_ms=8`。

结果文件：

- `provider_side_token_step_sync_baseline_t8_warm_20260701.md/json`
- `provider_side_token_step_async_provider_curve_warm_20260701.md/json`

| 模式 | N | real calls | reuse calls | async started | async pending | step mean | step p95 | provider RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 1 | 64 | 0 | 0 | 0 | 67.67 ms | 68.56 ms | 58.58 ms |
| sync | 8 | 8 | 56 | 0 | 0 | 15.77 ms | 67.47 ms | 58.46 ms |
| async | 4 | 0 | 64 | 8 | 8 | 8.44 ms | 8.57 ms | background约58 ms |
| async | 8 | 0 | 64 | 8 | 0 | 8.51 ms | 8.65 ms | background约58 ms |
| async | 16 | 0 | 64 | 4 | 0 | 8.46 ms | 8.61 ms | background约58 ms |

结论：

- 同步 N=8 虽然把 mean 从 67.67 ms 降到 15.77 ms，但 p95 仍然是
  67.47 ms，因为 p95 会采到 scheduled refresh token。
- Provider 内置 async refresh 后，N=8 的稳态 step p95 降到 8.65 ms；
  真实 Jetson refresh 仍然约 58 ms，但已经留在后台，不进入前台 TPOT。
- N=4 的前台 p95 也低，但有 8 次 async pending，说明当前
  `4 * 8 ms` 的前台间隔不足以稳定覆盖 58 ms refresh RTT。
- N=8 是当前 provider 内置 async refresh 的推荐默认实验点：
  p95 约 8.65 ms，async pending 为 0，refresh 新鲜度仍明显好于 N=16。

剩余工作：

1. 把 provider 内置 async refresh 接入完整 OpenAI serving path，验证真实
   request/token TPOT。
2. 加 request id / token step / layer name trace，避免 provider-call 粒度和
   token 粒度混淆。
3. 补质量实验，比较 sync/full LoRA、sync every-N、async every-N 的输出正确率。
4. 再做 `N=4 + batch scheduler/grouped refresh`，看能否消除 pending 并提高
   residual 新鲜度。

## OpenAI serving path async N=8 smoke

已把 `N=8 + VLLM_EDGE_LORA_ASYNC_REFRESH=1` 放进完整 OpenAI serving path
复测。第一次复测发现一个真实 serving 问题：vLLM 中 output shape 会随
prefill/decode/batch 变化，原先单个 cached delta 会被不同 shape 互相打断，
第 9 次 scheduled refresh 触发了 `shape_device_dtype_mismatch`，导致 async
没有启动。

修正：

- `EdgeLoRAResidualProvider` 的 stale cache 从单个 cached delta 改为按
  `(shape, device, dtype)` 分桶缓存。
- trace 中增加 `cache_key` 和 `cache_entries`，用于解释 serving 中的 shape
  变化。

复测配置：

| item | value |
|---|---|
| server | 5090 `localhost:8016`, GPU3 |
| edge worker | Jetson `100.119.106.3:9210` |
| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |
| stale N | 8 |
| async refresh | enabled |
| requests | 16 |
| request rate | 2 req/s |
| max tokens | 8 |

结果文件：

- `openai_8016_asyncN8_qkv_serving_smoke_20260701.md/json`
- `openai_8016_asyncN8_qkv_smoke_r2_t8_req16_20260701_r2.json`
- `openai_edge_8016_asyncN8_qkv_trace_20260701_r2.jsonl`

| metric | value |
|---|---:|
| completed | 16/16 |
| mean TTFT | 100.96 ms |
| p95 TTFT | 289.80 ms |
| mean TPOT | 3.63 ms |
| p95 TPOT | 5.09 ms |
| mean e2e | 126.39 ms |
| p95 e2e | 323.01 ms |
| SLO | 0.8125 |

Provider trace：

| metric | value |
|---|---:|
| trace rows | 13 |
| foreground real RPC | 3 |
| foreground reuse | 9 |
| async started | 1 |
| background completed | 1 |
| async pending | 0 |
| foreground real provider RTT p95 | 277.66 ms |
| background provider RTT p95 | 231.65 ms |

结论：

- provider 内置 async refresh 已经真实进入 OpenAI serving path：
  trace 中出现 `async_refresh_started` 和 `async_refresh_completed`。
- 分桶 cache 修正后，serving 中不同 shape 首次仍需要 seed cache，但同 shape
  后续可以复用，避免单 cache 被 shape mismatch 反复打断。
- 本次 p95 TPOT 为 5.09 ms，说明 serving path 已经能把一次约 231 ms 的
  background refresh 从前台 TPOT 中隐藏掉。
- 这仍是 smoke，不是最终结论：下一步要做同口径 `sync N=8` vs
  `async N=8` A/B，并补质量检查。

## Sync vs Async N=8 同口径 A/B

已完成同口径 A/B：保持 5090 `8016`、Jetson `9210`、layer0 qkv-only、
INT8 wire、torch_cuda codec、`N=8`、16 requests、2 req/s、max_tokens=8
不变，只切换 `VLLM_EDGE_LORA_ASYNC_REFRESH`。

结果文件：

- `openai_8016_sync_vs_async_N8_qkv_ab_20260701.md/json`
- sync: `openai_8016_syncN8_qkv_smoke_r2_t8_req16_20260701_r1.json`
- sync trace: `openai_edge_8016_syncN8_qkv_trace_20260701_r1.jsonl`
- async: `openai_8016_asyncN8_qkv_smoke_r2_t8_req16_20260701_r2.json`
- async trace: `openai_edge_8016_asyncN8_qkv_trace_20260701_r2.jsonl`

Serving A/B：

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 16/16 | 144.31 ms | 330.76 ms | 6.61 ms | 10.95 ms | 189.81 ms | 431.43 ms | 0.6875 |
| async N=8 | 16/16 | 100.96 ms | 289.80 ms | 3.63 ms | 5.09 ms | 126.39 ms | 323.01 ms | 0.8125 |

Provider trace A/B：

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 12 | 5 | 7 | 0 | 0 | 0 | 277.49 ms | 0.00 ms |
| async N=8 | 13 | 3 | 9 | 1 | 1 | 0 | 277.66 ms | 231.65 ms |

结论：

- 同口径下，async N=8 把 p95 TPOT 从 10.95 ms 降到 5.09 ms，下降
  约 53.5%。
- sync N=8 仍有 2 次 `scheduled_refresh` 在前台等待；async N=8 把其中
  一次变成后台 refresh，trace 中 `async_started=1`、`background_completed=1`。
- p95 e2e 从 431.43 ms 降到 323.01 ms，SLO 从 0.6875 提升到 0.8125。
- 这证明 async refresh 对 serving-visible TPOT tail 有直接收益；下一步应
  补质量实验和更长 trace，而不是继续只看短 smoke。

## Sync vs Async N=8 长 trace

为验证短 smoke 的结论是否稳定，已补 64 requests 长 trace。配置仍为
5090 `8016` + Jetson `9210`、layer0 qkv-only、INT8 wire、torch_cuda codec、
`N=8`、max_tokens=8。

结果文件：

- `openai_8016_sync_vs_async_N8_qkv_longtrace_20260701.md/json`
- async rate=2: `openai_8016_asyncN8_qkv_long_r2_t8_req64_20260701.json`
- async trace: `openai_edge_8016_asyncN8_qkv_long_r2_trace_20260701.jsonl`
- sync rate=2: `openai_8016_syncN8_qkv_long_r2_t8_req64_20260701.json`
- sync trace: `openai_edge_8016_syncN8_qkv_long_r2_trace_20260701.jsonl`
- async overload rate=4: `openai_8016_asyncN8_qkv_long_r4_t8_req64_20260701.json`
- async overload trace: `openai_edge_8016_asyncN8_qkv_long_r4_trace_20260701.jsonl`

Rate=2 serving A/B：

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | mean e2e | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 64/64 | 68.27 ms | 260.54 ms | 4.26 ms | 8.33 ms | 20.26 ms | 97.91 ms | 310.35 ms | 0.8906 |
| async N=8 | 64/64 | 51.24 ms | 190.31 ms | 3.87 ms | 6.61 ms | 7.20 ms | 78.12 ms | 235.81 ms | 0.9531 |

Rate=2 provider trace：

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 48 | 9 | 39 | 0 | 0 | 0 | 266.14 ms | 0.00 ms |
| async N=8 | 53 | 4 | 44 | 5 | 5 | 0 | 272.19 ms | 231.64 ms |

Rate=4 overload 边界：

| metric | value |
|---|---:|
| completed | 64/64 |
| p95 TTFT | 13936.56 ms |
| p95 TPOT | 2538.33 ms |
| p95 e2e | 22243.44 ms |
| throughput | 2.81 req/s |
| trace rows | 8 |
| foreground real RPC | 8 |
| foreground reuse | 0 |
| async started | 0 |
| shape mismatch | 7 |
| foreground RTT p95 | 5590.08 ms |

结论：

- Rate=2 长 trace 下，async N=8 仍稳定有收益：p95 TPOT 从 8.33 ms 降到
  6.61 ms，p99 TPOT 从 20.26 ms 降到 7.20 ms，SLO 从 0.8906 提升到
  0.9531。
- async N=8 在 64 请求中启动/完成 5 次后台 refresh，`async pending=0`，
  说明 N=8 对当前 2 req/s workload 是稳定点。
- Rate=4 暴露新的瓶颈：batch shape 连续变大，每次都是新 cache key，
  foreground reuse=0，provider RTT p95 达 5590.08 ms。因此下一步如果要提高
  request rate，需要 batch-shape-aware cache / grouped scheduler，而不是只调 N。

## Row-bucket cache 实验

针对 rate=4 下 batch shape 连续变化导致 exact-shape cache 全 miss 的问题，
新增实验开关：

```text
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=<N>
```

默认 `0`，不改变原路径。设置为 128/256 时，provider 会把 request rows
padding 到 bucket 上界，缓存按 bucket shape 复用，返回前再 slice 回真实行数。

代码入口：

- `vllm/lora/edge_lora_provider.py`
- `multiLora/experiments/run_provider_shape_bucket_cache_benchmark_20260701.py`

结果文件：

- `row_bucket_cache_tpot_experiment_20260701.md/json`
- `provider_shape_bucket_cache_benchmark_20260701.md/json`
- `provider_shape_bucket_cache_async_repeated_20260701.md/json`
- serving bucket=128:
  `openai_8016_asyncN8_bucket128_qkv_r4_t8_req64_20260701.json`
- serving bucket=256:
  `openai_8016_asyncN8_bucket256_qkv_r4_t8_req64_20260701.json`

Controlled varying-shape benchmark：

| bucket | real calls | reuse calls | reuse ratio | step p95 |
|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 0.000 | 5599.46 ms |
| 128 | 2 | 6 | 0.750 | 8719.61 ms |
| 256 | 1 | 7 | 0.875 | 7007.15 ms |

Controlled repeated-shape async benchmark：

| bucket | real calls | reuse calls | reuse ratio | step p95 |
|---:|---:|---:|---:|---:|
| 0 | 8 | 24 | 0.750 | 4141.62 ms |
| 128 | 2 | 30 | 0.938 | 2344.90 ms |
| 256 | 1 | 31 | 0.969 | 0.60 ms |

Serving rate=4 对比：

| mode | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | real RPC | reuse |
|---|---:|---:|---:|---:|---:|---:|
| no bucket | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 8 | 0 |
| bucket=128 | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 2 | 1 |
| bucket=256 | 30579.99 ms | 11.30 ms | 11.74 ms | 30655.67 ms | 2 | 1 |

结论：

- row-bucket 能解决 high-load 下的 TPOT shape miss：serving rate=4 的
  p95 TPOT 从 2538.33 ms 降到约 11-13 ms。
- 但同步 seed 大 bucket 会严重伤 TTFT：bucket=128/256 的 p95 TTFT 分别为
  14.76s/30.58s。
- 因此 row-bucket 不能直接作为最终策略；它证明“batch-shape-aware cache 有效”，
  但下一步需要 background prewarm / grouped refresh / row-slice cache，避免
  在用户请求前台同步 seed 大 bucket。

## Bucket prewarm 实验

为避免 row-bucket 在前台同步 seed 大 bucket，新增实验开关：

```text
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1
```

语义：

- 前台 cache miss 时先按 exact shape 请求，避免同步 padding 到大 bucket。
- 如果 bucket cache 缺失，则尝试后台 prewarm bucket cache。
- 默认关闭，不影响之前的 row-bucket 实验结果。

结果文件：

- `bucket_prewarm_tpot_experiment_20260701.md/json`
- `provider_shape_bucket_prewarm_async_20260701.md/json`
- `provider_shape_bucket_prewarm_async_nowait_20260701.md/json`

Controlled prewarm 结果：

| mode | bucket | real calls | reuse calls | reuse ratio | step p95 |
|---|---:|---:|---:|---:|---:|
| prewarm v1 | 128 | 3 | 13 | 0.8125 | 5928.70 ms |
| prewarm v1 | 256 | 2 | 14 | 0.8750 | 3866.63 ms |
| prewarm no-wait | 128 | 3 | 13 | 0.8125 | 6273.55 ms |
| prewarm no-wait | 256 | 2 | 14 | 0.8750 | 3565.43 ms |

结论：

- Provider 内部 prewarm 可以启动后台 bucket seed，但 controlled benchmark 中
  p95 仍被前台 exact miss 拉高。
- no-wait 避免了无关 pending prewarm 阻塞，bucket=256 小幅改善；bucket=128
  没改善。
- 这说明仅靠 provider 内部被动 prewarm 不够；高负载 TPOT 的下一步应放到
  scheduler：提前知道未来 batch bucket，做 grouped/background refresh，或用
  多连接/多 worker 预热，避免用户请求承担 seed 成本。

## Prewarmed serving 实验

在 provider 内部 prewarm 之后，补了一组真实 OpenAI serving 的阶段性验证：
先用 16 个请求 warmup bucket=128 cache，再用 64 个请求测 rate=4 measured
serving。这个实验回答的问题是：如果 scheduler 能提前把 bucket cache 准备好，
TPOT 是否能接近 cloud/local vLLM 正常水平。

结果文件：

- `bucket_prewarmed_serving_tpot_experiment_20260701.md/json`
- warmup:
  `openai_8016_asyncN8_bucket128_prewarm_warmup_r4_t8_req16_20260701.json`
- measured:
  `openai_8016_asyncN8_bucket128_prewarmed_r4_t8_req64_20260701.json`
- trace:
  `openai_edge_8016_asyncN8_bucket128_prewarm_trace_20260701.jsonl`

Serving rate=4 对比：

| mode | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|
| no bucket | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 2.81 req/s | - |
| bucket=128 cold | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 4.17 req/s | - |
| bucket=128 warmup phase | 6695.12 ms | 7.57 ms | 8.81 ms | 6747.74 ms | 2.30 req/s | 0.00 |
| bucket=128 prewarmed measured | 43.67 ms | 5.55 ms | 7.29 ms | 77.41 ms | 4.69 req/s | 1.00 |

Trace summary：

| item | count |
|---|---:|
| trace rows | 54 |
| foreground real RPC | 2 |
| foreground cache reuse | 49 |
| background completed | 3 |
| bucket prewarm started | 1 |
| foreground async refresh started | 3 |
| foreground async refresh pending | 3 |

结论：

- 相对 no-bucket rate=4，prewarmed measured 的 p95 TPOT 从 2538.33 ms
  降到 5.55 ms，约 457x lower。
- 相对 cold bucket=128，prewarmed measured 的 p95 TTFT 从 14756.42 ms
  降到 43.67 ms，说明 cold bucket 的 TTFT 问题可以通过提前 seed 消除。
- 这证明了 scheduler-level prewarm 的方向：真正要做的是把 warmup 从手动实验
  变成 scheduler admission / grouped refresh 的自动行为。
- 该结果仍是 prewarmed serving，不是 cold-start 直接结果；warmup cost 必须由
  scheduler 隐藏、摊薄，或在 adapter admission 阶段支付。
