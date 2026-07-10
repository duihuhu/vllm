# Cold/admission TTFT stale-first 实验记录

日期：2026-07-01

## 目标

上一阶段已经把 warmed/stable decode TPOT 压到 p95 约 5 ms。本阶段针对剩余的
cold/admission TTFT：多个 adapter 第一次建立 128-row bucket cache 时，在线请求
会等待真实 Jetson provider roundtrip，导致首轮 TTFT 到 10s 量级。

## 关键判断

这里的 128-row bucket cache 缓存的是给定 activation 的 LoRA residual，不是纯
adapter 权重。因此没有真实 `x` 之前不能严格预计算。要降低 cold TTFT，当前可行的
系统手段是：

- cold miss 时先返回 stale/zero residual，让请求不阻塞；
- 同时后台启动 bucket seed；
- 后续 step/request 再复用已经填好的 bucket cache。

这是一个明确的性能上限实验，会引入 cold 首 token/首轮 residual 近似风险，必须
后续做 quality check。

关于此前讨论的 CUDA/C++ fused unpack + dequant + GEMM：这个方向不是空白，
已经在 Jetson provider 原型里做过一版。`remote_lora_block_persistent_cuda_server.cu`
包含 INT8/INT4 输入 decode/unpack、fused `X @ A` kernel、cuBLAS `B`
projection、以及 INT8/INT4 delta encode；trace 里对应 backend 包括
`cuda_real_weight_fused_xa_cublas_b` 和 grouped/mixed 变体。因此后续不应写成
“从零实现 fused provider”，而应写成继续把 provider 侧 fused 原型推进到
端到端 serving：减少 5090 侧 decode/copy、multi-adapter route 聚合、
grouped encode/decode、segment/admission 调度和 online path 的等待暴露。

## 实现

新增显式实验开关：

```text
VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST=1
```

行为：

- 仅当 `edge_lora_prewarm=true`、async refresh 打开、bucket cache miss 时生效；
- 在线路径立即返回 zero residual；
- trace 记录：
  - `cold_miss_stale_first=true`
  - `cold_miss_stale_first_zero_residual=true`
  - `cold_miss_stale_first_started/deferred`
- 后台 refresh 填充对应 adapter 的 bucket cache。

进一步修正：

- async refresh 从全局单槽改为 per-adapter slot；
- executor worker 数随 `VLLM_EDGE_LORA_ROUTE_PARALLELISM` 调整；
- cold-miss stale-first 的后台 seed 走 adapter-specific port，而不是全部汇到
  `VLLM_EDGE_LORA_PREWARM_PORT`。

## 验证

本地：

```text
.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py tests/lora/test_layers.py
```

5090 targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_cold_miss_stale_first_starts_prewarm or
   edge_lora_provider_cold_miss_stale_first_is_per_adapter or
   edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm or
   edge_lora_provider_config_includes_codec_backend'

4 passed, 285 deselected
```

## 实验配置

- 5090 GPU0：Qwen3-0.6B OpenAI server，port 8016。
- Jetson：9210/9212/9213/9214 qkv workers。
- workload：animals3 hot-cold，3 adapters，36 requests，request-rate 12，
  max-tokens 24。
- provider：layer0 qkv only，INT8 wire dtype，stale N=8，async refresh enabled，
  row bucket size 128。

GPU3 上有其他用户的 DefensiveKV 任务，本轮实验避开 GPU3。

## 结果

| run | completed | mean TTFT | p95 TTFT | p99 TTFT | mean TPOT | p95 TPOT | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline cold | 36/36 | 13974.93 ms | 15027.65 ms | 15081.70 ms | 7.21 ms | 7.38 ms | 0.0 |
| stale-first cold | 36/36 | 33.20 ms | 76.83 ms | 131.77 ms | 3.23 ms | 4.06 ms | 1.0 |
| stale-first per-adapter cold | 36/36 | 47.52 ms | 112.60 ms | 167.34 ms | 5.07 ms | 5.89 ms | 1.0 |
| stale-first per-adapter warmed | 36/36 | 33.68 ms | 43.31 ms | 46.40 ms | 4.78 ms | 5.41 ms | 1.0 |
| bounded wait 5 ms | 36/36 | 39.39 ms | 87.50 ms | 142.00 ms | 3.64 ms | 5.13 ms | 1.0 |
| bounded wait 50 ms | 36/36 | 116.21 ms | 202.07 ms | 208.29 ms | 9.03 ms | 17.54 ms | 0.917 |
| admission pre-seed serial | 36/36 | 26.32 ms | 46.05 ms | 55.80 ms | 2.92 ms | 4.43 ms | 1.0 |
| admission pre-seed real3 | 36/36 | 30.81 ms | 52.23 ms | 62.73 ms | 3.64 ms | 5.31 ms | 1.0 |
| admission pre-seed real3 foreground bucket parallel | 36/36 | 30.71 ms | 39.47 ms | 46.23 ms | 3.96 ms | 5.26 ms | 1.0 |

## Trace 证据

baseline cold：

- trace rows：6
- nonzero provider RTT：5
- provider RTT sum：51179.68 ms
- max provider RTT：21595.94 ms
- 这解释了 p95 TTFT 约 15s。

stale-first cold：

- trace rows：56
- `cold_miss_stale_first` top-level rows：36
- nested started：1
- nested deferred：30
- nonzero provider RTT：0
- 说明在线路径完全跳过 provider 等待，但后台 seed 仍是全局单槽，质量风险窗口较大。

stale-first per-adapter：

- cold trace 中 3 个 adapter 都能启动后台 seed；
- cold run p95 TTFT 为 112.60 ms，仍远低于 baseline 15027.65 ms；
- warmed rerun p95 TTFT 为 43.31 ms，p95 TPOT 为 5.41 ms，说明后台 seed 后可以回到稳定态。

注意：per-adapter trace 文件包含 cold + warmed 两轮。warmed 部分出现的非零
provider RTT 是后台 completion trace，不代表在线 TTFT/TPOT 同步等待。

bounded wait：

- `VLLM_EDGE_LORA_COLD_MISS_WAIT_MS=5`：
  - wait events：75
  - wait hits：0
  - zero residual events：75
  - p95 TTFT：87.50 ms
  - p95 TPOT：5.13 ms
- `VLLM_EDGE_LORA_COLD_MISS_WAIT_MS=50`：
  - wait events：101
  - wait hits：0
  - zero residual events：101
  - p95 TTFT：202.07 ms
  - p95 TPOT：17.54 ms

在当前 Jetson RTT 下，在线 bounded wait 没有命中真实 residual；等待窗口只是在增加
延迟。5 ms 的成本可控，50 ms 明显伤害 TPOT 和 SLO。

## Admission Pre-Seed Serial

目标：

把多个 adapter 第一次建立 128-row bucket cache 的成本从 measured online path
移到 admission 阶段，验证“预建 bucket 后再放行请求”能否接近 warmed/cloud-like
性能，同时避免 cold-miss zero residual。

实现方式：

- benchmark 新增 `--prewarm-adapters-before-measure`；
- 正式计时前，对每个 adapter 发送 1 个真实 OpenAI completion 请求；
- prewarm 请求走同一套 edge LoRA metadata、adapter identity 和 provider port map；
- prewarm 结果单独写入 `prewarm_summary` / `prewarm_rows`，不计入 measured
  summary；
- 本轮使用 `prewarm_concurrency=1`，模拟有界 admission queue，避免多个
  128-row seed 并发抢 Jetson。

同权重替身结果：

| prewarm adapter | TTFT | e2e | chunks |
|---|---:|---:|---:|
| qwen3_0p6b_meow | 4413.09 ms | 4427.14 ms | 4 |
| qwen3_0p6b_oink | 5502.95 ms | 5512.12 ms | 4 |
| qwen3_0p6b_woof | 5513.21 ms | 5521.20 ms | 4 |

prewarm 汇总：

- requests：3
- completed：3
- mean prewarm TTFT：5143.08 ms
- p95 prewarm TTFT：5512.18 ms
- max prewarm e2e：5521.20 ms

measured 阶段：

- completed：36/36
- mean TTFT：26.32 ms
- p95 TTFT：46.05 ms
- p99 TTFT：55.80 ms
- mean TPOT：2.92 ms
- p95 TPOT：4.43 ms
- SLO：1.0

trace 证据：

- provider trace 共 68 行；
- 非零 provider RTT 只出现在前 6 行，即 3 个 prewarm 请求及其 routed wrapper；
- 后续 measured 请求没有非零 provider roundtrip；
- prewarm provider RTT 约为 4229.56 / 5415.89 / 5425.74 ms；
- measured 阶段主要是 `reuse`。

读法：

- 这证明 cold bucket seed 的成本可以从用户可见 online measured 阶段移到
  admission/pre-seed 阶段；
- admission pre-seed 后，p95 TTFT 从 baseline cold 的 15027.65 ms 降到
  46.05 ms，比 zero-residual stale-first per-adapter 的 112.60 ms 更好；
- 与 warmed run 的 p95 TTFT 43.31 ms 基本同量级，说明 measured 阶段已经接近
  warmed/cloud-like 路径。

边界：

- 这不是“零成本冷启动”，而是把每个 cold adapter 约 4.4-5.5 s 的 seed 成本放到
  admission 阶段；
- 如果业务必须立即响应完全 cold adapter，请求仍需要在 admission queue 等待；
- 上面这一轮最初使用同一份 Meow qkv 权重作为 9212/9213 的性能替身，因此只作为
  pre-seed 机制验证，不作为多 adapter 质量结论。

## Admission Pre-Seed Real3

为补掉同权重替身边界，本轮继续导出并部署真实 meow/oink/woof layer0 qkv
权重：

| adapter | Jetson port | weight dir |
|---|---:|---|
| qwen3_0p6b_meow | 9210 | `qwen3_meow_layer0_runtime` |
| qwen3_0p6b_oink | 9212 | `qwen3_oink_layer0_runtime` |
| qwen3_0p6b_woof | 9213 | `qwen3_woof_layer0_runtime` |

导出方式：

- 5090 上使用 `export_fused_qkv_lora_weights.py`；
- oink/woof 均导出为 `A=[1024,24]`、`B=[4096,24]`、`rank=24`、
  `scaling=2.0`；
- 从 5090 直接 `scp` 到 Jetson，不经过本地临时目录。

real3 prewarm 成本：

| prewarm adapter | TTFT | e2e | chunks |
|---|---:|---:|---:|
| qwen3_0p6b_meow | 4633.31 ms | 4647.30 ms | 3 |
| qwen3_0p6b_oink | 5182.32 ms | 5196.52 ms | 4 |
| qwen3_0p6b_woof | 5409.03 ms | 5424.14 ms | 3 |

prewarm 汇总：

- requests：3
- completed：3
- mean prewarm TTFT：5074.89 ms
- p95 prewarm TTFT：5386.36 ms
- max prewarm e2e：5424.14 ms

measured 阶段：

- completed：36/36
- mean TTFT：30.81 ms
- p95 TTFT：52.23 ms
- p99 TTFT：62.73 ms
- mean TPOT：3.64 ms
- p95 TPOT：5.31 ms
- SLO：1.0

trace 证据：

- provider trace 共 69 行；
- 非零 provider RTT 只出现在前 6 行，即 3 个 prewarm 请求及其 routed wrapper；
- 非零 provider ports 为 9210/9212/9213，分别对应 meow/oink/woof；
- 后续 measured 请求没有非零 provider roundtrip；
- measured 阶段主要是 `reuse`。

读法：

- 补齐真实 oink/woof qkv 权重后，admission pre-seed 仍能把 measured p95 TTFT
  控制在 52.23 ms，p95 TPOT 控制在 5.31 ms；
- 相比同权重替身的 46.05 / 4.43 ms，real3 略慢但仍和 warmed run 同量级；
- 因此“多个真实 adapter 首轮建 128-row bucket cache”的性能问题可以通过
  admission/pre-seed 从在线路径中移走。

## Admission Queue 并发验证

本轮补充了 `prewarm_summary.elapsed_ms`，用于区分单个 prewarm 请求耗时和
admission queue 的真实 wall-clock 等待时间。同时修正 benchmark 侧 OpenAI
`vllm_xargs` 注入逻辑：

- `edge_lora_scheduler_policy` 注入 adapter identity 后必须重新序列化为 JSON
  string，否则 OpenAI schema 会拒绝 dict；
- benchmark 别名 `edge_lora_break_layers` / `edge_lora_modules` 会被规范化为
  runtime materializer 能识别的 `layer_ids` / `module_names`；
- 自动补齐 `module_paths`、`provider_configs_by_module`、`wire_dtypes_by_module`，
  使 qkv prewarm 真正生成 `edge_lora_providers`；
- 新增 `--prewarm-bucket-rows`，用于显式写入
  `edge_lora_prewarm_bucket_rows`，把 admission 完成条件绑定到目标 bucket 行数；
- `prewarm_rows` / `prewarm_summary` 新增 queue wait 指标，用于区分 admission
  queue 排队时间和 provider RTT；
- `prewarm_rows` / `prewarm_summary` 进一步记录
  `admission_elapsed_ms`、`elapsed_ms` 和 `throughput_req_s`，用于把“排队 +
  prewarm 执行 + admission 放行”的总成本和 measured online latency 分开读；
- server 侧 `VLLM_EDGE_LORA_BREAK_LAYERS` 必须使用完整 layer name
  `model.layers.0.self_attn.qkv_proj`，不能只写 `0`。

中间发现了一个无效配置：

- 如果打开 `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1`，前台 prewarm 请求只会
  计算 exact shape，128-row bucket 由后台 async refresh 补齐；
- 这不适合 admission gate，因为 benchmark prewarm 返回时 bucket 可能还没准备好；
- 在该配置下，parallel prewarm measured 阶段仍出现大 TTFT：
  - prewarm elapsed：15104.26 ms；
  - measured mean TTFT：20300.55 ms；
  - measured p95 TTFT：21352.20 ms；
  - trace 中 measured 阶段又触发 256-row bucket miss。

有效的 foreground bucket 配置：

- 关闭 `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM`；
- 保留 `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`；
- prewarm 请求前台同步请求 128-row bucket；
- `prewarm_concurrency=3`，即 3 个 adapter admission prewarm 同时发起。

foreground bucket parallel 结果：

| prewarm adapter | TTFT | e2e |
|---|---:|---:|
| qwen3_0p6b_meow | 15047.98 ms | 15059.12 ms |
| qwen3_0p6b_oink | 15046.91 ms | 15058.22 ms |
| qwen3_0p6b_woof | 15040.50 ms | 15058.16 ms |

prewarm 汇总：

- requests：3
- completed：3
- wall-clock elapsed：15059.89 ms
- mean prewarm TTFT：15045.13 ms
- p95 prewarm TTFT：15047.87 ms

measured 阶段：

- completed：36/36
- mean TTFT：30.71 ms
- p95 TTFT：39.47 ms
- p99 TTFT：46.23 ms
- mean TPOT：3.96 ms
- p95 TPOT：5.26 ms
- SLO：1.0

trace 证据：

- trace rows：82；
- nonzero provider RTT：5；
- provider RTT sum：50080.47 ms；
- max provider RTT：20905.39 ms；
- 非零 RTT 只出现在 admission prewarm 前段；
- measured 阶段均为 `reuse`，没有新的 provider roundtrip。

读法：

- parallel foreground bucket 能保持 measured 阶段低 TTFT/TPOT，说明 prewarm 后的
  online serving 路径是正确的；
- 但它不降低 admission 等待，反而把 3 个 adapter 的 prewarm wall-clock 拉到约
  15.06 s；
- serial real3 的 admission wall-clock 约等于 max e2e 5.42 s，而 parallel real3
  foreground bucket 为 15.06 s；
- 因此当前 Jetson/provider 实现下，多个 adapter 的 128-row seed 不应 naive
  parallel；admission queue 需要限流、按 adapter 串行或小并发，并在放行前确认
  目标 bucket 已经可复用。

## 当前结论

- cold TTFT 的主要来源已经被证明是首轮 bucket seed 的 provider roundtrip 和排队。
- `cold-miss stale-first` 能把 p95 TTFT 从 15027.65 ms 降到 76.83 ms；
  per-adapter seed 后为 112.60 ms，仍然是两个数量级改善。
- per-adapter async refresh 改善了后台 seed 覆盖面：从只有一个 adapter started，
  变成三个 adapter 都能 started。
- bounded wait 没有在当前环境中带来质量收益，因为 5/50 ms 都没有 wait hit。
  要减少 zero-residual 风险，应做 admission pre-seed 或 bounded admission queue，
  而不是在在线 forward 路径等待。
- admission pre-seed serial 已证明：如果允许在 admission 阶段提前建 bucket，
  measured online p95 TTFT 可回到 46.05 ms，p95 TPOT 可到 4.43 ms。
- admission pre-seed real3 进一步证明：真实 meow/oink/woof qkv 权重下，
  measured online p95 TTFT 为 52.23 ms，p95 TPOT 为 5.31 ms。
- foreground bucket parallel 进一步证明：只有同步建好目标 bucket 后再放行，
  measured 阶段才能稳定回到 p95 TTFT 39.47 ms；但 naive 并发会把 admission
  wall-clock 拉到 15.06 s。
- CUDA/C++ fused provider 侧已经有原型和 trace backend；本阶段没有重复做
  fused unpack/dequant/GEMM，而是把剩余瓶颈进一步定位到 cold/admission 和
  serving 侧的放行/隐藏策略。
- stale-first 仍不是最终质量结论，因为 cold miss 时返回 zero residual，需要补
  quality check；admission pre-seed 也需要补任务输出质量实验。

## 阶段性收口

本阶段可以先结束在“实验节点”上：已经证明 cold/admission TTFT 是当前 online
tail 的主要来源，并且 benchmark-level admission pre-seed 能把 measured online
p95 TTFT 从 15s 级恢复到 40-50 ms 级。也同时证明了一个负结果：naive parallel
foreground bucket seed 不会降低 admission wall-clock，当前更支持
concurrency=1 或小并发的 admission queue。

尚未宣称完成的是生产级 runtime admission queue。原因是 residual cache 依赖真实
activation `x`，纯 scheduler 在 forward 前不能无中生有地预计算 residual；后续需要
在 serving/admission 层发起隐藏 prewarm 请求、确认目标 bucket 可 reuse，再放行真实
online 请求。

## 下一步

1. 做 quality check：比较 baseline/full residual、stale-first zero residual、
   admission pre-seed stale bucket 对任务输出的影响。
2. 把 admission queue 做成 scheduler/runtime 机制：
   - cold adapter 先进入 pre-seed queue；
   - 每次只允许有限个 128-row seed 打 Jetson，当前数据支持先用
     concurrency=1；
   - prewarm 必须是 foreground bucket seed，不能用后台 bucket prewarm 作为
     admission 完成条件；
   - seed 完成且目标 bucket 可 reuse 后再放入 online serving；
   - 超过 admission deadline 时再选择 stale-first fallback。
3. 把 prewarm trace 和 measured trace 分文件，避免后台/admission RTT 被误读成
   online latency。

## Artifacts

- `openai_8016_coldttft_baseline_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_stalefirst_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_stalefirst_peradapter_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_stalefirst_peradapter_warmed_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_bounded5_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_bounded50_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_admission_preseed_serial_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_admission_preseed_real3_r12_t24_req36_20260701.json`
- `openai_8016_coldttft_admission_preseed_real3_parallel_r12_t24_req36_20260701.json`
- `openai_edge_8016_coldttft_baseline_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_stalefirst_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_stalefirst_peradapter_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_bounded5_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_bounded50_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_admission_preseed_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_admission_preseed_real3_trace_20260701.jsonl`
- `openai_edge_8016_coldttft_admission_preseed_real3_parallel_trace_20260701.jsonl`
