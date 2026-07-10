# Warmed/prewarmed three-mode TPOT-optimized comparison（2026-07-02）

## 目标

用 2026-07-01 之后的 TPOT 优化路径重新跑一次三模式同场对比，把
`all_cloud_hot`、`all_cloud_cache_limited` 和 `ours_edge_owned` 的 TTFT、
TPOT、e2e 放进同一张表。2026-07-02 已用修正后的公平 warm serving
口径复跑，并以本节结果作为最终三模式阶段表。

本次采用 warmed/prewarmed online serving 口径：

- cloud hot-cache：云侧 LoRA 已加载；
- cloud cache-limited：云侧 LoRA cache slots=2，测量前只 warm 2 个
  cache slots；测量阶段访问第 3 个 adapter 时仍会触发 load/evict；
- ours edge-owned：edge qkv provider 预热 128-row bucket 后再统计 measured
  online 请求；adapter 本身按端侧 owned + prewarmed 常驻口径计算。

## 配置

| item | value |
|---|---|
| server | 5090 GPU3, OpenAI API port 8016 |
| base model | Qwen3-0.6B |
| adapters | meow / oink / woof, 3 real adapters |
| workload | hot_cold |
| request rate | 8 req/s |
| requests per mode | 24 |
| max tokens | 8 |
| cloud cache slots | 2 |
| edge cache slots | 2 configured; ours `edge_prefetch_all` 后 3 adapters 常驻 |
| ours edge provider | Jetson 9210/9212/9213 qkv workers |
| ours wire dtype | INT8 |
| ours codec backend | torch_cuda |
| ours row bucket | 128 |
| ours async refresh | enabled |
| ours stale residual N | 8 |

## 三模式 measured online 结果

| mode | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 24/24 | 32.30 ms | 5.87 ms | 71.90 ms | 10.50 req/s | 1.00 | 7.95 GiB | 1.00 |
| all-cloud cache-limited | 24/24 | 204.90 ms | 5.18 ms | 232.75 ms | 10.49 req/s | 0.92 | 7.45 GiB | 1.00 |
| ours edge-owned prewarmed | 24/24 | 34.66 ms | 5.33 ms | 70.75 ms | 10.51 req/s | 1.00 | 6.45 GiB | 0.00 |

公平 warmup 账本：

| mode | preload records | cloud resident | edge resident | measured cloud load events | measured edge load events | cache hit rate |
|---|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 3 | 3 | 0 | 0 | 0 | 1.000 |
| all-cloud cache-limited | 2 | 2 | 0 | 3 | 0 | 0.875 |
| ours edge-owned prewarmed | 3 | 0 | 3 | 0 | 0 | 1.000 |

## 直接对比

| comparison | delta |
|---|---:|
| ours p95 TTFT vs hot-cache | +2.36 ms |
| ours p95 TTFT vs cache-limited | -170.24 ms |
| ours p95 TPOT vs hot-cache | -0.54 ms |
| ours p95 TPOT vs cache-limited | +0.14 ms |
| ours p95 e2e vs hot-cache | -1.15 ms |
| ours p95 e2e vs cache-limited | -162.00 ms |
| ours throughput vs hot-cache | +0.013 req/s |
| ours throughput vs cache-limited | +0.019 req/s |
| cloud memory saved vs hot-cache | 1.50 GiB |
| cloud memory saved vs cache-limited | 1.00 GiB |
| privacy exposure delta | -1.00 |

## Ours prewarm 成本

Ours measured online 指标不包含 prewarm 请求。prewarm 阶段单独记录如下：

| metric | value |
|---|---:|
| prewarm requests | 3 |
| completed | 3 |
| wall-clock elapsed | 110.53 ms |
| mean TTFT | 29.07 ms |
| p95 TTFT | 36.32 ms |
| mean e2e | 36.39 ms |
| p95 e2e | 43.69 ms |
| mean queue wait | 40.06 ms |
| p95 queue wait | 72.90 ms |
| mean admission elapsed | 76.47 ms |
| p95 admission elapsed | 105.37 ms |

## 读法

- 在公平 warm serving 口径下，ours 和 all-cloud hot-cache 已经非常接近：
  p95 TTFT 只慢 2.36 ms，p95 TPOT 快 0.54 ms，p95 e2e 快 1.15 ms。
- 相对 all-cloud cache-limited，ours 明显更优：p95 TTFT 低 170.24 ms，
  p95 e2e 低 162.00 ms，SLO 为 1.00 vs 0.92。
- TPOT 优化后的 ours p95 TPOT 为 5.33 ms，和 hot-cache 的 5.87 ms、
  cache-limited 的 5.18 ms 同量级；它不再是本轮主要瓶颈。
- Ours 的 cloud-side adapter memory 为 0，cloud total memory 为 6.45 GiB；
  cloud baseline 仍暴露 adapter，privacy exposure 为 1.00。Ours 把 3 个
  adapter 计入 edge resident，估计 edge adapter memory 为 1.50 GiB。

## 边界

- 这是 3 个真实 adapter 的 warmed/prewarmed run，不是 10/50/100 adapter 大矩阵。
- 本表已经采用修正后的公平 warmup 口径：`all_cloud_hot` preload 全部
  adapter；`all_cloud_cache_limited` 只 preload 2 个 cache slots；`ours`
  preload/预热全部 3 个端侧 adapter，并且 measured 阶段 edge load events=0。
- Prewarm 成本本轮只有 110.53 ms，明显低于上一轮 14.77 s；这说明 provider
  bucket/cache 已处在 warm serving 状态。论文或汇报中应把 prewarm 成本单独列为
  startup/admission 成本，不并入 measured online TTFT/TPOT/e2e。
- 本次不开 alias，原因是 10-adapter alias run 暴露了一个实验脚本边界：
  provider port map 使用原始 adapter name，而 alias request name
  `qwen3_0p6b_oink_alias_1` 没有正确映射到 9212，导致第二个 prewarm 仍打到
  9210 并触发 provider timeout。
- Prewarm 成本仍存在，但在非 serverless、服务启动前 warmup 的口径下，它属于
  serving admission/startup 成本，不计入用户可见 measured online TTFT/TPOT/e2e。
- 已修复 benchmark 侧 alias-aware provider port mapping：alias adapter 会保留
  source adapter identity，并用 source name 查 provider port map。
- 已修复 suite runner 侧 ours-only 参数透传：`--ours-extra-body-json-file`、
  `--ours-edge-provider-port-by-adapter-json` 和 `--ours-prewarm-*` 只会传给
  `ours_edge_owned`，不会污染两个 all-cloud baseline。
- 下一步若要更新最终 claim，需要把同样的公平 warm serving 口径扩展到
  10/50/100 adapters、Zipf/hot_cold、r2/r4/r8/r16 的完整三模式矩阵。

## 压力验证 smoke：10 logical adapters

为了验证“ours 与 hot-cache 同级”是否能在更大压力下保持，先跑一个小压力
阶梯，而不是直接进入完整大矩阵：

| item | value |
|---|---|
| adapter count | 10 logical adapters, alias from 3 real adapters |
| workload | hot_cold |
| request rate | 8 req/s first; 16 req/s planned but not reached |
| requests | 48 |
| cloud cache slots | 2 |
| edge policy | same qkv-only INT8 torch_cuda bucket-prewarm path |

修复前已完成的 cloud baseline：

| mode | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | load events | cache hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache, a10 r8 | 48/48 | 33.85 ms | 5.54 ms | 70.55 ms | 8.75 req/s | 1.00 | 0 | 1.000 |
| all-cloud cache-limited, a10 r8 | 48/48 | 355.75 ms | 6.01 ms | 394.77 ms | 8.76 req/s | 0.75 | 17 | 0.646 |

Ours 在 `a10 r8` 的 prewarm 阶段没有完成。第一个 prewarm 请求路由到
Jetson `9210` 后，cloud engine 在 `_recv_frame` 等 provider response 时
触发 `TimeoutError: timed out`；vLLM `EngineCore` 将该异常视为 fatal error，
随后 8016 server shutdown，Jetson `9210` provider 也不可用。`9212/9213`
仍存活。

这个 smoke 的结论是：

- 更高 adapter pressure 下，cloud cache-limited 的弱点被明显放大：
  10 logical adapters、slots=2 时 measured load events 从 3-adapter 的 3 次
  增加到 17 次，p95 TTFT 到 355.75 ms，SLO 降到 0.75。
- 但当前还不能 claim ours 在 10-adapter pressure 下仍与 hot-cache 同级；
  因为 ours 跑到 measured online 前，先暴露了 provider timeout/fault isolation
  问题。
- 下一步需要先解决 edge provider timeout 不能杀死 EngineCore 的问题：provider
  失败应转成 bounded fallback/stale residual/skip residual，而不是导致 cloud
  serving 进程退出。修复后再复跑 `a10 r8/r16` 三模式 pressure smoke。

## Provider timeout fallback 修复后复跑

针对上面的 fatal error，已修改 `vllm/lora/edge_lora_provider.py`：

- 前台 `_request_remote_delta` 的 `OSError` / `TimeoutError` /
  `ConnectionError` / `RuntimeError` 会被 `_call_single_adapter` 捕获；
- 捕获后记录 `provider_fallback=true`、错误类型和原因，并返回 `None`，即跳过
  本次 remote residual，而不是把异常抛到 EngineCore；
- async refresh future 失败时，`_finish_async_refresh` 也会消费异常并写
  fallback trace，避免后台 refresh 的异常在后续 wait/finish 时杀死引擎；
- 出错 socket 会被关闭，避免复用半死连接。

验证：

| check | result |
|---|---|
| remote py_compile | pass |
| targeted pytest | 2 passed |
| 8016 after fallback | survived provider timeout; `/v1/models` remained 200 |

为了把 failure 变成 bounded error，又生成了 5s provider timeout 的
extra-body：

- `openai_edge_lora_extra_body_layer0_qkv_only_int8_scheduler_prewarm_timeout5_20260702.json`

短 timeout 但未加严格 prewarm gate 时，`a10 r8` 的 ours 曾经继续进入
measured，并得到 p95 TTFT 40.76 s。这张结果现在只保留为 fault-tolerance
诊断，不再作为 warm serving 性能结果，因为它违反了“prewarm 必须先健康完成”
的口径。

随后 benchmark 增加了严格 prewarm gate：

- `--require-prewarm-success`：prewarm 不达标则不发送 measured 请求；
- `--prewarm-max-ttft-ms` / `--prewarm-max-e2e-ms`：用于定义健康 warmup
  阈值。本轮 pressure smoke 使用 2000 ms；
- 如果 gate 失败，JSON 写入 `measured_skipped=true` 和 `prewarm_gate.reasons`。

严格 gate 后的 `a10 r8` 结果如下：

| mode | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | edge memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache, a10 r8 | 48/48 | 35.14 ms | 5.20 ms | 67.65 ms | 8.76 req/s | 1.00 | 11.45 GiB | 0.00 GiB |
| all-cloud cache-limited, a10 r8 | 48/48 | 363.56 ms | 5.81 ms | 400.39 ms | 8.74 req/s | 0.69 | 7.45 GiB | 0.00 GiB |
| ours edge-owned, a10 r8 | skipped | n/a | n/a | n/a | n/a | n/a | 6.45 GiB | 5.00 GiB |

Ours strict prewarm gate：

| metric | value |
|---|---:|
| expected prewarm requests | 10 |
| completed prewarm requests | 10 |
| failed prewarm requests | 0 |
| p95 prewarm TTFT | 5207.10 ms |
| max prewarm TTFT | 5208.26 ms |
| p95 prewarm e2e | 5213.85 ms |
| max prewarm e2e | 5215.09 ms |
| gate threshold | 2000 ms |
| gate result | failed |
| measured result | skipped |
| gate reasons | `prewarm_ttft_exceeded`, `prewarm_e2e_exceeded` |

Provider trace 统计：

| metric | value |
|---|---:|
| trace rows | 60 |
| direct fallback rows | 19 |
| routed fallback metas | 19 |
| nonzero provider RTT count | 14 |
| mean nonzero provider RTT | 6646.97 ms |
| p95 nonzero provider RTT | 9859.19 ms |
| max nonzero provider RTT | 19643.02 ms |

读法：

- 修复后，provider timeout 不再杀死 EngineCore，这是稳定性上的进展。
- 严格 serving 口径下，ours 不能进入 measured：prewarm 虽然 10/10 返回，但
  p95/max 已经超过 5.2s，没有建立健康 warm state。
- 因此不能把这轮 ours 与 hot-cache 做 latency 同级对比；正确结论是
  `a10 r8` 暴露了 prewarm/provider tail，warm serving 前置条件不成立。
- 因为 `a10 r8` 已经在 prewarm gate 失败，`a10 r16` 暂缓；直接继续跑只会消耗
  机器并产生更差的 tail。
- 下一步应把目标从“继续扩大矩阵”收敛为 provider path 修复：
  1. prewarm 不能只看 HTTP completed，必须证明 provider/cache ready；
  2. provider timeout 需要覆盖 connect/send/recv 的完整 RPC wall time；
  3. prewarm/admission 需要限制每个 provider/adapter 的并发和重试；
  4. 对失败 adapter 使用 stale/zero residual 后应短期熔断，避免同一个坏端口反复
     触发 5s/10s tail；
  5. Jetson 9210 worker 需要定位为什么会在 a10 prewarm 下反复 timeout。

## Prewarm readiness gate 修复

为避免再次把“HTTP 请求返回”误当成“edge residual/cache 已经 warm 好”，本轮
对实验 harness 和 provider 做了两处修复：

- provider 侧：当 metadata 明确带 `edge_lora_prewarm=true` 时，同步 remote
  delta 请求会按 `edge_lora_prewarm_bucket_rows` 对应的 bucket shape 执行并写入
  cache。这样 prewarm 请求不再只缓存当前短 prompt 的 exact shape，而是为后续
  serving 目标 bucket 建 cache。
- benchmark 侧：新增 provider readiness gate。除 HTTP success、TTFT/e2e
  阈值外，可以读取服务端 `VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL` 的 prewarm
  增量，并检查：
  - `provider_fallback=false`；
  - provider trace 非空；
  - 观测到的 adapter identity 覆盖所有预期 adapters；
  - `cache_entries > 0`；
  - `provider_roundtrip_ms` 不超过阈值。

新增参数：

| flag | purpose |
|---|---|
| `--require-prewarm-provider-ready` | 要求 provider/cache ready 才进入 measured |
| `--prewarm-provider-trace-jsonl` | 指向 8016 server 已配置写入的 provider trace |
| `--prewarm-max-provider-roundtrip-ms` | 限制 prewarm provider RTT |

注意：provider trace 是 vLLM server 进程写入的，不是 benchmark 客户端写入的。
因此复跑时必须先用 `VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL=<path>` 启动 8016，
再把同一个 `<path>` 传给 benchmark。否则 provider-ready gate 会因为没有
trace 而失败。

## Readiness gate 复跑与问题定位

修复后复跑 `a10 r8` 三模式，启动新的 8016 server，并将 provider trace 指向：

`multiLora/experiments/openai_edge_8016_readiness_gate_trace_20260702.jsonl`

本轮 baseline 结果：

| mode | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 48/48 | 37.65 ms | 5.74 ms | 80.30 ms | 8.76 req/s | 1.00 |
| all-cloud cache-limited | 48/48 | 244.94 ms | 5.35 ms | 274.68 ms | 8.77 req/s | 0.83 |
| ours edge-owned | skipped | n/a | n/a | n/a | n/a | n/a |

Ours 被新的 readiness gate 正确拦下：

| metric | value |
|---|---:|
| expected prewarm requests | 10 |
| completed prewarm requests | 10 |
| max prewarm TTFT | 5570.46 ms |
| max prewarm e2e | 5577.88 ms |
| provider trace rows / events | 20 / 30 |
| provider fallback events | 14 |
| fallback error type | `TimeoutError` |
| adapter identities covered | 10 / 10 |
| max cache entries | 3 |
| p95 provider RTT | 5478.37 ms |
| max provider RTT | 5478.37 ms |
| gate result | failed |
| gate reasons | `prewarm_ttft_exceeded`, `prewarm_e2e_exceeded`, `provider_fallback_during_prewarm`, `provider_roundtrip_exceeded` |

这说明修复后的 gate 已经起作用：HTTP 请求虽然都返回，但 provider/cache 没有
健康 ready，所以 measured 阶段不会被执行。

### 当前问题的直接证据

1. 端口路由不是主要问题。

   Provider trace 中 10 个 alias adapter 都被观测到，且前三个 source adapter
   分别打到了预期端口：

   - meow alias 0 -> 9210；
   - oink alias 1 -> 9212；
   - woof alias 2 -> 9213。

2. 前三个物理 adapter 的 bucket-128 RPC 本身已经很慢。

   - meow alias 0: provider RTT 4193.68 ms；
   - oink alias 1: provider RTT 5478.37 ms；
   - woof alias 2: provider RTT 5013.85 ms。

   这说明即使没有后续 alias 重复 warm，当前 Jetson/provider bucket prewarm
   路径也不是 30-50 ms 级。

3. alias cache identity 导致重复 warm。

   10 个逻辑 adapter 实际只来自 3 个物理 LoRA source，但 provider cache key
   使用的是 alias identity，例如：

   - `qwen3_0p6b_meow_alias_0`
   - `qwen3_0p6b_meow_alias_3`
   - `qwen3_0p6b_meow_alias_6`
   - `qwen3_0p6b_meow_alias_9`

   它们虽然共享同一份 meow 权重和同一 Jetson 9210 worker，但 cache key 不同，
   因此后续 alias 不能复用 alias 0 已经建立的 bucket cache，而是继续发新的
   remote delta 请求。

4. 直接 worker probe 也 timeout。

   从 5090 绕过 vLLM/OpenAI，直接调用 Jetson worker：

   - 9210 rows=128 timeout；
   - 9210 rows=26 timeout；
   - 9210 rows=10 timeout；
   - 9212/9213 同样 timeout。

   这把问题进一步下沉到 Jetson worker/协议/连接状态，而不是 OpenAI serving
   层或 readiness gate 本身。

5. Jetson worker 是单连接串行 accept-loop，容易被一个坏连接卡住。

   `remote_lora_block_persistent_cuda_server.cu` 的结构是：

   - accept 一个连接；
   - 在该连接内循环 `recv -> compute -> send`；
   - 连接关闭后才 accept 下一个连接。

   当前 `ss` 显示每个端口只有一个 fd 被 worker 进程持有，同时有多个来自
   5090 的 ESTAB/CLOSE-WAIT 连接排队。这说明 worker 很可能卡在当前连接的
   compute/send/recv 中，后续 direct probe 虽然 TCP 连接建立了，但没有被 worker
   accept/处理，所以客户端最终 timeout。

### 当前判断

这轮问题不是单一的 “prewarm 没做完”，而是两个问题叠加：

1. **物理路径慢/卡住**：Jetson qkv worker 的直接 RPC 已经可以超 5s 甚至
   20s timeout，说明 worker 或 socket 状态不健康。
2. **逻辑 alias 放大压力**：10 个 logical adapter 只对应 3 个 physical LoRA，
   但 cache identity 按 alias 区分，导致本该复用的 source cache 被重复 warm，
   进一步把单连接 worker 打爆。

因此后续优化应先做两步小实验，而不是继续扩大 benchmark：

1. 重启 Jetson 9210/9212/9213 worker 后，立即跑 direct worker probe：
   rows=10/26/128，分别记录 RTT 和 server meta。若重启后 direct probe 仍慢，
   优先修 worker/protocol；若 direct probe 恢复到几十 ms，再查 vLLM provider
   长连接和 cache identity。
2. 增加 `edge_lora_physical_adapter_identity` 或类似字段，让 alias adapter
   可以按物理 source 共享 provider cache，同时保留 logical adapter 名称用于
   workload/cache baseline 统计。

## 2026-07-02 二次定位：为什么 prewarm 通过后正式测量仍会坏

### 本轮修复了什么

1. 清理 8016 旧服务。

   之前 8016 同时存在两个 vLLM API server 监听同一端口，一个旧服务、一个新服务。
   这会导致请求随机落到不同进程，表现为 trace 为空或结果不稳定。清理后只保留
   单实例 8016，再重新启动带 `physical_bucket32_v4` trace 的服务。

2. 修复 alias identity。

   10 个 logical adapter 实际只来自 3 个 physical LoRA source。修复后 provider
   cache identity 使用 `edge_lora_physical_adapter_identity`，使 alias adapter
   共享同一个物理 adapter cache。

3. 修复多 adapter 端口映射。

   之前虽然传入了：

   - meow -> 9210；
   - oink -> 9212；
   - woof -> 9213。

   但 runtime metadata 中单一 `edge_lora_provider_port=9210` 会覆盖物理 identity
   对应的端口映射，导致 oink/woof 也可能走 9210。修复后
   `edge_lora_provider_port_by_adapter` 优先于单一默认端口。

4. 修正 readiness gate 的 provider identity 口径。

   prewarm 仍发送 10 个 alias 请求，但 provider readiness 应按 3 个 physical
   adapter 判断，而不是按 10 个 logical alias 判断。

### 修复后的 gate 结果

复跑文件：

- `openai_8016_a10_ours_physical_bucket32_v5_r8_20260702.json`
- `openai_edge_8016_physical_bucket32_v4_trace_20260702.jsonl`

prewarm gate 已通过：

| metric | value |
|---|---:|
| expected prewarm requests | 10 |
| expected provider identities | 3 |
| max prewarm TTFT | 46.67 ms |
| max prewarm e2e | 52.42 ms |
| provider trace rows / events | 21 / 31 |
| provider fallback events | 0 |
| adapter identities covered | 3 / 3 |
| max cache entries | 3 |
| max provider RTT | 1330.69 ms |
| gate result | passed |

这说明在 warm serving 口径下：

- base engine ready；
- edge adapter/provider path ready；
- alias cache 已收敛到 3 个物理 adapter；
- provider fallback 已消失；
- prewarm 阶段 TTFT 可以做到几十 ms。

### 正式测量的新问题

同一轮 v5 正式测量仍然出现严重尾延迟：

| metric | value |
|---|---:|
| completed | 48 / 48 |
| mean TTFT | 23132.89 ms |
| p95 TTFT | 27308.07 ms |
| mean TPOT | 102.84 ms |
| p95 TPOT | 251.18 ms |
| throughput | 1.71 req/s |
| SLO | 0.04 |

直接原因不是 prewarm 失败，也不是 provider fallback，而是正式测量阶段出现了
更大的动态 batch shape，触发同步 remote residual：

| adapter | actual rows | provider RTT | reason |
|---|---:|---:|---|
| meow | 320 | 12952.84 ms | `shape_device_dtype_mismatch` |
| oink | 192 | 8168.29 ms | `shape_device_dtype_mismatch` |
| meow | 64 | 3948.64 ms | `shape_device_dtype_mismatch` |
| woof | 64 | 2599.14 ms | `shape_device_dtype_mismatch` |

trace 中还出现一次 21.12s 的大 response roundtrip，payload 约 0.5 MiB request /
2.0 MiB response。这说明大 shape 同步 RPC 会直接阻塞 TTFT。

### 为什么会这样

当前 bucket cache 是按输出 row 数建 key：

- prewarm 配置是 bucket32，所以只保证 32-row residual cache ready；
- `_bucket_cache_key()` 会把实际 rows 向上取整到 bucket size 的倍数；
- 正式 serving 时，vLLM 会把并发请求合成更大的 batch，例如 64、192、320 rows；
- 这些 shape 不命中 32-row cache，于是 provider 进入
  `shape_device_dtype_mismatch`，同步向 Jetson 请求更大的 residual；
- Jetson worker 的 server compute 很小，但 socket response/传输大 payload 会变成
  秒级，最终把 TTFT 拉到 20s 量级。

因此当前真正的问题是：

> readiness gate 证明“小 bucket warm path”已经可用，但正式 serving 的动态 batch
> shape 会绕开这个 cache，重新进入大 shape 同步远程 residual 路径。

这不是 all-cloud baseline 的问题，也不是冷启动问题，而是 edge-owned adapter
provider 在高并发 batching 下缺少 bounded large-shape miss 策略。

### 当前代码状态

已完成并验证的代码修复：

- `multi_adapter_request_rate_benchmark.py`
  - 注入 logical/physical adapter identity；
  - 多端口映射不再写回单一 `edge_lora_provider_port`；
  - readiness gate 按 physical provider identity 判断。
- `edge_lora_provider.py`
  - provider cache identity 优先使用 physical identity；
  - adapter port map 优先于默认端口；
  - scheduler prewarm 使用 bucket shape。
- `punica_base.py`、`gpu_input_batch.py`、`gpu/lora_utils.py`
  - token/metadata identity 传递改为优先 physical identity。

已跑测试：

- 5090 targeted pytest：
  - `test_edge_lora_provider_uses_physical_identity_for_alias_cache`
  - `test_edge_lora_provider_prefers_adapter_port_map_for_physical_identity`
  - `test_edge_lora_provider_scheduler_prewarm_syncs_bucket_cache`
  - 结果：3 passed。
- 本地 `py_compile`：
  - `multi_adapter_request_rate_benchmark.py`
  - `edge_lora_provider.py`
  - `tests/lora/test_layers.py`
  - 结果：通过。

本地没有安装 pytest，因此本地 pytest 未执行。

### 下一步目标

下一步不应继续扩大 benchmark，而应专门解决 large-shape miss：

1. 实现 bounded large-shape miss 策略。

   当已有 32-row/小 bucket cache 且正式 serving 出现 64/192/320 rows miss 时，
   不允许同步拉大 residual 阻塞 TTFT。可选策略：

   - skip residual；
   - 使用已有 stale residual 的可覆盖部分；
   - 将大 batch 按 adapter/row bucket 拆成 bounded chunks；
   - 后台异步刷新更大 bucket，但前台请求先返回。

2. 增加 provider trace 字段。

   明确记录：

   - actual rows；
   - request rows；
   - cache hit key；
   - miss reason；
   - 是否走 bounded fallback；
   - 是否触发 background refresh。

3. 复跑三模式同场对比。

   在 bounded large-shape miss 后再比较：

   - all-cloud hot-cache；
   - all-cloud cache-limited；
   - ours edge-owned。

   指标仍然是 TTFT、TPOT、e2e、throughput、SLO，并额外报告 provider fallback /
   bounded fallback 次数。

## 2026-07-02 优化结果：bounded large-shape miss

### 改动

新增实验开关：

- `VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS=1`

它只处理这一类场景：

- provider 已经有同一个 physical adapter 的较小 bucket cache；
- 当前正式 serving 出现更大的 batch row shape；
- 大 shape 不命中当前 cache，会触发 `shape_device_dtype_mismatch`；
- 如果继续同步 remote residual，会把 TTFT 拉到秒级。

开启后，前台请求不再同步等待大 shape residual，而是：

1. 复用已有小 bucket residual 可覆盖的 rows；
2. 对未覆盖 rows 返回 0 residual；
3. 后台异步刷新更大 bucket；
4. trace 记录 `bounded_large_shape_miss_*` 字段。

这比全局 `COLD_MISS_STALE_FIRST` 更窄：它不改变初始 cold miss/prewarm 行为，只处理
已经有 cache 后的 large-shape miss。

### 单元测试

新增 targeted test：

- `test_edge_lora_provider_bounded_large_shape_miss_uses_small_cache`

验证内容：

- 先建立 8-row cache；
- 再请求 12 rows；
- 前 8 rows 复用 cache；
- 后 4 rows 返回 0 residual；
- 不走前台同步大 residual；
- 后台启动 16-row refresh。

5090 targeted pytest：

```text
4 passed, 293 deselected
```

### 复跑结果

复跑文件：

- `openai_8016_a10_ours_physical_bucket32_bounded_v6_r8_20260702.json`
- `openai_edge_8016_physical_bucket32_bounded_v6_trace_20260702.jsonl`

同一 workload：10 logical alias adapters、3 physical adapters、request-rate=8、
48 requests、max_tokens=8、prewarm bucket32。

| version | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v5 physical bucket32 | 48/48 | 23132.89 ms | 27308.07 ms | 102.84 ms | 251.18 ms | 23852.71 ms | 27446.98 ms | 1.71 req/s | 0.04 |
| v6 bounded large-shape miss | 48/48 | 25.33 ms | 31.37 ms | 3.13 ms | 4.63 ms | 46.34 ms | 57.52 ms | 8.77 req/s | 1.00 |

效果：

- mean TTFT 从 23.13s 降到 25.33ms；
- p95 TTFT 从 27.31s 降到 31.37ms；
- throughput 从 1.71 req/s 恢复到 8.77 req/s；
- SLO 从 0.04 恢复到 1.00。

### trace 证据

v6 trace：

| metric | value |
|---|---:|
| trace rows | 103 |
| provider fallback events | 0 |
| bounded large-shape miss events | 4 |
| stale/reuse events | 54 |
| max provider RTT | 2633.06 ms |
| mean provider RTT | 91.33 ms |

bounded examples：

| adapter | actual shape | source cache | covered rows | zero rows | foreground RTT |
|---|---:|---:|---:|---:|---:|
| meow | [33, 4096] | [32, 4096] | 32 | 1 | 0.0 ms |
| meow | [33, 4096] | [32, 4096] | 32 | 1 | 0.0 ms |
| oink | [33, 4096] | [32, 4096] | 32 | 1 | 0.0 ms |

trace 中仍能看到后台 refresh 的 provider RTT，例如 max 2633.06 ms，但它不再进入
前台 TTFT。

注意：trace 顶层 `provider_port` 仍可能显示默认 9210；实际请求端口应看
`provider_request_port`。本轮实际远程请求端口为：

- meow: 9210；
- oink: 9212；
- woof: 9213。

### 当前结论

这次优化验证了前面的定位：

> 高 TTFT 的核心不是 base 模型、prewarm 或 Jetson GEMM，而是正式 serving
> 的动态 batch shape miss 触发了同步大 residual RPC。

bounded large-shape miss 把这条同步路径从前台移除后，ours edge-owned 的 TTFT、
TPOT、e2e、throughput 都恢复到 all-cloud hot-cache 同级。

### 剩余任务

1. 做质量影响实验。

   bounded large-shape miss 会对未覆盖 rows 返回 0 residual，因此需要用 GSM8K /
   中文纠错等任务测量 accuracy/quality retention，确认性能收益是否可接受。

2. 优化 residual 覆盖策略。

   当前只复用前 N rows。更合理的策略可能是：

   - 按 token/adapter row 分组做 bounded chunks；
   - 对未覆盖 rows 使用上一次同 adapter residual 的统计近似；
   - admission/scheduler 侧避免生成过大的 per-adapter row group。

3. 复跑三模式公平对比。

   使用 v6 bounded 实现重新跑：

   - all-cloud hot-cache；
   - all-cloud cache-limited；
   - ours edge-owned bounded。

   表格中必须同时包含 TTFT、TPOT、e2e、throughput、SLO、provider fallback、
   bounded fallback 次数。

## 2026-07-02 bounded v6 三模式同场对比

在同一 8016 bounded v6 服务上复跑三模式：

- all-cloud hot-cache；
- all-cloud cache-limited；
- ours edge-owned bounded。

配置：

- 10 logical alias adapters；
- 3 physical animal adapters；
- request-rate=8；
- 48 requests；
- hot/cold workload；
- max_tokens=8；
- ours 使用 bucket32 prewarm 和 `VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS=1`。

结果文件：

- `openai_8016_bounded_v6_compare_a10_all_cloud_hot_r8_20260702.json`
- `openai_8016_bounded_v6_compare_a10_all_cloud_cache_limited_r8_20260702.json`
- `openai_8016_bounded_v6_compare_a10_ours_edge_owned_r8_20260702.json`

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | throughput | SLO | cloud mem | privacy exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 48/48 | 27.23 ms | 36.94 ms | 3.54 ms | 5.21 ms | 51.94 ms | 69.97 ms | 8.76 req/s | 1.00 | 11.45 GiB | 1.0 |
| all-cloud cache-limited | 48/48 | 85.97 ms | 261.06 ms | 4.08 ms | 6.99 ms | 114.53 ms | 291.80 ms | 8.76 req/s | 0.81 | 7.45 GiB | 1.0 |
| ours edge-owned bounded | 48/48 | 26.60 ms | 36.02 ms | 3.21 ms | 4.83 ms | 48.49 ms | 69.17 ms | 8.77 req/s | 1.00 | 6.45 GiB | 0.0 |

结论：

- ours bounded 的 TTFT/TPOT/e2e/throughput 已经和 all-cloud hot-cache 同级；
- ours bounded 明显优于 all-cloud cache-limited 的 p95 TTFT/e2e 和 SLO；
- ours bounded 不把 adapter 放到云侧，因此 privacy exposure 为 0；
- cloud 侧 estimated total memory 只包含 base model，ours 为 6.45 GiB；
- 代价是 edge 侧需要持有 adapter，当前估算为 5.0 GiB。

### quality smoke

为了检查 bounded 是否只是靠“截断/失败/少生成”换性能，额外做了两个小质量 smoke：

1. GSM8K short-answer，20 requests：

   - all-cloud hot-cache: 0/20；
   - ours bounded: 0/20。

2. copy-exact，20 requests：

   - all-cloud hot-cache: 0/20；
   - ours bounded: 0/20。

结果文件：

- `openai_8016_quality_short_all_cloud_hot_a10_r4_20260702.json`
- `openai_8016_quality_short_ours_bounded_gate5s_a10_r4_20260702.json`
- `openai_8016_quality_short_bounded_vs_cloud_eval_20260702.json`
- `openai_8016_quality_copy_all_cloud_hot_a10_r4_20260702.json`
- `openai_8016_quality_copy_ours_bounded_gate5s_a10_r4_20260702.json`
- `openai_8016_quality_copy_bounded_vs_cloud_eval_20260702.json`

这两个 quality smoke 的 baseline 本身都是 0/20，因此不能证明 bounded 质量无损。
它们只能说明：

- bounded 没有导致请求失败；
- bounded 没有明显减少生成 token；
- bounded 在这些弱任务口径下没有比 all-cloud hot-cache 更低的 target hit；
- 当前 animal LoRA + GSM8K/copy prompts 不是合适的正式 quality benchmark。

同时，v5 与 v6 同 workload 输出文本对比显示：

- common requests: 48；
- success 相同: 48/48；
- generated token count 相同: 38/48；
- exact generated text 相同: 4/48。

这说明 bounded large-shape miss 会改变模型输出，不能在论文/汇报中 claim
“质量无损”。更合理的表述是：

> bounded large-shape miss 是一个 latency guard：它证明可以把 provider tail 从前台
> TTFT 中移除，但需要后续用更强任务和更合适 adapter 校准 quality-retention。

### 当前收敛判断

本阶段已经完成：

- 定位：TTFT tail 来自正式 serving 动态 batch 的 large-shape cache miss；
- 修复：bounded large-shape miss 把大 residual RPC 移到后台；
- 验证：a10/r8 三模式中，ours bounded 达到 hot-cache 同级性能；
- 限制：质量保持尚未证明，当前 quality smoke baseline 太弱。

下一阶段应转向 quality-retention，而不是继续只优化 latency。

## 2026-07-02 cloud baseline 优势边界：latency 与 throughput

问题：

> 相比 all-cloud hot-cache 和 all-cloud cache-limited 两种 baseline，ours 的延迟和
> 吞吐是否能有优势？

为避免只在 request-rate=8 的 offered-load 下看不出吞吐差异，补跑
request-rate=16/32，并合并 bounded v6 的 request-rate=8 结果。

配置：

- 10 logical alias adapters；
- 3 physical animal adapters；
- hot/cold workload；
- max_tokens=8；
- request-rate = 8 / 16 / 32；
- request count: r=8 为 48，r=16/32 为 64；
- ours 使用 bounded large-shape miss。

结果文件：

- `openai_8016_bounded_v6_compare_a10_*_r8_20260702.json`
- `openai_8016_bounded_v6_advantage_a10_*_r16_20260702.json`
- `openai_8016_bounded_v6_advantage_a10_*_r32_20260702.json`
- 汇总：`openai_8016_bounded_v6_cloud_advantage_summary_20260702.json`

### 三模式压力表

| rate | mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | privacy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | all-cloud hot-cache | 36.94 ms | 5.21 ms | 69.97 ms | 8.76 req/s | 1.00 | 1.0 |
| 8 | all-cloud cache-limited | 261.06 ms | 6.99 ms | 291.80 ms | 8.76 req/s | 0.81 | 1.0 |
| 8 | ours edge-owned bounded | 36.02 ms | 4.83 ms | 69.17 ms | 8.77 req/s | 1.00 | 0.0 |
| 16 | all-cloud hot-cache | 34.54 ms | 5.17 ms | 74.81 ms | 16.29 req/s | 1.00 | 1.0 |
| 16 | all-cloud cache-limited | 229.81 ms | 5.27 ms | 264.58 ms | 15.87 req/s | 0.91 | 1.0 |
| 16 | ours edge-owned bounded | 39.69 ms | 5.46 ms | 75.77 ms | 16.29 req/s | 1.00 | 0.0 |
| 32 | all-cloud hot-cache | 43.82 ms | 7.49 ms | 90.36 ms | 32.09 req/s | 1.00 | 1.0 |
| 32 | all-cloud cache-limited | 226.72 ms | 7.21 ms | 259.68 ms | 30.09 req/s | 0.80 | 1.0 |
| 32 | ours edge-owned bounded | 40.22 ms | 6.29 ms | 79.54 ms | 32.20 req/s | 1.00 | 0.0 |

### 相比 all-cloud hot-cache

结论：**ours 与 hot-cache cloud 基本同级，不能 claim 稳定吞吐优势，但可以 claim
在保留 edge-owned adapter 隐私的同时达到 hot-cache 级性能。**

具体看：

- r=8：ours p95 TTFT 比 hot-cache 低 0.92 ms，throughput 高 0.02 req/s；
- r=16：ours p95 TTFT 比 hot-cache 高 5.15 ms，throughput 基本相同；
- r=32：ours p95 TTFT 比 hot-cache 低 3.60 ms，throughput 高 0.11 req/s。

这些差异很小，属于同级性能。更保守的表述是：

> ours bounded 在 r=8/16/32 下可以逼近 all-cloud hot-cache 的 TTFT、TPOT、
> e2e 和 throughput，同时 adapter 不进入云侧。

不能表述为：

> ours 显著超过 all-cloud hot-cache 的吞吐。

因为当前 open-loop request-rate 下，hot-cache 和 ours 都能吃满 offered load；
吞吐接近 request-rate 本身。

### 相比 all-cloud cache-limited

结论：**ours 有明确优势。**

在 cloud cache slots=2、10 logical adapters 的 hot/cold workload 下，cache-limited
cloud 会产生 adapter load/evict tail；ours 将 adapter 留在端侧并 prefetch，因此
cloud 侧没有 adapter load path。

优势如下：

| rate | p95 TTFT speedup vs cache-limited | p95 e2e speedup vs cache-limited | throughput delta | SLO delta |
|---:|---:|---:|---:|---:|
| 8 | 7.25x | 4.22x | +0.01 req/s | +0.19 |
| 16 | 5.79x | 3.49x | +0.42 req/s | +0.09 |
| 32 | 5.64x | 3.26x | +2.11 req/s | +0.20 |

最重要的是 r=32：

- cache-limited cloud throughput 降到 30.09 req/s；
- ours bounded 保持 32.20 req/s；
- cache-limited p95 TTFT 为 226.72 ms；
- ours p95 TTFT 为 40.22 ms；
- cache-limited SLO 为 0.80；
- ours SLO 为 1.00。

因此可以 claim：

> 当 cloud adapter cache 受限、adapter working set 大于 cloud cache slots 时，
> ours 在尾延迟、SLO 和高压吞吐上优于 all-cloud cache-limited，同时保持
> adapter edge-owned。

### 当前边界

这个结论仍有边界：

1. 当前 workload 是 10 个 logical alias 映射到 3 个 physical animal adapters；
   它是 serving/cache 压力实验，不是 distinct-adapter quality proof。
2. bounded large-shape miss 已证明能保护 latency，但 quality-retention 尚未证明。
3. 吞吐优势只在 cache-limited cloud 开始掉队时出现；对 hot-cache cloud 主要是同级。

### max_tokens=8 的吞吐限制与长输出复跑

上面的 request-rate=8/16/32 使用 `max_tokens=8`。这个设置更适合观察
TTFT 和 adapter load/evict tail，但不适合充分证明 decode 吞吐上限：

- 每个请求输出很短，open-loop benchmark 的 throughput 容易贴近 offered load；
- cache-limited cloud 的慢请求只要最终能在测试窗口内完成，raw throughput 不会按
  p95 TTFT/e2e 的比例下降；
- 因此 `max_tokens=8` 下更应解读 latency、SLO 和 stability，而不是把 raw
  throughput 当作饱和吞吐。

为验证“吞吐差异是否被短输出掩盖”，补跑 `max_tokens=32`，并把 offered load
提高到 request-rate=48/64。

配置：

- 10 logical alias adapters；
- 3 physical animal adapters；
- hot/cold workload；
- cloud cache slots=2；
- requests: r=48 为 96，r=64 为 128；
- ours 使用同一 bounded v6 服务、edge prefetch、bucket32 prewarm；
- prewarm 在测量前完成，不计入测量阶段。

结果文件：

- `openai_8016_bounded_v6_pressure_a10_all_cloud_hot_r48_t32_20260702.json`
- `openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_r48_t32_20260702.json`
- `openai_8016_bounded_v6_pressure_a10_ours_edge_owned_r48_t32_20260702.json`
- `openai_8016_bounded_v6_pressure_a10_all_cloud_hot_r64_t32_20260702.json`
- `openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_r64_t32_20260702.json`
- `openai_8016_bounded_v6_pressure_a10_ours_edge_owned_r64_t32_20260702.json`

| rate | mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput | adapter loads |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 48 | all-cloud hot-cache | 43.07 ms | 7.56 ms | 271.53 ms | 43.11 req/s | 1.00 | 43.11 req/s | 0 |
| 48 | all-cloud cache-limited | 355.71 ms | 9.35 ms | 484.73 ms | 40.65 req/s | 0.78 | 31.76 req/s | 56 |
| 48 | ours edge-owned bounded | 50.16 ms | 8.14 ms | 287.46 ms | 43.49 req/s | 1.00 | 43.49 req/s | 0 |
| 64 | all-cloud hot-cache | 48.36 ms | 7.42 ms | 268.85 ms | 57.25 req/s | 1.00 | 57.25 req/s | 0 |
| 64 | all-cloud cache-limited | 353.86 ms | 7.26 ms | 475.40 ms | 51.06 req/s | 0.83 | 42.28 req/s | 70 |
| 64 | ours edge-owned bounded | 60.29 ms | 10.59 ms | 379.38 ms | 58.33 req/s | 1.00 | 58.33 req/s | 0 |

解释：

- `max_tokens=32` 后，cache-limited cloud 的 raw throughput 开始明显掉队：
  - r=48：ours 43.49 req/s vs cache-limited 40.65 req/s，+7.0%；
  - r=64：ours 58.33 req/s vs cache-limited 51.06 req/s，+14.2%。
- 如果看 SLO-satisfied throughput，差距更明显：
  - r=48：ours 43.49 req/s vs cache-limited 31.76 req/s；
  - r=64：ours 58.33 req/s vs cache-limited 42.28 req/s。
- ours 仍然接近 all-cloud hot-cache 的 raw throughput，但 r=64/t32 下 p95 e2e
  高于 hot-cache：379.38 ms vs 268.85 ms。这说明 high-pressure 长输出下
  ours 还不能 claim 优于 hot-cache，只能 claim 接近 hot-cache throughput，
  并保持 cloud adapter memory 更低和 adapter edge-owned。

结论修正：

> `max_tokens=8` 会掩盖吞吐差异；在 `max_tokens=32` 的更高压力下，
> cache-limited cloud 不只 tail latency/SLO 变差，raw throughput 和
> SLO-goodput 也开始落后。ours 的主要优势应写成：
> “在 cloud cache-limited 场景下，以接近 hot-cache 的吞吐，显著提升 tail
> latency、SLO 和 SLO-goodput，同时把 adapter 保留在 edge 侧。”

### network topology sensitivity

问题：

> 用户到 Jetson 的延迟和用户到云侧的延迟是否应该不同？这种差异会不会改变
> ours vs hot-cache cloud / cache-limited cloud 的结论？

答案：应该不同。all-cloud 的入口路径是 `user -> cloud`；ours 至少有两种部署方式：

- `ours cloud-fronted`：用户仍然请求 cloud API，cloud 再访问 edge-owned adapter
  provider。这种口径下，用户入口 RTT 与 all-cloud 一样。
- `ours edge-fronted`：用户先请求本地/边缘 Jetson gateway，再由 Jetson 请求 cloud
  base。这种口径下，入口 RTT 应近似为 `user -> Jetson + Jetson -> cloud`。

因此补了一个 topology sensitivity projection。它不是新的 WAN 在线测量，而是在
`r48/r64, max_tokens=32` 真实 serving 结果上额外加入不同入口网络 RTT。

结果文件：

- `network_topology_sensitivity_20260702.json`
- `network_topology_sensitivity_20260702.md`
- 构建脚本：`build_network_topology_sensitivity_20260702.py`

典型 profile：

| profile | user-cloud RTT | user-edge RTT | edge-cloud RTT | meaning |
|---|---:|---:|---:|---|
| current_overlay_like | 60 ms | 2 ms | 57.44 ms | 接近当前 5090->Jetson overlay RTT |
| mobile_user_edge_gateway | 80 ms | 5 ms | 30 ms | 用户更靠近 edge，edge 到 cloud backhaul 较好 |
| cloud_near_user_edge_far | 10 ms | 5 ms | 80 ms | cloud 很靠近用户，但 edge-cloud 链路较差 |
| remote_cloud_local_edge | 120 ms | 2 ms | 30 ms | 用户离 cloud 远，本地 edge + 较好 backhaul |

关键结果：

| rate | profile | mode | p95 TTFT | p95 e2e | throughput | SLO-goodput |
|---:|---|---|---:|---:|---:|---:|
| 64 | current_overlay_like | all-cloud hot direct | 108.36 ms | 328.85 ms | 55.76 req/s | 55.76 req/s |
| 64 | current_overlay_like | cache-limited cloud direct | 413.86 ms | 535.40 ms | 49.86 req/s | 27.27 req/s |
| 64 | current_overlay_like | ours cloud-fronted | 120.29 ms | 439.38 ms | 56.78 req/s | 56.78 req/s |
| 64 | current_overlay_like | ours edge-fronted | 119.73 ms | 438.82 ms | 56.79 req/s | 56.79 req/s |
| 64 | mobile_user_edge_gateway | all-cloud hot direct | 128.36 ms | 348.85 ms | 55.27 req/s | 55.27 req/s |
| 64 | mobile_user_edge_gateway | ours edge-fronted | 95.29 ms | 414.38 ms | 57.41 req/s | 57.41 req/s |
| 64 | cloud_near_user_edge_far | all-cloud hot direct | 58.36 ms | 278.85 ms | 57.00 req/s | 57.00 req/s |
| 64 | cloud_near_user_edge_far | ours edge-fronted | 145.29 ms | 464.38 ms | 56.15 req/s | 56.15 req/s |
| 64 | remote_cloud_local_edge | all-cloud hot direct | 168.36 ms | 388.85 ms | 54.34 req/s | 54.34 req/s |
| 64 | remote_cloud_local_edge | ours edge-fronted | 92.29 ms | 411.38 ms | 57.49 req/s | 57.49 req/s |

Grid 扫描 `user-cloud RTT=[10,30,60,100] ms`、
`user-edge RTT=[1,5,20] ms`、`edge-cloud RTT=[10,30,60,100] ms`。

| rate | edge-front TTFT wins vs hot | edge-front e2e wins vs hot | edge-front TTFT wins vs cache | edge-front e2e wins vs cache | edge-front SLO-goodput wins vs cache |
|---:|---:|---:|---:|---:|---:|
| 48 | 17/48 | 15/48 | 48/48 | 48/48 | 48/48 |
| 64 | 16/48 | 0/48 | 48/48 | 47/48 | 48/48 |

结论：

- `ours cloud-fronted` 不会因为用户入口网络获得额外 latency 优势；它的价值仍是
  adapter edge-owned、cloud memory 更低，以及对 cache-limited cloud 更稳。
- `ours edge-fronted` 有机会在 p95 TTFT 上超过 hot-cache cloud，但前提是
  `user->Jetson + Jetson->cloud` 明显小于直接 `user->cloud`。
- 如果 cloud 本来就靠近用户，而 Jetson-cloud 链路很差，edge-fronted 会增加端到端
  latency；这种拓扑不能 claim latency win。
- 对 cache-limited cloud，ours edge-fronted 在扫描网格中几乎全面赢
  TTFT/e2e/SLO-goodput，说明主要胜出场景仍应是 multi-adapter working set 超过
  cloud adapter cache 的 serving 场景。

因此最终论文/汇报口径应该写成：

> Hot-cache cloud 是 raw latency upper bound；ours 在有利 edge-fronted topology
> 下可能超过 hot-cache 的 TTFT，但不是无条件超过。更稳定的 claim 是：在
> cloud cache-limited / 多用户多 adapter working-set 场景中，ours 以接近
> hot-cache 的吞吐，显著提升 tail latency、SLO-goodput、cloud memory scaling
> 和 adapter privacy。

### cloud memory saving 如何转化为吞吐收益

问题：

> 相比 all-cloud hot-cache，edge-owned adapter 释放了更多云侧显存；这部分显存
> 怎么才能转化为 throughput？LoRA 数量增大时，这个收益是否会越来越多？

补充了一个 analytical capacity model：

- `memory_to_throughput_sensitivity_20260702.json`
- `memory_to_throughput_sensitivity_20260702.md`
- 构建脚本：`build_memory_to_throughput_sensitivity_20260702.py`

基于 r64/t32 measured serving 结果：

| mode | cloud total memory | cloud adapter memory | throughput | SLO-goodput | p95 e2e |
|---|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 11.45 GiB | 5.00 GiB | 57.25 req/s | 57.25 req/s | 268.85 ms |
| all-cloud cache-limited | 7.45 GiB | 1.00 GiB | 51.06 req/s | 42.28 req/s | 475.40 ms |
| ours edge-owned | 6.45 GiB | 0.00 GiB | 58.33 req/s | 58.33 req/s | 379.38 ms |

当前 10 resident LoRA 口径下，ours 相比 hot-cache cloud 释放 5.00 GiB 云侧显存。
Qwen3-0.6B 的 KV cache 估算为：

```text
28 layers * 2(K,V) * 8 KV heads * 128 head_dim * 2 bytes
= 114,688 bytes/token = 112 KiB/token
```

因此 5.00 GiB 约等于 46,811 个额外 KV tokens：

| sequence length | extra seqs vs hot-cache |
|---:|---:|
| 64 | 731 |
| 128 | 365 |
| 256 | 182 |
| 512 | 91 |
| 1024 | 45 |
| 2048 | 22 |

但这部分显存不会自动变成 throughput。当前 8016 server 是用：

```text
--max-model-len 512 --gpu-memory-utilization 0.35
```

启动的。vLLM 的 KV cache 在启动/profile 阶段确定；如果只是运行时从 cloud 卸掉 LoRA，
释放出的显存不会自动进入 KV cache。要把显存收益转化成吞吐，需要：

1. 重启/reprofile vLLM，提高 `--gpu-memory-utilization`，或显式设置
   `--kv-cache-memory-bytes`。
2. 提高 admission 上限，例如 `--max-num-seqs` / `--max-num-batched-tokens`。
3. 使用 KV/admission-limited workload，例如更长 prompt、更长 output、更高并发或更多
   tenants。
4. 用 SLO-goodput 评价，因为更大 batch 可能提高 raw throughput，也可能拉高 tail。

LoRA 数量增大时，收益会随 hot-cache cloud 需要常驻的 LoRA 数量近似线性增长。
当前 benchmark 估算每个 resident LoRA 约 0.50 GiB：

| resident LoRAs | hot-cache cloud adapter memory | cloud memory saved by ours | extra KV tokens | extra 512-token seqs |
|---:|---:|---:|---:|---:|
| 10 | 5.00 GiB | 5.00 GiB | 46,811 | 91 |
| 50 | 25.00 GiB | 25.00 GiB | 234,057 | 457 |
| 100 | 50.00 GiB | 50.00 GiB | 468,114 | 914 |
| 200 | 100.00 GiB | 100.00 GiB | 936,229 | 1828 |

因此这个收益不是固定的 5 GiB，而是和 cloud 侧要 hot-cache 的 adapter working set
大小相关。10 个 LoRA 只是轻量例子；到 50/100 个 LoRA 时，hot-cache cloud 很快会把
单卡显存花在 adapter 常驻上，而 ours 的云侧显存主要留给 base + KV cache + larger
batch/admission。

结论：

> 显存释放要转化为吞吐，需要把 freed adapter memory 显式交给 KV cache 和 scheduler。
> 当 workload 是 KV/admission-limited，且 vLLM 重新 profile 以使用这部分显存时，
> ours 才能把 edge-owned adapter 的 cloud memory saving 转化为更高并发、更大 batch、
> 更高 SLO-goodput。随着 LoRA 数量增大，这个 cloud memory saving 会越来越强，
> 是 large-catalog / many-tenant 场景下超过 hot-cache cloud 的关键系统论点。

### memory-to-throughput 实测支撑

随后补充了一个 measured sweep：

- `memory_to_throughput_measured_20260702.md`
- `memory_to_throughput_measured_20260702.json`
- 构建脚本：`build_memory_to_throughput_measured_20260702.py`

实验口径：

| profile | port | max model len | gpu memory util | max num seqs | max batched tokens | cloud LoRA memory | KV tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| hot-cache cloud, low-KV | 8018 | 512 | 0.35 | default | default | 5.00 GiB | 68,848 |
| base high-KV proxy | 8017 | 2048 | 0.70 | 256 | 8192 | 0.00 GiB | 171,488 |

也就是说，high-KV proxy 不是“运行时卸掉 LoRA 后自然变快”，而是重启/reprofile
以后把云侧 LoRA 显存预算交给 KV cache 和 admission。直接 profile 显示 high-KV
的 GPU KV tokens 是 low-KV hot-cache 的 2.49x。

实测结果：

| rate | profile | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | hot-cache low-KV | 95.00 ms | 8.91 ms | 1201.82 ms | 24.63 req/s | 1.00 | 24.63 req/s |
| 32 | high-KV proxy | 65.13 ms | 4.84 ms | 643.33 ms | 28.60 req/s | 1.00 | 28.60 req/s |
| 64 | hot-cache low-KV | 166.68 ms | 12.28 ms | 1515.96 ms | 43.26 req/s | 1.00 | 43.26 req/s |
| 64 | high-KV proxy | 180.35 ms | 9.43 ms | 1202.50 ms | 44.73 req/s | 1.00 | 44.73 req/s |
| 96 | hot-cache low-KV | 833.94 ms | 16.61 ms | 2229.78 ms | 49.97 req/s | 0.53 | 26.29 req/s |
| 96 | high-KV proxy | 426.51 ms | 12.68 ms | 1602.07 ms | 58.87 req/s | 1.00 | 58.87 req/s |

关键读法：

1. r32：high-KV proxy 的 raw throughput 提升 16.09%，p95 e2e 降低 558.49 ms。
2. r64：raw throughput 只提升 3.41%，说明这个压力点已经部分进入 decode/调度瓶颈；
   但 p95 TPOT 和 p95 e2e 仍更低。
3. r96：hot-cache low-KV 开始 admission/KV 压力下掉 SLO，SLO-goodput 只有
   26.29 req/s；high-KV proxy 保持 SLO=1.0，SLO-goodput 到 58.87 req/s，
   提升 123.97%。

因此现在可以更清楚地回答：

> 释放云侧 LoRA 显存可以转化为吞吐收益，但不是自动发生的。必须在启动/profile
> 时把这部分显存显式分给 KV cache、`max_num_seqs`、`max_num_batched_tokens`，
> 并在 KV/admission-limited workload 下用 SLO-goodput 衡量。LoRA 数量越多，
> hot-cache cloud 被 adapter memory 挤占越严重；ours 的云侧显存更能保留给
> KV/admission，因此收益会随 active/resident LoRA working set 增大而放大。

边界：

完整 8017 ours edge-owned provider 路径本轮没有通过 prewarm gate：
`fallback_events=20`，error type 为 `TimeoutError`。因此这组实测证明的是
cloud-side memory/KV/admission 收益，不是完整 Jetson provider path 的端到端收益。
完整 ours 还需要修 provider readiness/fallback 后再复跑。

### 完整云端 baseline 对比补充

继续补齐完整云端对比：

- `full_cloud_memory_comparison_20260702.md`
- `full_cloud_memory_comparison_20260702.json`
- `cloud_cache_tradeoff_analysis_20260702.md`
- `cloud_cache_tradeoff_analysis_20260702.json`
- 构建脚本：`build_full_cloud_memory_comparison_20260702.py`
- tradeoff 构建脚本：`build_cloud_cache_tradeoff_analysis_20260702.py`

同一 Qwen3-0.6B、同一 long-output workload 下，对比：

| mode | server | cloud adapter policy | cloud adapter memory | KV/admission |
|---|---|---|---:|---|
| all-cloud hot-cache low-KV | 8018 | 10 logical LoRA 全部常驻 | 5.00 GiB | `max_model_len=512`, `gpu_memory_utilization=0.35` |
| all-cloud cache-limited low-KV | 8018 | cloud slots=2，LRU load/evict | 1.00 GiB | 同 8018 low-KV |
| high-KV base proxy | 8017 | 云侧不常驻 LoRA | 0.00 GiB | `max_model_len=2048`, `gpu_memory_utilization=0.70`, `max_num_seqs=256`, `max_num_batched_tokens=8192` |

这里的 hot-cache low-KV r32/r64/r96 是在 cache-limited 补测后重新 preload 10 个
LoRA 得到的 fresh baseline；因此它和上一节只用于 memory-to-throughput
pilot 的早期 hot-cache 数字略有差异，后续完整云端对比以本节为准。

结果：

| rate | mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput | load events |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | hot-cache low-KV | 69.31 ms | 8.53 ms | 1140.69 ms | 24.45 req/s | 1.00 | 24.45 req/s | 0 |
| 32 | cache-limited low-KV | 361.81 ms | 7.01 ms | 931.98 ms | 25.57 req/s | 1.00 | 25.57 req/s | 30 |
| 32 | high-KV proxy | 65.13 ms | 4.84 ms | 643.33 ms | 28.60 req/s | 1.00 | 28.60 req/s | 0 |
| 64 | hot-cache low-KV | 159.79 ms | 9.85 ms | 1256.92 ms | 43.30 req/s | 1.00 | 43.30 req/s | 0 |
| 64 | cache-limited low-KV | 247.34 ms | 5.97 ms | 825.77 ms | 46.08 req/s | 1.00 | 46.08 req/s | 74 |
| 64 | high-KV proxy | 180.35 ms | 9.43 ms | 1202.50 ms | 44.73 req/s | 1.00 | 44.73 req/s | 0 |
| 96 | hot-cache low-KV | 634.22 ms | 13.52 ms | 1808.32 ms | 56.78 req/s | 0.68 | 38.74 req/s | 0 |
| 96 | cache-limited low-KV | 361.08 ms | 6.49 ms | 891.97 ms | 65.66 req/s | 1.00 | 65.66 req/s | 131 |
| 96 | high-KV proxy | 426.51 ms | 12.68 ms | 1602.07 ms | 58.87 req/s | 1.00 | 58.87 req/s | 0 |

新的读法：

1. 相比 all-cloud hot-cache low-KV，high-KV proxy 在 r96 下把 SLO-goodput
   从 38.74 req/s 提升到 58.87 req/s，说明 full hot-cache 常驻 LoRA 的确会在
   高压长输出下挤占云侧 KV/admission headroom。
2. 相比 all-cloud cache-limited low-KV，high-KV proxy 不是全面胜出。cache-limited
   虽然有大量 load/evict（r96 为 131 次），但只常驻 2 个 LoRA，云侧 adapter
   显存压力低，因此 r64/r96 的 throughput、TPOT、e2e 反而更好。
3. 因此现阶段完整表述应该是：**edge-owned adapter 释放云侧 LoRA 显存并重配
   KV/admission，可以超过 full hot-cache low-KV 的高压 SLO-goodput；但
   cache-limited cloud 仍是强 baseline，完整 ours 需要修复 provider path 后再同场复跑。**

进一步拆开看，三种模式不是单一快慢关系，而是在四个轴上取舍：

1. hot-cache：常驻更多 LoRA，cloud adapter memory 更高，避免 cold load，但挤占
   KV/admission/batch 显存。
2. cache-limited：常驻更少 LoRA，cloud adapter memory 更低，保留更多 KV/admission
   headroom，但 miss 时有 load/evict cold tail。
3. ours：cloud adapter memory 接近 0，adapter ownership 留在 edge，目标是同时避免
   cloud hot-cache 的显存增长和 cloud cache-limited 的 cold load；代价是必须把
   edge provider residual/cache/fallback/overlap 做稳。
4. 输出越短，cold load 在 e2e 中占比越大，cache-limited 更容易输；输出越长，
   TPOT/decode/KV headroom 更重要，cache-limited 的低 adapter-memory 优势可能显现。

对 “ours 比 cache-limited 还少的云侧显存怎么转吞吐” 的回答：

- 当前 cache-limited 常驻 2 个 LoRA，云侧 adapter memory 为 1.00 GiB；ours
  云侧 adapter memory 为 0.00 GiB，所以 ours 相比 cache-limited 多释放的是
  1.00 GiB，不是相对 hot-cache 的 5.00 GiB。
- 对 Qwen3-0.6B BF16 KV，1.00 GiB 约等于 9,362 个 KV tokens，约等于
  73 条 128-token sequence、18 条 512-token sequence。
- 这部分容量只有在 vLLM 重启/profile 后真的分给 KV cache，并且提高
  `max_num_seqs` / `max_num_batched_tokens`，同时 workload 已经被 KV/admission
  卡住时，才会转成吞吐或 SLO-goodput。
- 当前 t128 结果里，cache-limited 的 p95 TPOT 为 5.97/6.49 ms，而 high-KV
  proxy 是 9.43/12.68 ms，说明这轮主要差距在 decode/TPOT 路径；因此 1.00 GiB
  额外 KV headroom 没有自动转成超过 cache-limited 的吞吐。
- 下一步要证明这 1.00 GiB 的收益，应做 KV/admission-limited workload：更长 prompt、
  更高并发、更多 simultaneous active sequences，并固定 TPOT 路径，只改变
  cloud adapter memory/KV budget。

### 2026-07-03 Admission/TPOT Ablation

为回答“5090 单卡是不是算力太低、更多显存/并发是否应该带来更高 req/s”，补做
base-only 控制实验：

- 同一 5090 GPU0、同一 8019 端口；
- 同一 Qwen3-0.6B base-only，避免 LoRA load/unload 和 Jetson provider 干扰；
- 固定 `max_model_len=512`、`max_tokens=128`；
- 只改变 cloud KV/admission profile。

结果汇总见 `admission_tpot_ablation_20260703.md`：

| rate | profile | KV tokens | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO-goodput |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | low-kv/default-admission | 87,712 | 306.98 ms | 16.17 ms | 1516.94 ms | 46.61 req/s | 46.61 req/s |
| 64 | high-kv/mid-admission | 190,384 | 344.81 ms | 18.16 ms | 1261.65 ms | 51.45 req/s | 51.45 req/s |
| 64 | high-kv/high-admission | 190,240 | 308.27 ms | 13.85 ms | 1228.58 ms | 50.42 req/s | 50.42 req/s |
| 96 | low-kv/default-admission | 87,712 | 1019.17 ms | 15.16 ms | 1810.11 ms | 56.20 req/s | 34.54 req/s |
| 96 | high-kv/mid-admission | 190,384 | 1025.36 ms | 19.69 ms | 1939.29 ms | 55.23 req/s | 28.77 req/s |
| 96 | high-kv/high-admission | 190,240 | 939.67 ms | 19.96 ms | 1913.52 ms | 58.74 req/s | 30.60 req/s |

阶段性结论：

1. r64 下，多出来的 KV/admission 可以转成吞吐，说明 cloud memory saving 有真实潜力。
2. r96 下，raw throughput 只小幅变化或下降，SLO-goodput 反而下降；原因是更多请求进入
   decode 后，p95 TPOT/tail 变差，瓶颈从 KV/admission 转到 decode/scheduler。
3. 所以当前问题不能简单归因为“5090 计算能力低”或“只用了一张卡”。多卡可能增加总容量，
   大模型会增加单 token compute 并可能让 edge residual 占比下降，但二者都需要在同一
   decode/admission profile 下复跑，不能直接从现有数据外推。

下一步应先固定一个合理的 decode/admission profile，重新同场比较 all-cloud hot-cache、
all-cloud cache-limited 和 ours；再扩展到更多 LoRA working set、更长 prompt/output，
最后再评估多 5090 或更大模型是否让 ours 的 edge-owned adapter 优势更明显。

## Artifacts

- `openai_8016_fair_warmed_three_mode_a3_all_cloud_hot_20260702.json`
- `openai_8016_fair_warmed_three_mode_a3_all_cloud_cache_limited_20260702.json`
- `openai_8016_fair_warmed_three_mode_a3_ours_edge_owned_20260702.json`
- `openai_8016_fair_warmed_pressure_a10_all_cloud_hot_r8_20260702.json`
- `openai_8016_fair_warmed_pressure_a10_all_cloud_cache_limited_r8_20260702.json`
- `openai_8016_fair_warmed_pressure_a10_ours_edge_owned_r8_20260702.json`
- `openai_edge_8016_fair_pressure_after_fallback_trace_20260702.jsonl`
- `openai_edge_lora_extra_body_layer0_qkv_only_int8_scheduler_prewarm_timeout5_20260702.json`
- remote trace: `openai_edge_8016_warmed_three_mode_a3_trace_20260702.jsonl`
- `admission_tpot_ablation_20260703.md`
- `admission_tpot_ablation_20260703.json`
