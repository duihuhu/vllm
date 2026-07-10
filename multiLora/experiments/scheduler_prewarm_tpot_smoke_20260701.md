# Scheduler Prewarm TPOT Smoke（2026-07-01）

## 目标

验证 `edge_lora_prewarm=true` 是否能把手动 bucket warmup 推进成
metadata-driven prewarm，并检查它对 TPOT/TTFT 的实际影响。

## 配置

| item | value |
|---|---|
| server | 5090 `localhost:8016` |
| provider | Jetson `9210` qkv-only worker |
| adapter | Qwen3-0.6B Meow LoRA |
| request config | 8 requests, 2 req/s, max_tokens=4 |
| stale residual | N=8 |
| async refresh | enabled |
| row bucket | 128 |
| passive bucket prewarm env | disabled |
| scheduler intent | `edge_lora_prewarm=true`, `edge_lora_prewarm_bucket_rows=128` |

## 结果

| run | p95 TTFT | p95 TPOT | p95 e2e | throughput | 读法 |
|---|---:|---:|---:|---:|---|
| scheduler intent v1 | 4429.64 ms | 5.99 ms | 4447.45 ms | 1.73 req/s | intent 下来了，但 foreground 仍按 bucket seed，TTFT 高 |
| foreground exact fix | 4748.70 ms | 6.61 ms | 4768.48 ms | 1.41 req/s | foreground 改成 exact shape，但后台 bucket seed 仍在同 socket/worker 上拖慢 |
| async socket attempt | 119816.19 ms | 6.30 ms | 119816.19 ms | 0.07 req/s | 独立后台 socket 在当前 worker 上 timeout，不能采用 |
| prewarm port + skip wait cold | 4475.26 ms | 6.61 ms | 4495.03 ms | 1.48 req/s | 独立 prewarm worker 生效，前台不再等待后台 future，但 cold 时仍和前台抢 Jetson 计算 |
| prewarm port + skip wait warmed smoke | 47.85 ms | 14.47 ms | 89.09 ms | 5.77 req/s | bucket 完成后 TTFT 恢复到几十 ms，小样本 TPOT 有尖峰 |
| prewarm port + skip wait warmed r4/64 | 35.87 ms | 6.70 ms | 78.17 ms | 4.69 req/s | 正式 warmed run 达到稳定 TPOT，SLO=1.0 |
| min-gap=16 cold | 4406.86 ms | 6.59 ms | 4426.56 ms | 1.50 req/s | 限制周期 refresh 不改善 cold TTFT，cold 主要仍是 prewarm 与 foreground 抢计算 |
| min-gap=16 warmed r4/64 | 47.38 ms | 7.12 ms | 87.97 ms | 4.69 req/s | `async_refresh_throttled=24` 生效，但 TPOT 没改善 |
| N=32 cold | 3706.56 ms | 10.83 ms | 3739.04 ms | 1.72 req/s | cold 包含 prewarm/miss，不代表 warmed TPOT |
| N=32 warmed r4/64 | 43.88 ms | 7.56 ms | 92.74 ms | 4.69 req/s | 几乎全是 cache reuse，但 p95/p99 TPOT 仍未改善 |
| long output warmed r4/64/t64 | 41.45 ms | 4.77 ms | 330.94 ms | 4.63 req/s | 长输出下 TPOT 稳定，p99=5.17 ms，短输出 tail 主要是统计放大 |
| animals3 cold seed r2/12/t4 | 720.49 ms | 84.01 ms | 999.67 ms | 3.32 req/s | 三个 LoRA 预加载后 cold 短输出仍有显著 tail，不作为 TPOT 主结论 |
| animals3 warmed hot-cold r4/96/t64 | 31.36 ms | 4.29 ms | 300.43 ms | 3.84 req/s | 旧实现下的多 LoRA scheduler 压力测试；后续发现 provider cache 未按 adapter 隔离，不能作为 adapter-correct 结论 |
| adapter-aware single cold r2/8/t4 | 1937.46 ms | 17.00 ms | 1985.28 ms | 2.18 req/s | adapter identity 加入 cache key 后的 cold seed；cold TTFT 仍是未解决问题 |
| adapter-aware single warmed r4/64/t64 | 36.64 ms | 4.17 ms | 293.30 ms | 4.06 req/s | adapter-aware key 不损伤 single-adapter warmed TPOT，p99=4.37 ms，SLO=1.0 |
| grouped animals3 smoke r3/18/t8 | 6536.65 ms | 335.77 ms | 6578.47 ms | 2.02 req/s | adapter 分组 guard 后可正确完成，但 cold/短输出和分组串行化导致 tail 极差 |
| grouped animals3 warmed r4/96/t64 | 10954.32 ms | 25.31 ms | 11395.70 ms | 3.84 req/s | adapter-correct 多 LoRA 可跑通，但 naive grouping 明显损伤 TPOT/TTFT |
| routed animals3 smoke r3/18/t8 | 575.89 ms | 6.65 ms | 617.17 ms | 4.40 req/s | adapter-routed provider 跑通，18/18 完成；小并发下每步仍多为单 adapter route |
| routed animals3 mix r12/36/t24 | 14518.50 ms | 8.14 ms | 14721.71 ms | 2.43 req/s | 真正出现 3-adapter route，但 provider 内部串行 RPC，TTFT 和 p99 TPOT 被远端等待拖垮 |

## Trace / Log 结论

有效部分：

- `scheduler_prewarm_requested=true` 已进入 provider trace。
- `cache_miss` 事件中 `request_output_shape=[24,4096]`，说明 foreground exact
  修正生效，不再同步请求 `[128,4096]`。
- provider 会记录 `scheduler_prewarm_started` /
  `scheduler_prewarm_pending` / `scheduler_prewarm_completed`。

负结果：

- 单 socket 下，后台 bucket seed 虽然是 async future，但仍通过同一个 provider
  socket/worker 队列，后续请求可能等待后台大 bucket 完成。
- 尝试给后台 refresh 使用独立 socket 后，当前 Jetson worker 在真实 serving 中
  timeout，EngineCore 被拉死。该方案已回退。

## 当前结论

metadata-driven scheduler prewarm 的控制链路已经打通。进一步加入独立
prewarm-only worker port 和 skip-wait 修正后，TPOT 优化路径已经明确：

1. 前台 exact miss 不应该等待 pending scheduler prewarm，否则 TTFT 会被后台
   bucket seed 直接拖到秒级。
2. 后台 prewarm 可以走独立 `VLLM_EDGE_LORA_PREWARM_PORT=9214`，避免和
   foreground socket 共队列。
3. warmed 后 `req64 / rate4 / max_tokens=8` 达到 mean TPOT 4.20 ms、
   p95 TPOT 6.70 ms、p95 TTFT 35.87 ms、SLO=1.0。
4. cold 阶段仍有 p95 TTFT 4475.26 ms，因为 `9214` 上的 128-row bucket
   prewarm 会和 `9210` 前台 exact miss 抢 Jetson 计算资源。
5. `VLLM_EDGE_LORA_ASYNC_REFRESH_MIN_GAP_CALLS=16` 可以减少周期后台 refresh，
   trace 中出现 `async_refresh_throttled=24`，但 warmed p95 TPOT 从 6.70 ms
   到 7.12 ms，没有收益。
6. 把 stale refresh 周期拉到 `N=32` 后，trace 中 `reuse=47`，只有一次
   `async_refresh_started/completed`，但 warmed p95 TPOT 仍为 7.56 ms，
   p99 TPOT 为 12.94 ms，说明当前 single-qkv warmed TPOT tail 不是周期
   refresh 主导。
7. 使用长输出 `max_tokens=64` 后，warmed main 的 mean TPOT 为 3.92 ms、
   p95 TPOT 为 4.77 ms、p99 TPOT 为 5.17 ms。trace 中 foreground 基本全是
   cache reuse，provider roundtrip 为 0，说明短输出下的 p95/p99 坏尾巴主要来自
   streaming chunk 数太少导致的统计放大，而不是 provider 路径。
8. 在三个 LoRA 预加载的 hot-cold workload 中，warmed `req96 / rate4 /
   max_tokens=64` 达到 mean TPOT 3.71 ms、p95 TPOT 4.29 ms、p99 TPOT
   4.39 ms、p95 TTFT 31.36 ms、SLO=1.0。provider trace 共 88 条，
   其中 80 条 `stale_residual_reused=true`，只有 8 条非零 provider
   roundtrip；5 次后台 refresh 走 `provider_prewarm_port=9214`。
9. 这轮多 adapter 实验的质量结论需要保守：5090 预加载了 meow/oink/woof
   三个 LoRA，但 Jetson 当前只有 meow 的 qkv export。因此它证明多 LoRA
   serving/scheduler 压力下的 TPOT 表现，不证明三个 adapter 的语义质量。
10. 进一步代码审查发现，旧 provider cache key 只包含 shape/device/dtype，
    没有 adapter identity。该风险已修正：scheduler metadata 现在携带
    `edge_lora_adapter_identity`，provider cache key 加入 adapter identity，
    同一 layer 若混入多个 adapter identity 会 fail fast，要求按 adapter 分组或
    提供 adapter-routed edge provider。
11. 在 adapter-aware cache key 后复跑 single-adapter long-output：
    mean TPOT 3.57 ms、p95 TPOT 4.17 ms、p99 TPOT 4.37 ms、p95 TTFT
    36.64 ms、SLO=1.0。trace 中 `adapter_identity=qwen3_0p6b_meow`
    出现在 exact/bucket cache key 第一列，57 条 provider trace 中 51 条
    reuse，3 次后台 refresh 走 `provider_prewarm_port=9214`。
12. 加入 scheduler 侧 adapter grouping guard 后，adapter-aware animals3 能正确
    完成，不再触发 mixed adapter identity error；但性能明显退化。warmed
    `req96/rate4/max_tokens=64` 的 mean TPOT 为 9.09 ms、p95 TPOT 为
    25.31 ms、p99 TPOT 为 83.98 ms、p95 TTFT 为 10954.32 ms，SLO=0.302。
    trace 中 45 条 provider 记录覆盖 meow/oink/woof 三个 adapter identity，
    31 条 reuse、14 条非零 roundtrip。说明 naive adapter 分组牺牲了跨 adapter
    batching/admission，不能作为最终 TPOT 方案。
13. adapter-routed provider/cache 已跑通：scheduler 默认不再按 adapter 分组，
    provider 根据每个 token row 的 adapter identity 拆分 cache/RPC，并把 CUDA
    graph padding rows 当作 no-residual 跳过。`routed animals3 smoke` 完成
    18/18，mean TPOT 5.43 ms、p95 TPOT 6.65 ms。
14. 高并发 `routed animals3 mix` 首次证明同一步可出现 3 个 adapter route：
    trace 中 `route_counts={3: 2, 1: 1}`。但当前 provider 对不同 adapter
    串行发远端 RPC，非零 roundtrip 共 10 次，最大 10700.96 ms，总和
    28705.64 ms，导致 mean TTFT 13201.65 ms、p99 TPOT 310.99 ms。结论是：
    adapter-routed 已解决正确性和 batching admission 问题，但下一步必须做
    多 adapter RPC 并行、per-adapter worker/connection、或 scheduler prewarm
    admission，不能让一个 decode step 串行等待多个 adapter。
15. 进一步尝试 route parallelism 打同一个 Jetson worker 会触发 socket timeout /
    EngineDead；因此 route parallelism 默认值改回 `1`，只有 adapter->port map
    明确存在时才显式打开并行。
16. adapter->port 分流后确认路由正确：meow/oink/woof 分别打到
    9210/9212/9213。但 pre-fix warmed 仍为 mean TPOT 61.71 ms、p95 TPOT
    378.71 ms、p99 TPOT 459.85 ms，trace 里仍有 `shape_device_dtype_mismatch`，
    说明瓶颈转为 row-bucket cache 没有稳定复用。
17. 修正 scheduler prewarm 下 foreground request 绕过 bucket 的问题后，
    mixed-adapter warmed 达到 mean TPOT 4.22 ms、p95 TPOT 5.34 ms、p99 TPOT
    5.53 ms、p95 TTFT 48.86 ms、SLO=1.0。trace 中 65 条记录、44 条
    top-level reuse、40 条 nested reuse，非零 provider roundtrip 为 0。
    这说明稳定 decode TPOT 已经基本压住，下一瓶颈是 cold/admission TTFT。
18. cold/admission TTFT 继续验证了首轮 bucket seed 是主因：baseline cold 的
    p95 TTFT 为 15027.65 ms，provider RTT sum 为 51179.68 ms。打开显式
    `VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST=1` 后，cold p95 TTFT 降到 76.83 ms；
    per-adapter async refresh 后 cold p95 TTFT 为 112.60 ms，warmed p95 TTFT 为
    43.31 ms、p95 TPOT 为 5.41 ms。该结果是性能上限实验，因为 cold miss
    返回 zero residual，需要补 quality check。
19. bounded wait 进一步证明“在线等一点”不是当前解法：wait=5 ms 没有任何
    real-residual hit，p95 TTFT 为 87.50 ms、p95 TPOT 为 5.13 ms；wait=50 ms
    也没有 hit，p95 TTFT 为 202.07 ms、p95 TPOT 升到 17.54 ms、SLO 降到
    0.917。下一步应做 admission pre-seed / bounded admission queue，而不是在
    online forward 路径等待 provider。

## 下一步

优先级建议：

1. 保留 scheduler prewarm intent、foreground exact 修正、独立 prewarm port
   和 skip-wait 修正。
2. 下一步优化 cold TTFT：prewarm 低优先级、限速，或者 admission 阶段提前完成
   prewarm，避免第一批在线请求和 prewarm 同时打 Jetson。
3. 不把 min-gap=16 作为默认优化；它可作为稳定性开关保留，但不是当前 TPOT
   收益来源。
4. 不继续单纯调大 stale refresh N；N=32 没有改善 warmed TPOT。
5. 普通 coalesced frame 已有负结果，下一步若做 grouped/fused encode，需要
   worker 级 resident/fused execution，而不是只合并外部 frame。
6. 后续 TPOT 报告优先采用较长输出或 token-step trace；短输出只保留为 smoke。
7. 多 adapter hot/cold workload 已复跑，但旧结果只能作为 scheduler 压力测试；
   后续多 adapter 实验必须在 adapter-aware cache guard 下复跑，并补齐每个
   adapter 对应的 edge qkv/full export 后再做质量结论。
8. adapter-aware single-adapter warmed TPOT 已复跑并保持稳定；因此可以把
   adapter identity guard 保留下来，继续推进 adapter 分组 / adapter-routed
   provider。
9. naive scheduler adapter grouping 已验证为正确但性能不可接受；下一步应做
   adapter-routed provider/cache，让同一 serving step 能安全混合多个 adapter，
   而不是简单串行化 adapter。
10. adapter-routed provider/cache 已跑通但当前为串行 adapter RPC；下一步优先
    把 route 内多个 adapter 的远端请求并行化，或将 hot adapter 的 bucket
    prewarm 提前完成，再进入 decode。
11. 如果继续做 grouped/fused encode，目标应是多模块/多 adapter 的
   resident/fused worker，而不是 single-qkv warmed path。
12. 当前 TPOT 阶段性收敛：adapter-routed + bucket cache 修复后，warmed
    mixed-adapter p95 TPOT 已到 5.34 ms。下一步不应继续盲目压 warmed TPOT，
    而应优先解决 cold TTFT/prewarm admission。
13. cold/admission TTFT 的第一轮上限实验已完成：stale-first 可把首轮 provider
    等待从在线路径移走，但会引入 cold residual 近似。下一步应围绕 quality check
    和 bounded-admission wait 设计，而不是继续把 zero-residual 当最终方案。
14. bounded wait 已验证：当前 Jetson RTT 下 5/50 ms 都无法命中真实 residual。
    因此 bounded wait 只能作为很小的安全窗口，不是质量修复；真正要降低质量风险，
    需要在 admission 阶段提前 seed。
