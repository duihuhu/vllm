# Real-serving Matrix: A50/A100 Zipf+Hot/cold r2/r16（2026-06-30）

## 目的

这一轮补齐 request-rate sweep 的两端：低 rate `2 req/s` 与高 rate `16 req/s`。前面已经完成 r4/r8 的 Zipf 和 hot/cold pilots；本轮专门看 request rate 变化后，all-cloud cache-limited 的 tail 是否继续存在，以及 ours 在 TTFT/SLO 上是否仍能压住 cloud。

## 配置

| item | value |
|---|---|
| adapter count | 50 / 100 logical adapters |
| workloads | zipf / hot_cold |
| request rates | 2 / 16 req/s |
| requests per run | 24 |
| cloud cache slots | 2 / 8 |
| edge cache slots | 2 / 8 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |
| total runs | 96 |
| edge residual target | 96.658 ms |
| edge residual source | `openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl:p95*0.1` |

## Validator

`real_serving_cloud_weakness_suite_20260630_medium_a50a100_zipf_hotcold_r2r16_validation.json`

| item | result |
|---|---|
| valid | true |
| rows | 96 / 96 |
| comparisons | 32 / 32 |
| errors | none |

## Aggregate By Workload And Rate

| workload | rate | TTFT p95 wins vs cache-limited | mean TTFT p95 delta vs cache-limited | SLO positive wins | mean SLO delta | mean p95 TTFT ours/cache/hot | mean p95 e2e ours/cache/hot | throughput ours/cache/hot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zipf | 2 | 8/8 | -128.30 ms | 6/8 | +0.109 | 128.77 / 257.07 / 235.55 ms | 838.48 / 302.06 / 278.44 ms | 2.51 / 2.68 / 2.68 |
| zipf | 16 | 8/8 | -133.47 ms | 8/8 | +0.391 | 138.00 / 271.46 / 236.13 ms | 848.81 / 347.01 / 272.89 ms | 12.70 / 18.20 / 18.59 |
| hot_cold | 2 | 8/8 | -134.20 ms | 8/8 | +0.120 | 127.94 / 262.14 / 257.01 ms | 830.74 / 303.34 / 311.67 ms | 2.50 / 2.69 / 2.71 |
| hot_cold | 16 | 8/8 | -328.78 ms | 8/8 | +0.750 | 134.79 / 463.57 / 543.57 ms | 835.97 / 520.55 / 856.70 ms | 12.51 / 17.14 / 18.23 |
| combined | 2/16 | 32/32 | -181.19 ms | 30/32 | +0.342 | - | - | - |

## Cache/Load Effect

| workload | rate | cloud loads with cloud slots 2 / 8 | edge loads with edge slots 2 / 8 | edge hit with edge slots 2 / 8 |
|---|---:|---:|---:|---:|
| zipf | 2 | 18.00 / 9.50 | 16.00 / 5.50 | 0.333 / 0.771 |
| zipf | 16 | 18.25 / 9.50 | 17.00 / 5.50 | 0.292 / 0.771 |
| hot_cold | 2 | 22.00 / 15.00 | 21.00 / 12.50 | 0.125 / 0.479 |
| hot_cold | 16 | 20.50 / 15.50 | 21.00 / 12.50 | 0.125 / 0.479 |

## 读法

这组 request-rate extremes 进一步支撑主 claim：在 r2/r16 两端，Zipf 与 hot/cold 合计 32/32 个场景中，ours 的 TTFT p95 都低于 all-cloud cache-limited，平均 TTFT p95 delta 为 -181.19 ms；SLO 有 30/32 个场景优于 cache-limited cloud。

最强的 weak scenario 是 `hot_cold + r16`：cache-limited cloud 的 mean p95 TTFT 为 463.57 ms，all-cloud hot-cache 也到 543.57 ms，ours 为 134.79 ms，mean TTFT p95 delta vs cache-limited 为 -328.78 ms。这说明在高 request-rate 加 hot/cold 切换时，cloud 即使有 hot-cache upper-bound，也会出现明显 queue/TPOT/tail 问题。

cache/prefetch 机制也有稳定效果：cloud slots 从 2 到 8 会降低 cloud load events；edge slots 从 2 到 8 会降低 edge load events 并提高 hit rate。Zipf 下 edge hit rate 可从约 0.29-0.33 提升到 0.771，hot/cold 下从 0.125 提升到 0.479。

## 边界

- 当前仍使用 `p95 * 0.1 = 96.658 ms` optimized residual target，不是真实 fused/overlap provider 实测。
- `ours` 的 p95 e2e 仍约 831-849 ms，Zipf 下明显高于 cloud；hot/cold r16 下接近或优于 cloud hot/cache 的 e2e tail，但原因是 cloud tail 也很重，不能泛化成端到端全面胜利。
- 高 rate 下 `ours` throughput 约 12.5-12.7 req/s，低于 cloud 的 17-18 req/s，因为 residual 仍串在请求路径上。最终 throughput claim 需要 overlap serving 与 batch scheduler。
- 本轮每个场景 24 requests，用于 medium pilot；最终 paper-grade sweep 应扩大到 80+ requests，并覆盖 r2/r4/r8/r16 连续表。

## 下一步

1. 把 r2/r4/r8/r16 结果合并为一张 paper-ready request-rate sweep 表。
2. 实现 grouped/fused encode 与 overlap serving，复跑同一矩阵，用真实 measured residual 替代 `edge-cost-scale=0.1`。
3. 单独记录 throughput/SLO under load，验证 batch scheduler 是否能恢复 high-rate 吞吐。
