# Real-serving Matrix Medium Pilot: A100 Hot/cold r4/r8（2026-06-30）

## 目的

这一轮把 A50 hot/cold pilot 扩到 100 个逻辑 adapters，用来检验更大的 adapter catalog 下，`our = cloud base + edge-owned adapter` 是否仍能压住 all-cloud cache-limited 的 TTFT tail，同时记录当前 residual TPOT 是否仍是下一步瓶颈。

## 配置

| item | value |
|---|---|
| adapter count | 100 logical adapters, aliased from 3 real Qwen3 animal LoRAs |
| workload | hot_cold |
| request rates | 4 / 8 req/s |
| requests per run | 24 |
| cloud cache slots | 2 / 8 |
| edge cache slots | 2 / 8 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |
| total runs | 24 |
| edge residual target | 96.658 ms |
| edge residual source | `openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl:p95*0.1` |

## Validator

`real_serving_cloud_weakness_suite_20260630_medium_a100_hotcold_r4r8_validation.json`

| item | result |
|---|---|
| valid | true |
| rows | 24 / 24 |
| comparisons | 8 / 8 |
| errors | none |

## Aggregate

| metric | result |
|---|---:|
| ours TTFT p95 wins vs cache-limited cloud | 8 / 8 |
| mean TTFT p95 delta vs cache-limited cloud | -224.20 ms |
| mean TTFT p95 delta vs hot cloud | -355.10 ms |
| mean ours TTFT p95 | 135.53 ms |
| mean cache-limited cloud TTFT p95 | 359.73 ms |
| mean all-cloud hot TTFT p95 | 490.63 ms |
| SLO positive wins vs cache-limited cloud | 8 / 8 |
| mean SLO delta vs cache-limited cloud | +0.516 |
| privacy exposure delta | -1.0 |
| average cloud memory saved vs cache-limited | 2.50 GiB |
| mean ours TPOT p95 | 101.42 ms |
| mean cache-limited cloud TPOT p95 | 30.63 ms |

## Comparison Table

| rate | cloud slots | edge slots | hot p95 TTFT | cache-limited p95 TTFT | ours p95 TTFT | delta vs limited | cache-limited p95 TPOT | ours p95 TPOT | cache-limited SLO | ours SLO | cloud loads | cloud mem saved | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 2 | 348.60 ms | 234.71 ms | 142.66 ms | -92.04 ms | 4.28 ms | 102.33 ms | 0.708 | 1.000 | 22 | 1.00 GiB | -1.0 |
| 4 | 2 | 8 | 546.51 ms | 324.61 ms | 129.90 ms | -194.71 ms | 14.95 ms | 101.51 ms | 0.708 | 1.000 | 22 | 1.00 GiB | -1.0 |
| 4 | 8 | 2 | 320.41 ms | 348.39 ms | 127.76 ms | -220.63 ms | 32.06 ms | 101.55 ms | 0.625 | 1.000 | 16 | 4.00 GiB | -1.0 |
| 4 | 8 | 8 | 261.94 ms | 567.16 ms | 132.73 ms | -434.43 ms | 66.51 ms | 101.30 ms | 0.333 | 1.000 | 16 | 4.00 GiB | -1.0 |
| 8 | 2 | 2 | 1491.01 ms | 357.64 ms | 135.94 ms | -221.70 ms | 4.27 ms | 100.17 ms | 0.167 | 1.000 | 22 | 1.00 GiB | -1.0 |
| 8 | 2 | 8 | 364.56 ms | 233.81 ms | 142.03 ms | -91.77 ms | 4.53 ms | 103.07 ms | 0.375 | 1.000 | 21 | 1.00 GiB | -1.0 |
| 8 | 8 | 2 | 369.81 ms | 395.64 ms | 136.51 ms | -259.13 ms | 58.91 ms | 101.00 ms | 0.500 | 1.000 | 15 | 4.00 GiB | -1.0 |
| 8 | 8 | 8 | 222.17 ms | 415.87 ms | 136.71 ms | -279.17 ms | 59.50 ms | 100.43 ms | 0.458 | 1.000 | 15 | 4.00 GiB | -1.0 |

## 读法

这组 A100 hot/cold 结果强化了 weak-scenario claim：当 adapter catalog 扩到 100、cloud 只能常驻 2/8 个 LoRA 时，cache-limited cloud 出现 15-22 次 load events，TTFT p95 平均为 359.73 ms；ours 的 TTFT p95 平均为 135.53 ms，8/8 场景都低于 cache-limited cloud，同时 SLO 从 0.167-0.708 提升到 1.000，cloud-side adapter exposure 从 1.0 降到 0.0。

但这轮也清楚暴露了剩余瓶颈：ours 的 p95 TPOT 约 100 ms，明显高于 cache-limited cloud 的 30.63 ms。原因是当前仍把 96.658 ms optimized residual 注入到 token path。也就是说，当前证据已经支撑“首 token / cache-load tail / privacy / cloud memory”方向，但最终要逼近或超过 all-cloud hot-cache 的端到端性能，下一步必须把 fused encode、overlap serving、batch scheduler 的真实 measured residual 做下来。

## 边界

- 这仍是 optimized-target production matrix：edge residual 使用 `p95 * 0.1 = 96.658 ms`，代表 90% remote RTT hiding target，不是已经实现的 fused/overlap provider 实测。
- all-cloud hot 的 100 个 LoRA 常驻内存模型为 56.45 GiB，超过单张 5090 32 GiB；真实 serving 中用 3 个 LoRA alias 成 100 个逻辑 adapters 来压测调度和 cache/load 路径，因此该行更适合作为资源模型 upper-bound，而不是单卡可部署 baseline。
- 每个 run 只有 24 requests，适合作为 medium pilot；最终统计还需要扩大到 80+ requests 并加入 Zipf A50/A100。
- 当前 comparison 使用 TTFT p95/SLO 作为主判断；e2e latency 会被 8-token residual TPOT 放大，不能用这轮直接 claim 端到端全面超过 cloud。

## 下一步

1. 优先实现 grouped/fused encode，并把 residual trace 从 `p95*0.1` projection 替换为真实 measured fused/overlap trace。
2. 复跑 A50/A100 Zipf，确认结论不只依赖 hot/cold switching。
3. 把 requests 从 24 提到 80 或更多，降低短 run 抖动。
4. 在表中同时保留 TTFT、TPOT、e2e、throughput 四个口径，避免把首 token 胜利误写成端到端全面胜利。
