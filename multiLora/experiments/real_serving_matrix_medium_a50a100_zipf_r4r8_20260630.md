# Real-serving Matrix Medium Pilot: A50/A100 Zipf r4/r8（2026-06-30）

## 目的

这一轮补齐 Zipf 请求分布。前面的 A50/A100 hot-cold pilot 已经证明 switching workload 下 `ours` 可以压住 all-cloud cache-limited 的 TTFT tail；这组实验验证同样结论是否也出现在 Zipf 热点访问中，并观察 cloud cache slots 与 edge cache slots 对 load events 的影响。

## 配置

| item | value |
|---|---|
| adapter count | 50 / 100 logical adapters, aliased from 3 real Qwen3 animal LoRAs |
| workload | zipf, alpha=1.2 |
| request rates | 4 / 8 req/s |
| requests per run | 24 |
| cloud cache slots | 2 / 8 |
| edge cache slots | 2 / 8 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |
| total runs | 48 |
| edge residual target | 96.658 ms |
| edge residual source | `openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl:p95*0.1` |

## Validator

`real_serving_cloud_weakness_suite_20260630_medium_a50a100_zipf_r4r8_validation.json`

| item | result |
|---|---|
| valid | true |
| rows | 48 / 48 |
| comparisons | 16 / 16 |
| errors | none |

## Aggregate

| group | TTFT p95 wins vs cache-limited | mean TTFT p95 delta vs cache-limited | TTFT p95 wins vs hot-cache | SLO positive wins | mean ours/cache-limited/hot TTFT p95 | mean ours/cache-limited/hot TPOT p95 | mean ours/cache-limited/hot e2e p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A50 Zipf | 8 / 8 | -161.40 ms | 6 / 8 | 7 / 8 | 134.35 / 295.74 / 212.14 ms | 101.49 / 11.41 / 7.56 ms | 844.01 / 354.26 / 252.09 ms |
| A100 Zipf | 8 / 8 | -192.41 ms | 8 / 8 | 8 / 8 | 136.71 / 329.12 / 281.71 ms | 101.48 / 13.58 / 10.98 ms | 843.20 / 365.62 / 316.04 ms |
| combined | 16 / 16 | -176.90 ms | 14 / 16 | 15 / 16 | - | - | - |

## Cache/Load Effect

| group | cloud loads with cloud slots 2 / 8 | edge hit with edge slots 2 / 8 | edge loads with edge slots 2 / 8 |
|---|---:|---:|---:|
| A50 Zipf | 17.25 / 9.00 | 0.375 / 0.792 | 15.00 / 5.00 |
| A100 Zipf | 19.25 / 10.00 | 0.292 / 0.750 | 17.00 / 6.00 |

## Comparison Table

| adapters | rate | cloud slots | edge slots | cache-limited p95 TTFT | ours p95 TTFT | delta vs limited | cache-limited p95 e2e | ours p95 e2e | cache-limited SLO | ours SLO | cloud loads | edge loads | edge hit | cloud mem saved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4 | 2 | 2 | 337.58 ms | 128.64 ms | -208.94 ms | 366.77 ms | 834.30 ms | 0.792 | 1.000 | 18 | 15 | 0.375 | 1.00 GiB |
| 50 | 4 | 2 | 8 | 352.91 ms | 135.20 ms | -217.71 ms | 383.83 ms | 848.13 ms | 0.667 | 1.000 | 18 | 5 | 0.792 | 1.00 GiB |
| 50 | 4 | 8 | 2 | 193.26 ms | 130.51 ms | -62.75 ms | 297.71 ms | 835.45 ms | 1.000 | 1.000 | 9 | 15 | 0.375 | 4.00 GiB |
| 50 | 4 | 8 | 8 | 352.37 ms | 135.91 ms | -216.46 ms | 391.02 ms | 846.89 ms | 0.875 | 1.000 | 9 | 5 | 0.792 | 4.00 GiB |
| 50 | 8 | 2 | 2 | 226.25 ms | 142.75 ms | -83.50 ms | 252.87 ms | 847.25 ms | 0.750 | 1.000 | 16 | 15 | 0.375 | 1.00 GiB |
| 50 | 8 | 2 | 8 | 231.41 ms | 134.30 ms | -97.12 ms | 256.58 ms | 842.63 ms | 0.667 | 1.000 | 17 | 5 | 0.792 | 1.00 GiB |
| 50 | 8 | 8 | 2 | 324.79 ms | 132.75 ms | -192.04 ms | 458.88 ms | 856.35 ms | 0.667 | 1.000 | 9 | 15 | 0.375 | 4.00 GiB |
| 50 | 8 | 8 | 8 | 347.37 ms | 134.71 ms | -212.66 ms | 426.44 ms | 841.08 ms | 0.667 | 1.000 | 9 | 5 | 0.792 | 4.00 GiB |
| 100 | 4 | 2 | 2 | 351.65 ms | 127.75 ms | -223.91 ms | 378.28 ms | 823.52 ms | 0.583 | 1.000 | 20 | 17 | 0.292 | 1.00 GiB |
| 100 | 4 | 2 | 8 | 267.57 ms | 132.52 ms | -135.05 ms | 292.09 ms | 847.48 ms | 0.833 | 1.000 | 19 | 6 | 0.750 | 1.00 GiB |
| 100 | 4 | 8 | 2 | 355.12 ms | 135.05 ms | -220.06 ms | 393.44 ms | 836.86 ms | 0.750 | 1.000 | 10 | 17 | 0.292 | 4.00 GiB |
| 100 | 4 | 8 | 8 | 288.45 ms | 134.62 ms | -153.83 ms | 326.76 ms | 847.44 ms | 0.792 | 1.000 | 10 | 6 | 0.750 | 4.00 GiB |
| 100 | 8 | 2 | 2 | 365.28 ms | 134.64 ms | -230.64 ms | 396.35 ms | 836.83 ms | 0.542 | 1.000 | 19 | 17 | 0.292 | 1.00 GiB |
| 100 | 8 | 2 | 8 | 234.19 ms | 147.33 ms | -86.86 ms | 256.54 ms | 855.20 ms | 0.500 | 1.000 | 19 | 6 | 0.750 | 1.00 GiB |
| 100 | 8 | 8 | 2 | 381.40 ms | 135.61 ms | -245.79 ms | 435.76 ms | 841.05 ms | 0.625 | 1.000 | 10 | 17 | 0.292 | 4.00 GiB |
| 100 | 8 | 8 | 8 | 389.29 ms | 146.15 ms | -243.14 ms | 445.76 ms | 857.21 ms | 0.625 | 1.000 | 10 | 6 | 0.750 | 4.00 GiB |

## 读法

Zipf 结果补齐了 workload 维度：不是只有 hot/cold switching 下才出现 cloud cache-limited 弱点。A50/A100 合计 16/16 个场景中，ours 的 TTFT p95 都低于 cache-limited cloud，平均 TTFT p95 delta 为 -176.90 ms；SLO 也有 15/16 个场景优于 cache-limited cloud。

cache 机制也有清楚信号：cloud slots 从 2 增到 8 后，A50 的 cloud load events 从 17.25 降到 9.00，A100 从 19.25 降到 10.00；edge slots 从 2 增到 8 后，A50 的 edge hit rate 从 0.375 提升到 0.792，A100 从 0.292 提升到 0.750，edge load events 明显减少。

但端到端性能还没有完成：ours 的 p95 TPOT 约 101 ms，导致 p95 e2e 约 843-844 ms，显著高于 cloud。当前能写的结论是 TTFT/cache-load/SLO/privacy/memory 方向已经支撑 weak-scenario claim；最终要接近或超过 all-cloud hot-cache 的 e2e/TPOT，还必须实现真实 grouped/fused encode、overlap serving 和 batch scheduler。

## 边界

- 这仍是 optimized-target production matrix：edge residual 使用 `p95 * 0.1 = 96.658 ms`，代表 90% remote RTT hiding target，不是已经实现的 fused/overlap provider 实测。
- adapters 是由 3 个真实 animal LoRA snapshot alias 成 50/100 个逻辑 adapters，用于 cache/load stress；不是 50/100 个语义不同的真实 LoRA。
- 每个 run 只有 24 requests，适合作为 medium pilot；最终统计还需要扩大到 80+ requests。
- all-cloud hot-cache 是 raw-performance upper bound；本轮 A50 有 2/8 场景没有赢 hot-cache TTFT p95，因此不能写成全面超过 hot-cache。
