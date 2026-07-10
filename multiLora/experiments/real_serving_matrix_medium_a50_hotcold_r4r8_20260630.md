# Real-serving Matrix Medium Pilot: A50 Hot/cold r4/r8（2026-06-30）

## 目的

这个 medium pilot 接在 A10 Zipf 小 pilot 之后，用更接近 all-cloud 弱点的场景验证主 claim：

- adapter catalog 从 10 扩到 50。
- workload 从 Zipf 小样本切到 hot/cold switching。
- request rate 覆盖 4 / 8 req/s。
- cloud cache slots 覆盖 2 / 8。
- edge cache slots 覆盖 2 / 8。

## 配置

| item | value |
|---|---|
| adapter count | 50 logical adapters, aliased from 3 real Qwen3 animal LoRAs |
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

`real_serving_cloud_weakness_suite_20260630_medium_a50_hotcold_r4r8_validation.json`

| item | result |
|---|---|
| valid | true |
| rows | 24 / 24 |
| comparisons | 8 / 8 |
| errors | none |

## Aggregate

| metric | result |
|---|---:|
| ours p95 wins vs cache-limited cloud | 8 / 8 |
| mean p95 delta vs cache-limited cloud | -122.93 ms |
| mean p95 delta vs hot cloud | -95.76 ms |
| SLO positive wins vs cache-limited cloud | 8 / 8 |
| privacy exposure delta | -1.0 |
| average cloud memory saved vs cache-limited | 2.50 GiB |

## Comparison Table

| rate | cloud slots | edge slots | cloud limited p95 TTFT | ours p95 TTFT | delta vs limited | cloud limited SLO | ours SLO | cloud loads | cloud mem saved | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 2 | 227.65 ms | 138.10 ms | -89.55 ms | 0.833 | 1.000 | 22 | 1.00 GiB | -1.0 |
| 4 | 2 | 8 | 226.40 ms | 132.47 ms | -93.93 ms | 0.833 | 1.000 | 22 | 1.00 GiB | -1.0 |
| 4 | 8 | 2 | 236.20 ms | 130.95 ms | -105.25 ms | 0.917 | 1.000 | 14 | 4.00 GiB | -1.0 |
| 4 | 8 | 8 | 158.67 ms | 127.41 ms | -31.25 ms | 0.958 | 1.000 | 14 | 4.00 GiB | -1.0 |
| 8 | 2 | 2 | 228.26 ms | 132.06 ms | -96.20 ms | 0.500 | 1.000 | 21 | 1.00 GiB | -1.0 |
| 8 | 2 | 8 | 235.54 ms | 130.57 ms | -104.97 ms | 0.500 | 1.000 | 21 | 1.00 GiB | -1.0 |
| 8 | 8 | 2 | 423.13 ms | 136.78 ms | -286.35 ms | 0.667 | 1.000 | 14 | 4.00 GiB | -1.0 |
| 8 | 8 | 8 | 309.46 ms | 133.55 ms | -175.91 ms | 0.667 | 1.000 | 14 | 4.00 GiB | -1.0 |

## 读法

这组 medium pilot 开始支撑主 claim：在 50-adapter hot/cold weak scenario 中，all-cloud cache-limited 出现明显 adapter load/cache tail，cloud load events 为 14-22，SLO 降到 0.5-0.958；ours 在使用 90% hidden longtrace-p95 residual target 时，8/8 场景都赢 p95，并且 SLO 都达到 1.0，同时 cloud-side adapter exposure 从 1.0 降到 0.0。

它也显示 edge cache 的作用：edge slots=8 时 edge hit rate 从 0.125 提升到 0.542，但由于当前 edge load cost 设为 0，p95 主要由 residual target 决定；后续如果加入真实 edge adapter load/prefetch cost，需要重新评估 edge slots 对 p95/SLO 的影响。

## 边界

- 这仍是 optimized-target production matrix：ours 的 edge residual 使用 `p95 * 0.1 = 96.658 ms`，代表 90% remote RTT hiding target，不是已经实现的 fused/overlap provider 实测。
- adapters 是由 3 个真实 animal LoRA snapshot alias 成 50 个逻辑 adapters，用于 cache/load stress；不是 50 个语义不同的真实 LoRA。
- 每个 run 只有 24 requests，足够做 pipeline/medium pilot，但还不是最终统计强度。
- ours throughput 低于 cloud baseline，主要因为注入了 edge residual e2e cost；最终 throughput claim 仍需 fused/overlap 实测和更长 request-rate run。

## 下一步

1. 扩到 100 adapters hot/cold，保持 request rate 4/8，观察 p95/SLO 是否继续稳定。
2. 加入 Zipf 50/100 adapters，确认不是只在 hot/cold switching 下成立。
3. 把 requests 从 24 增到 80 或更多，降低短 run 抖动。
4. 用真实 fused/overlap provider trace 替换 `edge-cost-scale=0.1` projection。
