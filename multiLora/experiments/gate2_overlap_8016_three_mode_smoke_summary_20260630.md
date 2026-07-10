# Gate 2 Three-Mode Smoke Summary（2026-06-30）

## Scope

这是一个 measured serving 三模式 smoke：`all_cloud_hot`、`all_cloud_cache_limited`、`ours_edge_owned` 在同一场景下运行。它验证三模式比较链路，不作为最终 all-cloud weak-scenario win。

## Scenario

| item | value |
|---|---:|
| adapter count | 8 |
| workload | zipf |
| request rate | 2.0 req/s |
| requests per mode | 4 |
| cloud cache slots | 2 |
| edge cache slots | 2 |
| validation | True |

## Metrics

| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 82.39 ms | 2.57 ms | 90.04 ms | 4.08 req/s | 1.00 | 10.45 GiB | 1.00 |
| all_cloud_cache_limited | 42.69 ms | 3.72 ms | 50.05 ms | 4.07 req/s | 1.00 | 7.45 GiB | 1.00 |
| ours_edge_owned | 54.22 ms | 22.14 ms | 120.65 ms | 3.80 req/s | 1.00 | 6.45 GiB | 0.00 |

## Comparison

| comparison | delta |
|---|---:|
| ours p95 TTFT vs hot-cache | -28.17 ms |
| ours p95 TTFT vs cache-limited | 11.52 ms |
| cloud memory saved vs cache-limited | 1.00 GiB |
| privacy exposure delta | -1.00 |

## Overlap Check

ours raw p95 residual 57.71 ms，hidden 37.71 ms，visible 20.00 ms。

## Reading

- 这个 smoke 证明三模式 measured comparison 已经打通：runtime LoRA baseline、edge-owned ours、overlap 指标和 validator 都能一起工作。
- 轻载 8-adapter 场景不是 cloud weak scenario：ours 比 hot-cache 快 28.17 ms，但比 cache-limited 慢 11.52 ms。
- 下一步应把场景推到 10/50/100 adapters、hot-cold/Zipf、request-rate sweep。

## Sources

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke_validation.json`
