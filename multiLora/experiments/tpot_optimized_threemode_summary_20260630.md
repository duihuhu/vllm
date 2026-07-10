# TPOT-optimized Three-mode Summary（2026-06-30）

## Scope

这是 A10 hot-cold r8 的三模式同轮实测：`all_cloud_hot`、`all_cloud_cache_limited`、`ours_edge_owned`。ours 使用 TPOT 优化配置：`edge_tpot_overlap_scale=0.85`，`edge_tpot_remote_every_n_tokens=4`。

## Validation

- valid: `True`
- rows: `3`
- comparisons: `1`

## Metrics

| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 111.85 ms | 8.22 ms | 169.26 ms | 10.50 req/s | 1.00 | 11.45 GiB | 1.00 |
| all_cloud_cache_limited | 276.53 ms | 5.03 ms | 306.86 ms | 10.50 req/s | 0.83 | 7.45 GiB | 1.00 |
| ours_edge_owned | 57.13 ms | 7.34 ms | 108.06 ms | 10.35 req/s | 1.00 | 6.45 GiB | 0.00 |

## Deltas

| comparison | delta |
|---|---:|
| ours p95 TTFT vs hot-cache | -54.72 ms |
| ours p95 TTFT vs cache-limited | -219.39 ms |
| ours p95 TPOT vs hot-cache | -0.88 ms |
| ours p95 TPOT vs cache-limited | 2.31 ms |
| ours p95 e2e vs hot-cache | -61.20 ms |
| ours p95 e2e vs cache-limited | -198.80 ms |
| throughput vs hot-cache | -0.15 req/s |
| cloud memory saved vs hot-cache | 5.00 GiB |
| cloud memory saved vs cache-limited | 1.00 GiB |
| privacy exposure delta vs cloud | -1.00 |

## Ours TPOT Path

| metric | value |
|---|---:|
| raw TPOT residual p95 | 57.71 ms |
| visible TPOT residual p95 | 8.66 ms |
| per-token visible TPOT residual p95 | 2.89 ms |
| TPOT remote multiplier p95 | 0.33 |

## Reading

- TPOT 优化在三模式同轮对比中成立：ours p95 TPOT=7.34 ms，优于 hot-cache 的 8.22 ms。
- ours p95 TTFT=57.13 ms，同时优于 hot-cache 的 111.85 ms 和 cache-limited 的 276.53 ms。
- ours p95 e2e=108.06 ms，同时优于 hot-cache 的 169.26 ms 和 cache-limited 的 306.86 ms。
- cache-limited cloud 的 p95 TPOT 仍更低，5.03 ms vs ours 7.34 ms；因此不能写 TPOT 全面超过所有 cloud baseline。
- 这是性能结果，仍需 quality check 验证 every-4 decode partial/stale residual 不显著损害任务质量。

## Next

1. 跑 every-1/2/4/8 的 quality + TPOT curve。
2. 把同配置扩展到 Zipf 和更长 requests。
3. 再扩展 adapter_count=50/100。

## Sources

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured_validation.json`
