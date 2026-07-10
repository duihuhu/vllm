# Longtrace Optimized Scheduler Cache Grid（2026-06-30）

## 目的

这张表把最保守的 8016 longtrace p95 RTT anchor 放进完整 cache-limit grid，并模拟后续 grouped/fused provider、batch scheduler 或 serving overlap 隐藏 75%/90% remote RTT 后的结果。它回答：如果我们实现目标优化，是否能在 cloud slots=2/8、edge slots=2/8、cloud miss=100/500 ms 的完整 weak-scenario grid 中稳定接近或超过 all-cloud。

## Results

| hidden RTT | cloud miss | cloud slots | edge slots | p95 wins | SLO wins | mean p95 delta vs limited | worst p95 delta vs limited | mean p99 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT | cloud loads -> our loads | memory saved | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 90% | 100 ms | 2 | 2 | 0/12 | 0/12 | 123.30 ms | 123.30 ms | 120.73 ms | 223.30 ms | 296.86 ms | 162.23 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| 90% | 100 ms | 2 | 8 | 1/12 | 0/12 | 112.76 ms | 123.30 ms | 120.73 ms | 212.76 ms | 286.32 ms | 162.23 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| 90% | 100 ms | 8 | 2 | 0/12 | 0/12 | 123.30 ms | 123.30 ms | 122.54 ms | 223.30 ms | 296.86 ms | 162.23 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| 90% | 100 ms | 8 | 8 | 1/12 | 0/12 | 112.76 ms | 123.30 ms | 122.54 ms | 212.76 ms | 286.32 ms | 162.23 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 90% | 500 ms | 2 | 2 | 12/12 | 12/12 | -276.70 ms | -276.70 ms | -279.27 ms | 223.30 ms | 296.86 ms | 162.23 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| 90% | 500 ms | 2 | 8 | 12/12 | 12/12 | -287.24 ms | -276.70 ms | -279.27 ms | 212.76 ms | 286.32 ms | 162.23 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| 90% | 500 ms | 8 | 2 | 12/12 | 0/12 | -276.70 ms | -276.70 ms | -277.46 ms | 223.30 ms | 296.86 ms | 162.23 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| 90% | 500 ms | 8 | 8 | 12/12 | 12/12 | -287.24 ms | -276.70 ms | -277.46 ms | 212.76 ms | 286.32 ms | 162.23 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 75% | 100 ms | 2 | 2 | 0/12 | 0/12 | 268.28 ms | 268.28 ms | 265.71 ms | 368.28 ms | 441.84 ms | 307.22 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| 75% | 100 ms | 2 | 8 | 0/12 | 0/12 | 257.75 ms | 268.28 ms | 265.71 ms | 357.75 ms | 431.31 ms | 307.22 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| 75% | 100 ms | 8 | 2 | 0/12 | 0/12 | 268.28 ms | 268.28 ms | 267.52 ms | 368.28 ms | 441.84 ms | 307.22 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| 75% | 100 ms | 8 | 8 | 0/12 | 0/12 | 257.75 ms | 268.28 ms | 267.52 ms | 357.75 ms | 431.31 ms | 307.22 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 75% | 500 ms | 2 | 2 | 12/12 | 0/12 | -131.72 ms | -131.72 ms | -134.29 ms | 368.28 ms | 441.84 ms | 307.22 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| 75% | 500 ms | 2 | 8 | 12/12 | 0/12 | -142.25 ms | -131.72 ms | -134.29 ms | 357.75 ms | 431.31 ms | 307.22 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| 75% | 500 ms | 8 | 2 | 12/12 | 0/12 | -131.72 ms | -131.72 ms | -132.48 ms | 368.28 ms | 441.84 ms | 307.22 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| 75% | 500 ms | 8 | 8 | 12/12 | 0/12 | -142.25 ms | -131.72 ms | -132.48 ms | 357.75 ms | 431.31 ms | 307.22 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |

## 结论

- 75% hidden RTT 下，cloud miss=500 ms 的四个 cache 组合合计 48/48 p95 wins，但 SLO wins 为 0/48。
- 90% hidden RTT 下，cloud miss=500 ms 的四个 cache 组合仍为 48/48 p95 wins，SLO wins 提升到 36/48；edge slots=2 时仍可能因 edge cache miss/load tail 失去部分 SLO。
- cloud miss=100 ms 即使 90% hidden RTT 也只有 2/48 p95 wins，因此最终 claim 仍应限定在 cloud cache miss/load tail 明显的 weak scenario。
- 这个 grid 把优化目标和系统组件绑定起来：fused/overlap 负责隐藏 provider RTT，edge cache/prefetch 负责减少 edge load tail；二者缺一不可。
