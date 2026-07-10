# Production-targeted 8016 Overlap Sensitivity（2026-06-30）

## 目的

这张表量化一个关键问题：在最保守的 production-targeted p95 RTT anchor 下，如果 grouped/fused provider、direct GPU consume、batch scheduler 或 serving-level overlap 能隐藏一部分 remote RTT，our 什么时候能稳定超过 cache-limited all-cloud，并什么时候能赢 SLO。

实验固定为 cloud cache slots=8、edge cache slots=8、cloud miss=500 ms、10/50/100 adapters、Zipf、2/4/8/16 req/s。`remote scale=1.0` 是当前 p95 RTT，`0.75/0.5/0.25/0.1` 分别表示隐藏 25/50/75/90% remote RTT。

## Results

| remote scale | hidden RTT | p95 wins | SLO wins | mean p95 delta vs limited | worst p95 delta vs limited | mean p99 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT | cloud loads -> our loads | memory saved | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0% | 1/12 | 0/12 | 112.72 ms | 123.25 ms | 122.49 ms | 612.72 ms | 686.28 ms | 562.19 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 0.75 | 25% | 12/12 | 0/12 | -11.43 ms | -0.90 ms | -1.66 ms | 488.57 ms | 562.13 ms | 438.04 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 0.50 | 50% | 12/12 | 0/12 | -135.58 ms | -125.05 ms | -125.82 ms | 364.42 ms | 437.97 ms | 313.88 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 0.25 | 75% | 12/12 | 12/12 | -259.74 ms | -249.21 ms | -249.97 ms | 240.26 ms | 313.82 ms | 189.73 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| 0.10 | 90% | 12/12 | 12/12 | -334.23 ms | -323.70 ms | -324.46 ms | 165.77 ms | 239.33 ms | 115.24 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |

## 结论

- 当前 p95 RTT anchor（scale=1.0）只有 1/12 p95 wins，SLO 为 0/12。
- 只要隐藏 25% remote RTT（scale=0.75），p95 wins 就达到 12/12；这说明超过 cache-limited cloud 的 p95 门槛并不高。
- 要让 SLO wins 达到 12/12，需要隐藏约 75% remote RTT（scale=0.25）；90% hidden 时，剩余 remote p95 RTT 约 49.66 ms，mean p95 delta vs hot-cache cloud 降到 165.77 ms。
- 因此下一步系统优化目标可以量化为：先实现至少 25% overlap/fusion 以稳定 p95 win，再实现约 75% overlap/fusion 以支撑 SLO claim。
