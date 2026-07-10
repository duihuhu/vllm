# Production-targeted 8016 Weak-scenario Anchor（2026-06-30）

## 目的

这份结果把最新 8016 graph-safe targeted-break production trace 接入原来的 weak-scenario proxy。它不是新的乐观 target，而是一个更保守的压力测试：如果直接用当前 non-eager production path 的真实 Jetson provider RTT 作为 remote residual cost，our 在 10/50/100 adapters、Zipf request 分布和 2/4/8/16 req/s 下还能否超过 cache-limited all-cloud。

## Provider anchor

| metric | value |
|---|---:|
| provider calls | 5 |
| mean provider RTT | 238.17 ms |
| p95 provider RTT | 496.61 ms |
| min/max provider RTT | 59.56 / 547.99 ms |
| mean provider compute | 0.63 ms |
| mean request payload | 16.45 KiB |
| mean response payload | 65.82 KiB |

## Weak-scenario result

| case | cloud miss | anchor | p95 wins | SLO wins | mean p95 delta vs limited | worst p95 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT | cloud loads -> our loads | privacy delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prod8016_mean_load100 | 100 ms | mean RTT | 0/12 | 0/12 | 138.17 ms | 138.17 ms | 238.17 ms | 311.72 ms | 303.74 ms | 20447 -> 0 | -1.0 |
| prod8016_mean_load500 | 500 ms | mean RTT | 12/12 | 0/12 | -261.83 ms | -261.83 ms | 238.17 ms | 311.72 ms | 303.74 ms | 20447 -> 0 | -1.0 |
| prod8016_p95_load100 | 100 ms | p95 RTT | 0/12 | 0/12 | 396.61 ms | 396.61 ms | 496.61 ms | 570.17 ms | 562.19 ms | 20447 -> 0 | -1.0 |
| prod8016_p95_load500 | 500 ms | p95 RTT | 12/12 | 0/12 | -3.39 ms | -3.39 ms | 496.61 ms | 570.17 ms | 562.19 ms | 20447 -> 0 | -1.0 |

## 结论

- 用当前 8016 production-targeted trace 的 mean RTT 做 anchor 时，cloud miss=500 ms 下 p95 wins 为 12/12；用更保守的 p95 RTT 做 anchor 时，cloud miss=500 ms 下 p95 wins 仍为 12/12。
- cloud miss=100 ms 时 mean/p95 anchor 都是 0/12 wins，说明当前 production path 不能 claim 无条件超过 all-cloud；它只在 cloud adapter load tail 明显的 weak scenario 中支撑 p95 优势。
- SLO wins 仍为 0/12，原因是当前 provider RTT mean=238.17 ms、p95=496.61 ms，已经超过 200 ms TTFT SLO；下一步必须通过 grouped/fused provider、direct GPU consume、batch scheduling 或 serving-level overlap 隐藏大部分 remote latency。
- 这个结果比旧 provider-gap projection 更贴近真实 non-eager serving path：它保留了 adapter 不进入 cloud 的 privacy boundary，同时诚实暴露了当前 production path 距离 hot-cache cloud 还有明显 gap。
