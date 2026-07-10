# Hot/Cold Production-targeted 8016 Anchor（2026-06-30）

## 目的

这份结果把 8016 graph-safe targeted-break 的真实 provider RTT 接入真实 A100 hot/cold 100-adapter serving artifact。它回答的是：在 hot/cold 切换这个 all-cloud 弱点场景中，如果直接使用当前 production path 的 mean/p95 provider RTT，our 还能否超过 cache-limited cloud。

## Anchor

| metric | value |
|---|---:|
| previous residual | 71.45 ms |
| production mean RTT | 238.17 ms |
| production p95 RTT | 496.61 ms |
| provider calls | 5 |
| mean provider compute | 0.63 ms |

## Baselines

| mode | p95 TTFT | p99 TTFT | SLO | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 0.512 | 100 | 3.56 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 0.463 | 8 | 2.12 GiB | 1.0 |

## Production-targeted Rows

| mode | residual | p95 TTFT | p99 TTFT | vs cache-limited p95 | vs hot p95 | beats limited p95 | cloud memory saved | edge LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours production-targeted 8016 prefetch mean | 238.17 ms | 284.71 ms | 292.12 ms | -196.03 ms | -465.21 ms | true | 0.12 GiB | 100 | 0.0 |
| ours production-targeted 8016 prefetch p95 | 496.61 ms | 543.16 ms | 550.57 ms | 62.42 ms | -206.76 ms | false | 0.12 GiB | 100 | 0.0 |
| ours production-targeted 8016 edge-cache-limited mean | 238.17 ms | 309.94 ms | 312.18 ms | -170.81 ms | -439.98 ms | true | 0.12 GiB | 8 | 0.0 |
| ours production-targeted 8016 edge-cache-limited p95 | 496.61 ms | 568.38 ms | 570.63 ms | 87.64 ms | -181.54 ms | false | 0.12 GiB | 8 | 0.0 |

## 结论

- mean RTT anchor 下，prefetch 和 edge-cache-limited 两行仍低于 cache-limited cloud p95，分别快 196.03 ms 和 170.81 ms。
- p95 RTT anchor 下，两行都不再低于 cache-limited cloud p95；这说明 hot/cold 支撑对 provider tail 很敏感，不能只靠当前 production path claim 稳定超过。
- adapter privacy boundary 仍成立：cloud privacy exposure 从 1.0 降到 0.0，cloud 侧不驻留 adapter。
- 这一步补上了 hot/cold workload 的 production-targeted 压力测试，下一步应把 provider p95 RTT 降到 mean RTT 附近，或通过 overlap/batch 隐藏 tail。

## Boundary

This is a measured-cost projection over the existing hot/cold serving artifact, not a fresh production real-residual hot/cold request-rate run.
