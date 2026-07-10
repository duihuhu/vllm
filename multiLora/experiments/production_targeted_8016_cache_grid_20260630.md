# Production-targeted 8016 Cache Grid（2026-06-30）

## 目的

这张表把 8016 graph-safe targeted-break 的真实 provider RTT anchor 放进 Zipf weak-scenario simulator，并显式扫描 cloud LoRA cache slots 与 our edge cache slots。它补齐目标中的 cache-limit/prefetch 维度：cloud slots=2/8，edge slots=2/8，cloud miss=100/500 ms，adapter counts=10/50/100，request rates=2/4/8/16。

## Summary

| anchor | cloud miss | cloud slots | edge slots | p95 wins | SLO wins | mean p95 delta vs limited | worst p95 delta vs limited | mean p99 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT | cloud loads -> our loads | cloud memory saved | privacy delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean RTT | 100 ms | 2 | 2 | 0/12 | 0/12 | 264.81 ms | 264.81 ms | 262.23 ms | 364.81 ms | 438.36 ms | 303.74 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| mean RTT | 100 ms | 2 | 8 | 0/12 | 0/12 | 254.28 ms | 264.81 ms | 262.23 ms | 354.28 ms | 427.83 ms | 303.74 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| mean RTT | 100 ms | 8 | 2 | 0/12 | 0/12 | 264.81 ms | 264.81 ms | 264.04 ms | 364.81 ms | 438.36 ms | 303.74 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| mean RTT | 100 ms | 8 | 8 | 0/12 | 0/12 | 254.28 ms | 264.81 ms | 264.04 ms | 354.28 ms | 427.83 ms | 303.74 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| mean RTT | 500 ms | 2 | 2 | 12/12 | 0/12 | -135.19 ms | -135.19 ms | -137.77 ms | 364.81 ms | 438.36 ms | 303.74 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| mean RTT | 500 ms | 2 | 8 | 12/12 | 0/12 | -145.72 ms | -135.19 ms | -137.77 ms | 354.28 ms | 427.83 ms | 303.74 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| mean RTT | 500 ms | 8 | 2 | 12/12 | 0/12 | -135.19 ms | -135.19 ms | -135.96 ms | 364.81 ms | 438.36 ms | 303.74 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| mean RTT | 500 ms | 8 | 8 | 12/12 | 0/12 | -145.72 ms | -135.19 ms | -135.96 ms | 354.28 ms | 427.83 ms | 303.74 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| p95 RTT | 100 ms | 2 | 2 | 0/12 | 0/12 | 523.25 ms | 523.25 ms | 520.68 ms | 623.25 ms | 696.81 ms | 562.19 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| p95 RTT | 100 ms | 2 | 8 | 0/12 | 0/12 | 512.72 ms | 523.25 ms | 520.68 ms | 612.72 ms | 686.28 ms | 562.19 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| p95 RTT | 100 ms | 8 | 2 | 0/12 | 0/12 | 523.25 ms | 523.25 ms | 522.49 ms | 623.25 ms | 696.81 ms | 562.19 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| p95 RTT | 100 ms | 8 | 8 | 0/12 | 0/12 | 512.72 ms | 523.25 ms | 522.49 ms | 612.72 ms | 686.28 ms | 562.19 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |
| p95 RTT | 500 ms | 2 | 2 | 0/12 | 0/12 | 123.25 ms | 123.25 ms | 120.68 ms | 623.25 ms | 696.81 ms | 562.19 ms | 43579 -> 31839 | 1.00 GiB | -1.0 |
| p95 RTT | 500 ms | 2 | 8 | 1/12 | 0/12 | 112.72 ms | 123.25 ms | 120.68 ms | 612.72 ms | 686.28 ms | 562.19 ms | 43579 -> 14172 | 1.00 GiB | -1.0 |
| p95 RTT | 500 ms | 8 | 2 | 0/12 | 0/12 | 123.25 ms | 123.25 ms | 122.49 ms | 623.25 ms | 696.81 ms | 562.19 ms | 20447 -> 31839 | 4.00 GiB | -1.0 |
| p95 RTT | 500 ms | 8 | 8 | 1/12 | 0/12 | 112.72 ms | 123.25 ms | 122.49 ms | 612.72 ms | 686.28 ms | 562.19 ms | 20447 -> 14172 | 4.00 GiB | -1.0 |

## 结论

- mean RTT anchor 下，cloud miss=500 ms 时四个 cache 组合合计 48/48 p95 wins；说明只要 provider tail 接近 mean，our 在 cache-limited cloud 弱点场景中很稳。
- p95 RTT anchor 下，cloud miss=500 ms 只有 2/48 p95 wins；provider tail 会吃掉 cache/prefetch 带来的大部分优势。
- cloud miss=100 ms 时所有组合合计 0/96 p95 wins，说明不能 claim 无条件超过 cloud；必须定位到 cloud cache miss/load tail 明显的 weak scenario。
- edge slots=8 相比 edge slots=2 能减少 our adapter load events，在 p95 RTT anchor 下甚至决定是否还有少量 wins；因此 edge cache/prefetch 是必要组件，但它不能单独解决 provider RTT tail。
- 所有 production-targeted rows 的 SLO wins 仍为 0，下一步必须做 fused provider、direct GPU consume、batch scheduling 或 serving overlap。
