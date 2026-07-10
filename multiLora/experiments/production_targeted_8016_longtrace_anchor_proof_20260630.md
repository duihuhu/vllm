# Production-targeted 8016 Longtrace Anchor Proof（2026-06-30）

## 目的

此前 production-targeted proof 使用 5 条 provider trace。这里用新的 24-request / 16-provider-call 8016 targeted-break longtrace 替换 anchor，重算关键 weak-scenario 结论。

## Longtrace anchor

| metric | value |
|---|---:|
| provider calls | 16 |
| mean RTT | 334.01 ms |
| p50 RTT | 231.07 ms |
| p95 RTT | 966.58 ms |
| p99 RTT | 985.53 ms |
| serving p95 TTFT | 2116.78 ms |
| serving p95 TPOT | 444.70 ms |

## Cache-limited cloud comparison

| anchor | p95 wins | SLO wins | mean p95 delta vs limited | worst p95 delta vs limited | mean p99 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT | cloud loads -> our loads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long_mean | 12/12 | 0/12 | -49.88 ms | -39.35 ms | -40.11 ms | 450.12 ms | 523.68 ms | 399.59 ms | 20447 -> 14172 |
| long_p95 | 0/12 | 0/12 | 582.69 ms | 593.22 ms | 592.46 ms | 1082.69 ms | 1156.24 ms | 1032.16 ms | 20447 -> 14172 |
| long_p99 | 0/12 | 0/12 | 601.64 ms | 612.17 ms | 611.41 ms | 1101.64 ms | 1175.20 ms | 1051.11 ms | 20447 -> 14172 |

## Overlap sensitivity using long p95 anchor

| remote scale | hidden RTT | p95 wins | SLO wins | mean p95 delta vs limited | mean p95 delta vs hot | mean ours p95 TTFT | mean ours p95 TPOT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0% | 0/12 | 0/12 | 582.69 ms | 1082.69 ms | 1156.24 ms | 1032.16 ms |
| 0.75 | 25% | 0/12 | 0/12 | 341.04 ms | 841.04 ms | 914.60 ms | 790.51 ms |
| 0.50 | 50% | 1/12 | 0/12 | 99.40 ms | 599.40 ms | 672.95 ms | 548.87 ms |
| 0.25 | 75% | 12/12 | 0/12 | -142.25 ms | 357.75 ms | 431.31 ms | 307.22 ms |
| 0.10 | 90% | 12/12 | 12/12 | -287.24 ms | 212.76 ms | 286.32 ms | 162.23 ms |

## 结论

- long mean RTT anchor 仍然能在 cloud miss=500 ms 下取得 12/12 p95 wins。
- long p95/p99 RTT anchor 都是 0/12 p95 wins，说明旧 5-call anchor 过于乐观，provider tail 是当前 proof 的主要风险。
- 使用 long p95 anchor 时，需要隐藏约 75% remote RTT 才能恢复 12/12 p95 wins；需要隐藏约 90% remote RTT 才能达到 12/12 SLO wins。
- 因此最终 claim 应从“当前 production 已接近 cloud”收紧为：当前 production mean path 支持 weak-scenario p95 优势，但要把保守 tail 也变成稳定 proof，需要 fused/overlap 把 75%-90% remote RTT 隐藏掉。
