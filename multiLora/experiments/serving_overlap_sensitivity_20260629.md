# Serving Overlap Sensitivity

## Scope

这张表回答：如果 serving-level batching/overlap 能隐藏一部分 remote provider cost，Zipf provider-gap rows 的 TPOT/SLO 需要多少 overlap 才能补上。

## provider_gap_mean_cloudload500

Remote TTFT=214.35 ms，remote TPOT=71.45 ms。

| overlap | visible remote | p95 delta vs limited | p95 delta vs hot | p95 TPOT | SLO | p95 wins limited | SLO wins limited |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 100% | -285.65 ms | 214.35 ms | 137.03 ms | 0.00 | 12/12 | 0/12 |
| 25% | 75% | -339.24 ms | 160.76 ms | 119.16 ms | 0.00 | 12/12 | 0/12 |
| 50% | 50% | -392.82 ms | 107.18 ms | 101.30 ms | 1.00 | 12/12 | 12/12 |
| 75% | 25% | -446.41 ms | 53.59 ms | 83.44 ms | 1.00 | 12/12 | 12/12 |
| 90% | 10% | -478.56 ms | 21.44 ms | 72.72 ms | 1.00 | 12/12 | 12/12 |

## provider_gap_p95_cloudload500

Remote TTFT=347.69 ms，remote TPOT=115.90 ms。

| overlap | visible remote | p95 delta vs limited | p95 delta vs hot | p95 TPOT | SLO | p95 wins limited | SLO wins limited |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 100% | -152.31 ms | 347.69 ms | 181.47 ms | 0.00 | 12/12 | 0/12 |
| 25% | 75% | -239.23 ms | 260.77 ms | 152.50 ms | 0.00 | 12/12 | 0/12 |
| 50% | 50% | -326.15 ms | 173.85 ms | 123.52 ms | 0.00 | 12/12 | 0/12 |
| 75% | 25% | -413.08 ms | 86.92 ms | 94.55 ms | 1.00 | 12/12 | 12/12 |
| 90% | 10% | -465.23 ms | 34.77 ms | 77.16 ms | 1.00 | 12/12 | 12/12 |

## Reading

- p95 win 已经在 0% overlap 下成立于 cloud miss=500 ms 场景；overlap 的主要作用是把 TTFT/SLO 和 TPOT 拉回可用区间。
- mean anchor 约 50% overlap 后可达到 12/12 SLO wins；p95 anchor 需要约 75% overlap 才达到 12/12 SLO wins。
- 这给下一步系统目标一个量化门槛：serving-level scheduler 至少要隐藏 约一半到四分之三的 remote provider latency，才能让保守 provider-gap target 从 p95 优势推进到 SLO 优势。

## Boundary

Sensitivity over existing trace-level provider-gap rows. It models serving-level overlap as hiding a fraction of remote TTFT/TPOT; it is not a new measured serving run.
