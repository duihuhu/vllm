# Hot-cache Gap Audit（2026-06-30）

## 目的

这份 audit 把 “超过 cache-limited cloud” 和 “接近 all-cloud hot-cache” 分开。前者是当前主 claim，后者是 raw-performance upper bound gap，不能混写。

## Gap Table

| scope | mode | p95 TTFT | delta vs hot-cache p95 | beats hot-cache | SLO | evidence |
|---|---|---:|---:|---:|---:|---|
| Zipf cache grid | 90% hidden long-p95 | 286.32 ms | 212.76 ms | false | 12/12 | `longtrace_optimized_scheduler_cache_grid_20260630.md` |
| Zipf cache grid | 75% hidden long-p95 | 431.31 ms | 357.75 ms | false | 0/12 | `longtrace_optimized_scheduler_cache_grid_20260630.md` |
| Hot/cold 100 adapters | ours hot/cold long-p95 75% hidden prefetch | 288.19 ms | -461.73 ms | true | p95<=200 false | `hotcold_longtrace_optimized_20260630.md` |
| Hot/cold 100 adapters | ours hot/cold long-p95 90% hidden prefetch | 143.21 ms | -606.71 ms | true | p95<=200 true | `hotcold_longtrace_optimized_20260630.md` |
| Hot/cold 100 adapters | ours hot/cold long-p95 90% hidden edge limited | 168.43 ms | -581.49 ms | true | p95<=200 true | `hotcold_longtrace_optimized_20260630.md` |

## 结论

- 当前最强、安全的主 claim 是超过 cache-limited all-cloud，而不是无条件超过 hot-cache all-cloud。
- Zipf optimized 90% hidden 在 cloud miss=500 ms 下能赢 SLO，但相对 hot-cache p95 仍有约 212.76 ms gap。
- Hot/cold measured artifact 中，optimized rows 看起来比 hot-cache p95 还低；但这是因为该 hot/cold run 的 all-cloud hot-cache 自身 tail 很高，不能推广成普遍超过 hot-cache cloud。
- 论文表述建议：use hot-cache cloud as upper bound / reference gap；use cache-limited cloud as the main weakness baseline for exceed claim.
