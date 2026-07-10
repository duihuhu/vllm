# Row-bucket Cache TPOT Experiment（2026-07-01）

## Controlled varying-shape benchmark

| bucket | real calls | reuse calls | reuse ratio | step p95 | reasons |
|---:|---:|---:|---:|---:|---|
| 0 | 8 | 0 | 0.000 | 5599.46 ms | `{"scheduled_refresh": 1, "shape_device_dtype_mismatch": 7}` |
| 128 | 2 | 6 | 0.750 | 8719.61 ms | `{"reuse": 6, "scheduled_refresh": 1, "shape_device_dtype_mismatch": 1}` |
| 256 | 1 | 7 | 0.875 | 7007.15 ms | `{"reuse": 7, "scheduled_refresh": 1}` |

## Controlled repeated-shape async benchmark

| bucket | real calls | reuse calls | reuse ratio | step p95 | reasons |
|---:|---:|---:|---:|---:|---|
| 0 | 8 | 24 | 0.750 | 4141.62 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 21, "shape_device_dtype_mismatch": 7}` |
| 128 | 2 | 30 | 0.938 | 2344.90 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 27, "shape_device_dtype_mismatch": 1}` |
| 256 | 1 | 31 | 0.969 | 0.60 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 28}` |

## Serving rate=4 comparison

| mode | completed | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | throughput | trace rows | real RPC | reuse | foreground RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_bucket_rate4 | 64/64 | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 2.81 req/s | 8 | 8 | 0 | 5590.08 ms |
| bucket128_rate4 | 64/64 | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 4.17 req/s | 3 | 2 | 1 | 10072.91 ms |
| bucket256_rate4 | 64/64 | 30579.99 ms | 11.30 ms | 11.74 ms | 30655.67 ms | 2.06 req/s | 3 | 2 | 1 | 20645.61 ms |

## 结论

- row-bucket cache 能显著减少 high-load 下的 shape miss：controlled benchmark 中 bucket=0 为 8 次真实 RPC，bucket=128/256 降到 2/1 次。
- 在 repeated-shape async benchmark 中，bucket=256 的 step p95 降到 0.60 ms，说明 seed 之后的 TPOT path 可以很快。
- 但 serving rate=4 下，bucket=128/256 虽然把 p95 TPOT 从 2538.33 ms 拉回到 12.72/11.30 ms，却把 p95 TTFT 保持在 14.76s/30.58s，因为首次 seed 大 bucket 在前台同步发生。
- 因此 row-bucket 不能直接作为最终策略；下一步应做 background prewarm/grouped refresh，或者 row-slice cache 避免大 bucket 前台 seed。
