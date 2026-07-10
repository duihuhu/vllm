# Provider Shape Bucket Cache Benchmark（2026-07-01）

## 配置

| item | value |
|---|---|
| rows | 24,32,40,48,72,96,152,104,24,32,40,48,72,96,152,104,24,32,40,48,72,96,152,104,24,32,40,48,72,96,152,104 |
| bucket_sizes | 0,128,256 |
| every_n | 8 |
| async_refresh | True |
| wire_dtype | int8 |
| codec_backend | torch_cuda |

## 结果

| bucket | real calls | reuse calls | reuse ratio | step mean | step p95 | provider RTT p95 | reasons |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 8 | 24 | 0.750 | 780.38 ms | 4141.62 ms | 5648.69 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 21, "shape_device_dtype_mismatch": 7}` |
| 128 | 2 | 30 | 0.938 | 498.45 ms | 2344.90 ms | 10449.07 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 27, "shape_device_dtype_mismatch": 1}` |
| 256 | 1 | 31 | 0.969 | 333.83 ms | 0.60 ms | 10615.39 ms | `{"async_refresh_pending": 2, "async_refresh_started": 1, "cache_miss": 1, "reuse": 28}` |

## 读法

- `bucket=0` 是严格 shape cache。
- `bucket>0` 会把行数 padding 到 bucket 上界，请求和缓存都按 bucket shape 走，前台返回时再 slice 回真实行数。
- 这是 TPOT 优化实验开关，不是默认策略；质量仍需单独验证。
