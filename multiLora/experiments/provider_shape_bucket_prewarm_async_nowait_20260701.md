# Provider Shape Bucket Cache Benchmark（2026-07-01）

## 配置

| item | value |
|---|---|
| rows | 24,32,40,48,72,96,152,104,24,32,40,48,72,96,152,104 |
| bucket_sizes | 128,256 |
| every_n | 8 |
| async_refresh | True |
| bucket_prewarm | True |
| wire_dtype | int8 |
| codec_backend | torch_cuda |

## 结果

| bucket | real calls | reuse calls | reuse ratio | step mean | step p95 | provider RTT p95 | reasons |
|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 3 | 13 | 0.812 | 1046.94 ms | 6273.55 ms | 5929.86 ms | `{"async_refresh_pending": 1, "cache_miss": 1, "reuse": 12, "shape_device_dtype_mismatch": 2}` |
| 256 | 2 | 14 | 0.875 | 797.86 ms | 3565.43 ms | 1274.96 ms | `{"async_refresh_started": 1, "cache_miss": 1, "reuse": 13, "shape_device_dtype_mismatch": 1}` |

## 读法

- `bucket=0` 是严格 shape cache。
- `bucket>0` 会把行数 padding 到 bucket 上界，请求和缓存都按 bucket shape 走，前台返回时再 slice 回真实行数。
- 这是 TPOT 优化实验开关，不是默认策略；质量仍需单独验证。
