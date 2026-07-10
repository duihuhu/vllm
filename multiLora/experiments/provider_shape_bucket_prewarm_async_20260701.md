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
| 128 | 3 | 13 | 0.812 | 1026.77 ms | 5928.70 ms | 5925.66 ms | `{"async_refresh_pending": 1, "cache_miss": 1, "reuse": 12, "shape_device_dtype_mismatch": 2}` |
| 256 | 2 | 14 | 0.875 | 820.16 ms | 3866.63 ms | 1463.75 ms | `{"async_refresh_started": 1, "cache_miss": 1, "reuse": 13, "shape_device_dtype_mismatch": 1}` |

## 读法

- `bucket=0` 是严格 shape cache。
- `bucket>0` 会把行数 padding 到 bucket 上界，请求和缓存都按 bucket shape 走，前台返回时再 slice 回真实行数。
- 这是 TPOT 优化实验开关，不是默认策略；质量仍需单独验证。
