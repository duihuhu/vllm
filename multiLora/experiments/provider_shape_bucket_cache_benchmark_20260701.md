# Provider Shape Bucket Cache Benchmark（2026-07-01）

## 配置

| item | value |
|---|---|
| rows | 24,32,40,48,72,96,152,104 |
| bucket_sizes | 0,128,256 |
| every_n | 8 |
| async_refresh | False |
| wire_dtype | int8 |
| codec_backend | torch_cuda |

## 结果

| bucket | real calls | reuse calls | reuse ratio | step mean | step p95 | provider RTT p95 | reasons |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 8 | 0 | 0.000 | 3291.94 ms | 5599.46 ms | 5596.37 ms | `{"scheduled_refresh": 1, "shape_device_dtype_mismatch": 7}` |
| 128 | 2 | 6 | 0.750 | 1999.99 ms | 8719.61 ms | 10151.45 ms | `{"reuse": 6, "scheduled_refresh": 1, "shape_device_dtype_mismatch": 1}` |
| 256 | 1 | 7 | 0.875 | 1347.70 ms | 7007.15 ms | 10716.57 ms | `{"reuse": 7, "scheduled_refresh": 1}` |

## 读法

- `bucket=0` 是严格 shape cache。
- `bucket>0` 会把行数 padding 到 bucket 上界，请求和缓存都按 bucket shape 走，前台返回时再 slice 回真实行数。
- 这是 TPOT 优化实验开关，不是默认策略；质量仍需单独验证。
