# Bucket Prewarm TPOT Experiment（2026-07-01）

## Prewarm v1

| bucket | real calls | reuse calls | reuse ratio | step p95 | reasons |
|---:|---:|---:|---:|---:|---|
| 128 | 3 | 13 | 0.812 | 5928.70 ms | `{"async_refresh_pending": 1, "cache_miss": 1, "reuse": 12, "shape_device_dtype_mismatch": 2}` |
| 256 | 2 | 14 | 0.875 | 3866.63 ms | `{"async_refresh_started": 1, "cache_miss": 1, "reuse": 13, "shape_device_dtype_mismatch": 1}` |

## Prewarm no-wait

| bucket | real calls | reuse calls | reuse ratio | step p95 | reasons |
|---:|---:|---:|---:|---:|---|
| 128 | 3 | 13 | 0.812 | 6273.55 ms | `{"async_refresh_pending": 1, "cache_miss": 1, "reuse": 12, "shape_device_dtype_mismatch": 2}` |
| 256 | 2 | 14 | 0.875 | 3565.43 ms | `{"async_refresh_started": 1, "cache_miss": 1, "reuse": 13, "shape_device_dtype_mismatch": 1}` |

## 结论

- bucket prewarm 能启动后台 bucket seed，但 controlled benchmark 里仍然会被前台 exact miss 拉高 p95。
- no-wait 避免无关 pending prewarm 阻塞后，bucket=256 从 3866.63 ms 小幅降到 3565.43 ms；bucket=128 没改善。
- 这说明仅靠 provider 内部 prewarm 不够；需要 scheduler 层提前知道未来 batch bucket，或多连接/并行 worker 预热，才能避免前台请求承担 seed 成本。
