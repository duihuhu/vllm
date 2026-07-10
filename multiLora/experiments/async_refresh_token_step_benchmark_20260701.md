# Async-refresh Token-step Benchmark（2026-07-01）

## 目的

验证 scheduled refresh 如果放到后台执行，前台 token path 只消费 cached residual，TPOT p95 是否能避开真实 Jetson provider RTT。

## 配置

| item | value |
|---|---|
| host | 100.119.106.3 |
| port | 9210 |
| steps | 64 |
| rows | 1 |
| in_features | 1024 |
| out_features | 4096 |
| rank | 24 |
| block_size | 1 |
| wire_dtype | int8 |
| codec_backend | torch_cuda |
| token_compute_ms | 8.0 |

## 结果

| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.19 ms | 8.23 ms | 16 | 8 | 8 | 8 | 60.52 ms | 59.01 ms | 7.00 |
| 8 | 8.19 ms | 8.21 ms | 8 | 8 | 8 | 0 | 59.86 ms | 58.57 ms | 7.00 |
| 16 | 8.18 ms | 8.21 ms | 4 | 4 | 4 | 0 | 59.55 ms | 58.20 ms | 14.00 |

## 读法

- `visible p95` 是前台 token path 看到的 TPOT proxy。
- `refresh p95` / `provider RTT p95` 是后台真实 Jetson refresh 成本。
- 如果 `skipped pending` 很高，说明 scheduled refresh 间隔小于后台 RTT，需要更大 N、batch scheduler，或减少 RTT。

