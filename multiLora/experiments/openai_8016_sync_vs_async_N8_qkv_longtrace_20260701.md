# OpenAI 8016 Sync vs Async N=8 QKV Long Trace（2026-07-01）

## 配置

| item | value |
|---|---|
| server | 5090 localhost:8016 GPU3 |
| edge_worker | Jetson 100.119.106.3:9210 |
| policy | layer0 qkv_proj only, INT8 wire, torch_cuda codec |
| stale_N | 8 |
| requests | 64 |
| request_rate | 2 |
| max_tokens | 8 |

## Rate=2 长 trace A/B

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | mean e2e | p95 e2e | SLO | throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync_N8_rate2 | 64/64 | 68.27 ms | 260.54 ms | 4.26 ms | 8.33 ms | 20.26 ms | 97.91 ms | 310.35 ms | 0.8906 | 2.35 req/s |
| async_N8_rate2 | 64/64 | 51.24 ms | 190.31 ms | 3.87 ms | 6.61 ms | 7.20 ms | 78.12 ms | 235.81 ms | 0.9531 | 2.35 req/s |

## Rate=2 provider trace

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync_N8_rate2 | 48 | 9 | 39 | 0 | 0 | 0 | 266.14 ms | 0.00 ms |
| async_N8_rate2 | 53 | 4 | 44 | 5 | 5 | 0 | 272.19 ms | 231.64 ms |

## Rate=4 过载边界

| metric | value |
|---|---:|
| completed | 64/64 |
| p95 TTFT | 13936.56 ms |
| p95 TPOT | 2538.33 ms |
| p95 e2e | 22243.44 ms |
| throughput | 2.81 req/s |
| trace rows | 8 |
| foreground real RPC | 8 |
| foreground reuse | 0 |
| async started | 0 |
| shape mismatch | 7 |
| foreground RTT p95 | 5590.08 ms |

## 结论

- Rate=2 长 trace下，async N=8 的 p95 TPOT 从 sync 的 8.33 ms 降到 6.61 ms，下降 20.6%；SLO 从 0.8906 提升到 0.9531。
- async N=8 在 64 请求下启动/完成 5 次后台 refresh，async pending=0，说明 N=8 对当前 2 req/s workload 是稳定点。
- Rate=4 不是 async 失效，而是 batch shape 连续变大导致每次都是新 cache key：foreground reuse=0，shape mismatch=7，provider RTT p95 到 5590 ms。这说明下一步需要 batch-shape-aware cache 或 grouped scheduler，不能只靠 every-N cache。
