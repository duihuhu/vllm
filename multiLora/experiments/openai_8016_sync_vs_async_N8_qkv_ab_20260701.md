# OpenAI 8016 Sync vs Async N=8 QKV A/B（2026-07-01）

## 配置

| item | value |
|---|---|
| server | 5090 localhost:8016 GPU3 |
| edge_worker | Jetson 100.119.106.3:9210 |
| policy | layer0 qkv_proj only, INT8 wire, torch_cuda codec |
| stale_N | 8 |
| requests | 16 |
| request_rate | 2 |
| max_tokens | 8 |
| base_model | Qwen/Qwen3-0.6B |
| adapter | Jackmin108/Qwen3-0.6B-Meow-LoRA |

## Serving A/B

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | SLO | throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync_N8 | 16/16 | 144.31 ms | 330.76 ms | 6.61 ms | 10.95 ms | 189.81 ms | 431.43 ms | 0.6875 | 2.65 req/s |
| async_N8 | 16/16 | 100.96 ms | 289.80 ms | 3.63 ms | 5.09 ms | 126.39 ms | 323.01 ms | 0.8125 | 2.65 req/s |

## Provider Trace A/B

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync_N8 | 12 | 5 | 7 | 0 | 0 | 0 | 277.49 ms | 0.00 ms |
| async_N8 | 13 | 3 | 9 | 1 | 1 | 0 | 277.66 ms | 231.65 ms |

## 差异

- p95 TPOT: sync 10.95 ms -> async 5.09 ms，下降 5.86 ms（53.5%）。
- mean TPOT: sync 6.61 ms -> async 3.63 ms。
- p95 e2e: sync 431.43 ms -> async 323.01 ms。
- SLO: sync 0.6875 -> async 0.8125。

## 结论

- 在同一 serving 配置下，async N=8 把一次 scheduled refresh 从前台 RPC 变成后台 refresh，trace 中 `async_started=1`、`background_completed=1`、`async_pending=0`。
- p95 TPOT 从 10.95 ms 降到 5.09 ms，说明 async refresh 对 serving-visible TPOT tail 有直接收益。
- 仍需补质量实验；当前 A/B 只证明性能路径。
