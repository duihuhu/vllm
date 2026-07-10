# Provider-side Stale Residual Smoke（2026-07-01）

## 目的

验证 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` 是否真的在 OpenAI serving + Jetson provider 路径中跳过 socket RPC，而不是只在 benchmark 中做 latency-side 模拟。

## 配置

| item | value |
|---|---|
| server | 5090 `localhost:8016` |
| edge worker | Jetson `100.119.106.3:9210` |
| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |
| requests | 8 |
| request rate | 2 req/s |
| max tokens | 8 |

## 结果

| N | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | trace rows | real provider calls | stale reuse calls | reuse ratio | provider RTT p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8/8 | 9249.13 ms | 905.02 ms | 9768.46 ms | 0.82 req/s | 0.00 | 4 | 4 | 0 | 0.000 | 4753.25 ms |
| 4 | 8/8 | 1150.50 ms | 7.07 ms | 1173.48 ms | 2.21 req/s | 0.38 | 8 | 3 | 5 | 0.625 | 1127.47 ms |

## 直接结论

- N=4 相比 N=1，p95 TPOT 从 905.02 ms 降到 7.07 ms。
- N=4 trace 中出现 5 条 `stale_residual_reused=true`，reuse ratio=0.625。
- N=1 trace 没有 stale reuse，provider RTT p95 为 4753.25 ms，说明真实 provider tail 会严重放大 TPOT/e2e。
- 这证明 provider-side stale residual 开关已进入真实 serving 路径。

## 边界

- 当前 qkv-only graph-safe path 的 provider-call 粒度不等于严格的 request-token 粒度；N=1 只有 4 条 provider trace，N=4 有 8 条 trace。
- 因此这次结果是 provider-side serving smoke，不是最终 token-path TPOT quality proof。
- 下一步需要做 request/token-aware trace，或在更可控的 decode-loop benchmark 中强制每 token 触发 provider，再跑 N=1/2/4/8 曲线。

## Artifacts

- `openai_8016_staleN1_qkv_smoke_r2_t8_req8_20260630.json`
- `openai_8016_staleN4_qkv_smoke_r2_t8_req8_20260630.json`
- `openai_edge_8016_staleN1_qkv_trace_20260630.jsonl`
- `openai_edge_8016_staleN4_qkv_trace_20260630.jsonl`
- `provider_side_stale_residual_smoke_20260701.json`
