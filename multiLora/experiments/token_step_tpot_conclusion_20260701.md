# Token-step TPOT Conclusion（2026-07-01）

## 目的

把 provider-side stale residual 从 OpenAI serving smoke 进一步推进到可控 token-step benchmark：每一步都调用真实 `EdgeLoRAResidualProvider`，直接观察 N 对真实 Jetson RPC、reuse ratio 和 TPOT proxy 的影响。

## 结果

| source | N | steps | real calls | reuse calls | reuse ratio | step mean | step p50 | step p95 | reuse p95 | provider RTT p95 | compute mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N1-8 | 1 | 32 | 32 | 0 | 0.000 | 178.56 ms | 59.32 ms | 59.86 ms | 0.00 ms | 58.18 ms | 0.45 ms |
| N1-8 | 2 | 32 | 16 | 16 | 0.500 | 31.52 ms | 29.53 ms | 59.56 ms | 0.25 ms | 58.17 ms | 0.47 ms |
| N1-8 | 4 | 32 | 8 | 24 | 0.750 | 16.75 ms | 0.21 ms | 59.52 ms | 0.25 ms | 58.09 ms | 0.47 ms |
| N1-8 | 8 | 32 | 4 | 28 | 0.875 | 9.32 ms | 0.15 ms | 59.26 ms | 0.23 ms | 58.02 ms | 0.44 ms |
| highN | 8 | 64 | 8 | 56 | 0.875 | 67.70 ms | 0.15 ms | 59.19 ms | 0.21 ms | 59.19 ms | 0.47 ms |
| highN | 16 | 64 | 4 | 60 | 0.938 | 4.74 ms | 0.15 ms | 50.36 ms | 0.20 ms | 58.15 ms | 0.47 ms |
| highN | 32 | 64 | 2 | 62 | 0.969 | 2.88 ms | 0.14 ms | 0.20 ms | 0.17 ms | 57.80 ms | 0.45 ms |

## 结论

- every-N 已经真实降低 provider RPC 次数：N=4 是 8 次真实 RPC + 24 次 reuse，N=8 是 4 次真实 RPC + 28 次 reuse。
- mean token-step latency 明显下降：N=1 为 178.56 ms，N=4 为 16.75 ms，N=8 为 9.32 ms。
- 但 N<=16 的 step p95 仍接近 58-60 ms，因为 p95 仍采样到 scheduled refresh step。
- N=32 把 refresh ratio 降到 3.125%，step p95 才降到 0.20 ms；但 N=32 的 residual 过旧风险更高，必须经过质量实验，不能直接作为默认。
- 因此下一步 TPOT p95 的主要方向不是继续盲目增大 N，而是 `N=4/8 + serving overlap / async refresh / batch scheduler`，把 refresh step 从用户可见 token path 里藏掉。

## Artifacts

- `provider_side_token_step_stale_curve_20260701.md/json`
- `provider_side_token_step_stale_curve_highN_20260701.md/json`
- `provider_side_token_step_stale_curve_20260701_N*.provider_trace.jsonl`
- `provider_side_token_step_stale_curve_highN_20260701_N*.provider_trace.jsonl`
