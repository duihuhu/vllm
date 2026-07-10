# Gate 1 Provider Trace Summary（2026-06-30）

这份 summary 用于判断 fused/co-scheduled provider path 是否通过 Gate 1。Gate 1 的通过条件是 measured p95 residual < 40 ms，不能使用 edge-cost-scale projection。

## Result

| item | value |
|---|---:|
| trace | `multiLora/experiments/gate1_fused_trace_replay_grouped_b8_check_20260630.jsonl` |
| calls | 200 |
| threshold | 40.00 ms |
| gate1 pass | false |
| mean residual | 71.45 ms |
| p50 residual | 63.11 ms |
| p95 residual | 115.92 ms |
| p99 residual | 254.21 ms |

## Payload

| item | bytes |
|---|---:|
| request payload | 42616000 |
| response payload | 42616000 |
| activation payload | 42616000 |
| delta | 42616000 |

## Status

Gate 1 is not passed; optimize fused/co-scheduled provider or serving overlap before Gate 4.
