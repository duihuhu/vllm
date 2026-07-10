# Gate 1 Provider Trace Summary（2026-06-30）

这份 summary 用于判断 fused/co-scheduled provider path 是否通过 Gate 1。Gate 1 的通过条件是 measured p95 residual < 40 ms，不能使用 edge-cost-scale projection。

## Result

| item | value |
|---|---:|
| trace | `multiLora/experiments/fused_overlap_provider_trace_qkv_smoke_b1_20260630.jsonl` |
| calls | 4 |
| threshold | 40.00 ms |
| gate1 pass | false |
| mean residual | 57.54 ms |
| p50 residual | 57.48 ms |
| p95 residual | 57.71 ms |
| p99 residual | 57.74 ms |

## Payload

| item | bytes |
|---|---:|
| request payload | 4240 |
| response payload | 16528 |
| activation payload | 4240 |
| delta | 16528 |

## Status

Gate 1 is not passed; optimize fused/co-scheduled provider or serving overlap before Gate 4.
