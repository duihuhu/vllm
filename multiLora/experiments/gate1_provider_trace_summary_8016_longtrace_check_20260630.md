# Gate 1 Provider Trace Summary（2026-06-30）

这份 summary 用于判断 fused/co-scheduled provider path 是否通过 Gate 1。Gate 1 的通过条件是 measured p95 residual < 40 ms，不能使用 edge-cost-scale projection。

## Result

| item | value |
|---|---:|
| trace | `multiLora/experiments/openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl` |
| calls | 16 |
| threshold | 40.00 ms |
| gate1 pass | false |
| mean residual | 334.01 ms |
| p50 residual | 231.07 ms |
| p95 residual | 966.58 ms |
| p99 residual | 985.53 ms |

## Payload

| item | bytes |
|---|---:|
| request payload | 244544 |
| response payload | 978493 |
| activation payload | 243776 |
| delta | 974912 |

## Status

Gate 1 is not passed; optimize fused/co-scheduled provider or serving overlap before Gate 4.
