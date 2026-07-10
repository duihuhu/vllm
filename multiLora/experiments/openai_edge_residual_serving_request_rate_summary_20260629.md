# OpenAI Edge-Residual Request-Rate Smoke

## Result

| item | value |
|---|---:|
| status | pass_but_slow |
| requests | 4/4 |
| request rate | 2.0 req/s |
| p95 TTFT | 7054.18 ms |
| p99 TTFT | 7057.71 ms |
| p95 TPOT | 1570.98 ms |
| throughput | 0.450 req/s |
| SLO attainment | 0.000 |
| provider trace rows | 24 |
| provider roundtrip sum | 7989.08 ms |
| Jetson compute sum | 13.14 ms |

## Interpretation

- The production OpenAI path now runs multiple requests, not just one smoke request.
- It is still far from the final performance target: p95 TTFT is seconds-level and SLO is 0.
- The gap is again explained by provider roundtrip, not Jetson compute. This directly supports grouped/fused provider and serving-level overlap as the next required optimization before 10/50/100 production proof.

## Boundary

This is a 1-adapter production request-rate smoke. It does not replace the 10/50/100 adapter Zipf/hot-cold proof; it calibrates the production residual path that must eventually replace placeholder/cost-injection rows.

## Artifacts

- `multiLora/experiments/openai_edge_residual_serving_request_rate_qwen3_0p6b_meow_r4_rate2_t4_20260629.json`
- `multiLora/experiments/openai_edge_residual_serving_request_rate_qwen3_0p6b_meow_r4_rate2_t4_20260629.provider_trace.jsonl`
- `multiLora/experiments/openai_edge_residual_serving_request_rate_summary_20260629.json`

