# OpenAI QKV-Only Request-Rate Sweep

## Result

| rate | cloud p95 TTFT | qkv p95 TTFT | gap | ratio | cloud p95 TPOT | qkv p95 TPOT | cloud throughput | qkv throughput | qkv provider rows | qkv provider RTT sum | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 266.47 | 570.86 | 304.39 | 2.14x | 96.50 | 201.36 | 2.847 | 2.256 | 10 | 743.23 | -1.0 |
| 4 | 187.50 | 641.37 | 453.87 | 3.42x | 64.24 | 339.45 | 5.050 | 2.279 | 7 | 1046.21 | -1.0 |
| 8 | 285.86 | 1251.36 | 965.50 | 4.38x | 100.83 | 198.88 | 5.576 | 2.252 | 5 | 1220.11 | -1.0 |

## Interpretation

- QKV-only partial placement improves the production path versus full four-module remote, but it still falls behind all-cloud hot-cache at every tested request rate.
- The p95 ratio worsens from 2.14x at 2 req/s to 4.38x at 8 req/s, so request-rate pressure exposes missing overlap/grouping.
- The next system step should optimize provider roundtrip/overlap before scaling this production path to 10/50/100 adapters.

## Boundary

Single-adapter, 4 requests per rate. This is a production calibration for the partial-placement path, not the final large-catalog cloud-weakness proof.
