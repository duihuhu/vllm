# Cloud Weakness vs Ours Suite Summary (20260629)

## Scope

This suite is the repeatable proxy entry point for proving whether edge-owned LoRA can approach hot-cache all-cloud and beat cache-limited all-cloud under multi-adapter pressure.

| dimension | value |
|---|---|
| adapter counts | [10, 50, 100] |
| arrival rates | [2.0, 4.0, 8.0, 16.0] req/s |
| cloud cache slots | 8 |
| edge cache slots | 128 |
| requests/scenario | 5000 |

## Results

| case | p95 delta vs cache-limited cloud | p95 wins | SLO wins | p95 delta vs hot cloud | cloud memory saved | privacy delta |
|---|---:|---:|---:|---:|---:|---:|
| current_measured_cloudw4_cloudload100 | 62.66 ms | 0/12 | 0/12 | 162.66 ms | 4.00 GiB | -1.0 |
| current_measured_cloudw4_cloudload500 | -337.34 ms | 12/12 | 7/12 | 162.66 ms | 4.00 GiB | -1.0 |
| current_measured_cloudw4_measured_load | -5753.70 ms | 12/12 | 7/12 | 162.66 ms | 4.00 GiB | -1.0 |
| optimized_target_cloudw4_cloudload100 | -28.55 ms | 12/12 | 3/12 | 71.45 ms | 4.00 GiB | -1.0 |
| optimized_target_cloudw4_cloudload500 | -428.55 ms | 12/12 | 12/12 | 71.45 ms | 4.00 GiB | -1.0 |
| optimized_target_cloudw4_measured_load | -5844.91 ms | 12/12 | 12/12 | 71.45 ms | 4.00 GiB | -1.0 |
| provider_gap_grouped_mean_cloudw4_cloudload100 | 114.35 ms | 0/12 | 0/12 | 214.35 ms | 4.00 GiB | -1.0 |
| provider_gap_grouped_mean_cloudw4_cloudload500 | -285.65 ms | 12/12 | 0/12 | 214.35 ms | 4.00 GiB | -1.0 |
| provider_gap_grouped_p95_cloudw4_cloudload100 | 247.69 ms | 0/12 | 0/12 | 347.69 ms | 4.00 GiB | -1.0 |
| provider_gap_grouped_p95_cloudw4_cloudload500 | -152.31 ms | 12/12 | 0/12 | 347.69 ms | 4.00 GiB | -1.0 |

## Reading

- Negative p95 delta means ours is faster than cache-limited all-cloud.
- Hot-cache all-cloud remains the raw latency upper bound; positive delta against it is expected until remote LoRA RTT is fully hidden or overlapped.
- Current measured cases indicate what the existing prototype can claim. Optimized target cases indicate the next implementation target after fused codec, persistent workers, grouped encode, and request-rate serving are implemented.
- Provider-gap grouped cases use the real edge request-rate gap analysis as a more conservative grouped/fused target anchor.
