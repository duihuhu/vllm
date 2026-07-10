# Paper-ready Full Metrics Table（2026-06-30）

## Scope

这张表补齐最终目标点名的指标列：TTFT、TPOT、throughput、SLO、p95/p99、cloud/edge memory、adapter load events、wire bytes、privacy。它是 `paper_ready_weak_scenario_evaluation_table_20260630.md` 的指标完整版。

| scope | mode | p95 wins | SLO | p95 TTFT | p99 TTFT | p95 TPOT | throughput | delta p95 vs limited | delta p95 vs hot | cloud mem | edge mem | cloud loads -> our loads | wire | privacy | evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Zipf | Zipf current long mean | 12/12 | 0/12 | 523.68 ms | 534.21 ms | 399.59 ms | 7.44 req/s | -49.88 ms | 450.12 ms | 6.45 GiB | 4.00 GiB | 20447 -> 14172 | 74.65 KiB | 0.00 | `cloud_weakness_suite_production_targeted_8016_long_mean_cloudslots8_edgeslots8_cloudload500_20260630.json` |
| Zipf | Zipf optimized 75% hidden | 12/12 | 0/12 | 431.31 ms | 441.84 ms | 307.22 ms | 7.44 req/s | -142.25 ms | 357.75 ms | 6.45 GiB | 4.00 GiB | 20447 -> 14172 | 74.65 KiB | 0.00 | `cloud_weakness_suite_long_p95_overlap0p25_cloudslots8_edgeslots8_cloudload500_20260630.json` |
| Zipf | Zipf optimized 90% hidden | 12/12 | 12/12 | 286.32 ms | 296.86 ms | 162.23 ms | 7.44 req/s | -287.24 ms | 212.76 ms | 6.45 GiB | 4.00 GiB | 20447 -> 14172 | 74.65 KiB | 0.00 | `cloud_weakness_suite_long_p95_overlap0p1_cloudslots8_edgeslots8_cloudload500_20260630.json` |
| Hot/cold | Hot/cold 75% hidden prefetch | beats limited | p95<=200 false | 288.19 ms | 295.60 ms | n/a | n/a | -192.55 ms | -461.73 ms | 2.00 GiB | 1.56 GiB | n/a | n/a | 0.00 | `hotcold_longtrace_optimized_20260630.md` |
| Hot/cold | Hot/cold 90% hidden prefetch | beats limited | p95<=200 true | 143.21 ms | 150.62 ms | n/a | n/a | -337.54 ms | -606.71 ms | 2.00 GiB | 1.56 GiB | n/a | n/a | 0.00 | `hotcold_longtrace_optimized_20260630.md` |
| Hot/cold | Hot/cold 90% hidden edge-limited | beats limited | p95<=200 true | 168.43 ms | 170.67 ms | n/a | n/a | -312.32 ms | -581.49 ms | 2.00 GiB | 0.12 GiB | n/a | n/a | 0.00 | `hotcold_longtrace_optimized_20260630.md` |

## Boundary

Zipf rows are simulator/projection with measured longtrace anchor. Hot/cold rows are summary-level residual shifts, so TPOT/throughput/wire/load are not recomputed. Memory columns use each artifact's estimated total cloud/edge residency accounting, not direct per-row `nvidia-smi` measurements.
