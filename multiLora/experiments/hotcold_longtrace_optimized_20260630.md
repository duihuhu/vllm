# Hot/Cold Longtrace Optimized Proof（2026-06-30）

## 目的

这张表把保守的 8016 longtrace p95 RTT anchor 接到真实 A100 hot/cold 100-adapter artifact 上，并模拟隐藏 75%/90% remote RTT 后的 optimized scheduler 目标。

## Baselines

| mode | p95 TTFT | p99 TTFT | SLO | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 0.512 | 100 | 3.56 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 0.463 | 8 | 2.12 GiB | 1.0 |

## Optimized Rows

| mode | residual | p95 TTFT | p99 TTFT | vs limited p95 | vs hot p95 | beats limited | SLO proxy | edge LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours hot/cold long-p95 75% hidden prefetch | 241.65 ms | 288.19 ms | 295.60 ms | -192.55 ms | -461.73 ms | true | false | 100 | 0.0 |
| ours hot/cold long-p95 75% hidden edge limited | 241.65 ms | 313.42 ms | 315.66 ms | -167.33 ms | -436.50 ms | true | false | 8 | 0.0 |
| ours hot/cold long-p95 90% hidden prefetch | 96.66 ms | 143.21 ms | 150.62 ms | -337.54 ms | -606.71 ms | true | true | 100 | 0.0 |
| ours hot/cold long-p95 90% hidden edge limited | 96.66 ms | 168.43 ms | 170.67 ms | -312.32 ms | -581.49 ms | true | true | 8 | 0.0 |

## 结论

- 75% hidden long-p95 RTT 下，prefetch 和 edge-cache-limited 都低于 cache-limited cloud p95，但 p95 仍高于 200 ms。
- 90% hidden long-p95 RTT 下，prefetch p95 TTFT 为 143.21 ms，可通过 p95<=200 的 SLO proxy；edge-cache-limited p95 TTFT 为 168.43 ms，二者都可通过 p95<=200 的 SLO proxy。
- 这个结果与 Zipf optimized grid 一致：fused/overlap 解决 provider RTT，edge cache/prefetch 解决本地 adapter load tail。

## Boundary

Measured-cost projection over an existing hot/cold artifact. Exact per-request SLO cannot be recomputed from summary-only inputs.
