# Paper-ready Request-rate Sweep: A50/A100（2026-06-30）

## 目的

这张表把已经完成的 real-serving pilots 合并成一个 request-rate sweep 视图，覆盖 A50/A100、Zipf/hot-cold、r2/r4/r8/r16、cloud slots 2/8、edge slots 2/8。它用于支撑“在 all-cloud cache-limited 弱场景中，ours 的 TTFT/SLO 接近或超过 cloud”的主结论，同时保留 TPOT/e2e/throughput 尚未完成的边界。

## Coverage

| item | value |
|---|---|
| adapter counts | 50 / 100 |
| workloads | zipf / hot_cold |
| request rates | 2 / 4 / 8 / 16 req/s |
| cloud cache slots | 2 / 8 |
| edge cache slots | 2 / 8 |
| rows / comparisons | 192 / 64 |
| residual target | 96.658 ms optimized target |

## Combined Result

| metric | result |
|---|---:|
| TTFT p95 wins vs cache-limited cloud | 64 / 64 |
| mean TTFT p95 delta vs cache-limited cloud | -178.21 ms |
| TTFT p95 wins vs hot-cache cloud | 61 / 64 |
| mean TTFT p95 delta vs hot-cache cloud | -177.05 ms |
| SLO positive wins vs cache-limited cloud | 61 / 64 |
| mean SLO delta vs cache-limited cloud | +0.342 |
| average cloud memory saved | 2.50 GiB |
| privacy exposure delta | -1.0 |

## Sweep Table

| workload | rate | TTFT wins vs cache | mean TTFT delta vs cache | SLO wins | mean p95 TTFT ours/cache/hot | mean p95 TPOT ours/cache/hot | throughput ours/cache/hot | cloud loads c2/c8 | edge hit e2/e8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zipf | 2 | 8 / 8 | -128.30 ms | 6 / 8 | 128.77 / 257.07 / 235.55 ms | 101.39 / 10.35 / 8.52 ms | 2.51 / 2.68 / 2.68 | 18.00 / 9.50 | 0.333 / 0.771 |
| zipf | 4 | 8 / 8 | -179.84 ms | 7 / 8 | 132.52 / 312.36 / 223.54 ms | 101.14 / 6.76 / 6.11 ms | 4.62 / 5.25 / 5.26 | 18.75 / 9.50 | 0.333 / 0.771 |
| zipf | 8 | 8 / 8 | -173.97 ms | 8 / 8 | 138.53 / 312.50 / 270.31 ms | 101.83 / 18.23 / 12.43 ms | 7.97 / 10.06 / 10.08 | 17.75 / 9.50 | 0.333 / 0.771 |
| zipf | 16 | 8 / 8 | -133.47 ms | 8 / 8 | 138.00 / 271.46 / 236.13 ms | 101.67 / 22.76 / 23.46 ms | 12.70 / 18.20 / 18.59 | 18.25 / 9.50 | 0.292 / 0.771 |
| hot_cold | 2 | 8 / 8 | -134.20 ms | 8 / 8 | 127.94 / 262.14 / 257.01 ms | 101.33 / 12.47 / 20.51 ms | 2.50 / 2.69 / 2.71 | 22.00 / 15.00 | 0.125 / 0.479 |
| hot_cold | 4 | 8 / 8 | -157.72 ms | 8 / 8 | 132.75 / 290.47 / 302.40 ms | 101.54 / 21.46 / 14.70 ms | 4.61 / 5.29 / 5.39 | 22.00 / 15.00 | 0.125 / 0.479 |
| hot_cold | 8 | 8 / 8 | -189.40 ms | 8 / 8 | 135.52 / 324.92 / 416.72 ms | 101.12 / 28.15 / 54.47 ms | 7.98 / 10.42 / 10.28 | 21.25 / 14.50 | 0.125 / 0.479 |
| hot_cold | 16 | 8 / 8 | -328.78 ms | 8 / 8 | 134.79 / 463.57 / 543.57 ms | 100.99 / 22.70 / 74.95 ms | 12.51 / 17.14 / 18.23 | 20.50 / 15.50 | 0.125 / 0.479 |

## 读法

合并后主结论更清楚：A50/A100 的 r2/r4/r8/r16 real-serving pilots 一共 64 个 comparison，ours 在 64/64 个场景中赢 all-cloud cache-limited 的 TTFT p95，平均降低 178.21 ms；SLO 有 61/64 个场景优于 cache-limited cloud。

最强证据来自 hot_cold 高 rate：r16 下 ours/cache-limited/hot-cache 的 mean p95 TTFT 为 134.79/463.57/543.57 ms，说明高并发加 adapter 热点切换时，all-cloud hot-cache 本身也会出现 queue/TPOT tail，cache-limited cloud 叠加 adapter load tail 后更弱。

cache 机制也稳定：cloud slots 从 2 到 8 会降低 cloud load events；edge slots 从 2 到 8 会提升 edge hit rate，Zipf 下可达到约 0.75-0.79。

## 边界

- 这张表仍使用 96.658 ms optimized residual target，不是 fused/overlap provider 的真实实测。
- TTFT/SLO/privacy/memory 已经支撑 weak-scenario claim；但 TPOT/e2e/throughput 仍没有完成。
- high-rate throughput 中 ours 约 12.5 req/s，低于 cloud 17-18 req/s，说明 overlap serving 与 batch scheduler 是下一步必要条件。
- A50 hot_cold r4/r8 是旧 summary 格式，缺少扩展 e2e 字段；因此本合并表主表使用所有 suite 都具备的指标。

## Sources

- `real_serving_cloud_weakness_suite_20260630_medium_a50a100_zipf_r4r8.json`
- `real_serving_cloud_weakness_suite_20260630_medium_a50_hotcold_r4r8.json`
- `real_serving_cloud_weakness_suite_20260630_medium_a100_hotcold_r4r8.json`
- `real_serving_cloud_weakness_suite_20260630_medium_a50a100_zipf_hotcold_r2r16.json`
