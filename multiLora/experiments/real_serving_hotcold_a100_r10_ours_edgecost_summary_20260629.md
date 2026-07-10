# 真实 vLLM serving：hot-cold 100-adapter ours edge-cost 对照（2026-06-29）

## 实验目的

上一组 `ours placeholder` 只测 cloud-side base serving，edge LoRA residual 成本为 0。本组在同一 hot/cold 100-adapter workload 上给 ours 注入 edge residual 成本：current measured=162.66 ms，optimized target=71.45 ms。成本来自已有 cloud-weakness proxy 与 grouped CUDA mixed replay evidence。

## 结果表

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | throughput | SLO | edge TTFT cost | cloud LoRAs | cloud mem | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 8.87 req/s | 51.2% | 0.00 ms | 100 | 3.562 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 8.78 req/s | 46.2% | 0.00 ms | 8 | 2.125 GiB | 1.0 |
| ours placeholder | 42.56 ms | 45.05 ms | 4.43 ms | 5.13 ms | 8.96 req/s | 100.0% | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| ours edge-cost current | 207.30 ms | 217.16 ms | 4.56 ms | 5.24 ms | 8.82 req/s | 75.0% | 162.66 ms | 0 | 2.000 GiB | 0.0 |
| ours edge-cost optimized | 118.64 ms | 124.82 ms | 5.14 ms | 5.95 ms | 8.88 req/s | 100.0% | 71.45 ms | 0 | 2.000 GiB | 0.0 |

## ours edge-cost 相对 all-cloud

| ours variant | baseline | p95 delta | p99 delta | SLO delta | cloud mem saved | privacy delta |
|---|---|---:|---:|---:|---:|---:|
| ours edge-cost current | all-cloud hot-cache | -542.62 ms | -640.29 ms | 23.8% | 1.562 GiB | -1.0 |
| ours edge-cost current | all-cloud cache-limited | -273.44 ms | -321.64 ms | 28.7% | 0.125 GiB | -1.0 |
| ours edge-cost optimized | all-cloud hot-cache | -631.28 ms | -732.62 ms | 48.8% | 1.562 GiB | -1.0 |
| ours edge-cost optimized | all-cloud cache-limited | -362.11 ms | -413.98 ms | 53.8% | 0.125 GiB | -1.0 |

## 直接结论

1. 注入 current measured edge cost 后，ours p95 TTFT 为 207.30 ms，p99 为 217.16 ms，仍显著低于 all-cloud hot-cache 的 749.92 ms 和 cache-limited 的 480.75 ms；SLO 为 75.0%。
2. 注入 optimized target edge cost 后，ours p95 TTFT 为 118.64 ms，p99 为 124.82 ms，SLO 为 100%。
3. 两个 edge-cost variants 都保持 cloud resident LoRAs=0、privacy exposure=0，说明即使把 edge residual 成本计入，hot/cold large-catalog 场景下 ours 仍有明显 tail/privacy/cloud-memory 优势。
4. 这比零成本 placeholder 更接近最终系统证据，但仍不是完整生产级 hybrid residual serving；下一步要把成本注入替换为真实在线 Jetson residual path。

## 源文件
- `real_serving_hotcold_hot_a100_r10_20260629.json`
- `real_serving_hotcold_cache_limited_a100_slots8_r10_20260629.json`
- `real_serving_hotcold_ours_placeholder_a100_r10_20260629.json`
- `real_serving_hotcold_ours_edgecost_current_a100_r10_20260629.json`
- `real_serving_hotcold_ours_edgecost_optimized_a100_r10_20260629.json`
