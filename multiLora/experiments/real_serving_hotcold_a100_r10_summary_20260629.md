# 真实 vLLM serving：hot-cold 100-adapter 切换实验（2026-06-29）

## 实验目的

这组实验补齐目标中的 hot/cold adapter 请求分布：100 个逻辑 adapters，10% 为当前 hot set，85% 请求打到 hot set，每 20 个请求切换一次 hot set，request rate=10 req/s。

## 结果表

| mode | completed | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | throughput | SLO | cache hit | load events | p95 load path | cloud LoRAs | cloud mem | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 80/80 | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 8.87 req/s | 51.2% | 100.0% | 0 | 0.00 ms | 100 | 3.562 GiB | 1.0 |
| all-cloud cache-limited | 80/80 | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 8.78 req/s | 46.2% | 47.5% | 42 | 9.82 ms | 8 | 2.125 GiB | 1.0 |
| ours edge-owned placeholder | 80/80 | 42.56 ms | 45.05 ms | 4.43 ms | 5.13 ms | 8.96 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |

## ours 相对差值

| baseline | p95 TTFT delta | p99 TTFT delta | SLO delta | cloud memory saved | privacy delta |
|---|---:|---:|---:|---:|---:|
| all-cloud hot-cache | -707.36 ms | -812.39 ms | 48.8% | 1.562 GiB | -1.0 |
| all-cloud cache-limited | -438.19 ms | -493.75 ms | 53.8% | 0.125 GiB | -1.0 |

## 直接结论

1. hot/cold 切换对 large-catalog all-cloud 非常不友好：hot-cache cloud p95 TTFT 达到 749.92 ms，p99 达到 857.45 ms，SLO 只有 51.2%。
2. cache-limited cloud 在 hot/cold 下同样有明显 tail：p95 TTFT 480.75 ms，p99 538.80 ms，SLO 46.3%，cache hit 47.5%。
3. ours edge-owned placeholder 保持 42.56 ms p95 TTFT、45.05 ms p99 TTFT、100% SLO，cloud resident LoRAs=0，privacy exposure=0。
4. 这组结果强化了最终目标中的 hot/cold 弱点场景，但仍需替换为真实 Jetson edge LoRA residual path 后才能形成最终系统 claim。

## 源文件

- `real_serving_hotcold_hot_a100_r10_20260629.json`
- `real_serving_hotcold_cache_limited_a100_slots8_r10_20260629.json`
- `real_serving_hotcold_ours_placeholder_a100_r10_20260629.json`
