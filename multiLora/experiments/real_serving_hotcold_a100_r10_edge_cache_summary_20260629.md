# 真实 vLLM serving：hot-cold 100-adapter edge cache/prefetch 对照（2026-06-29）

## 实验目的

这组实验把 ours 从 edge-cost 继续推进到显式 edge adapter cache/prefetch：prefetch-all 表示用户本地 100 个 adapters 常驻 Jetson；edge-cache-limited 表示 Jetson 只能缓存 8 个 adapters，miss 时注入 128MB adapter p95 load 32.27 ms。

## 结果表

| mode | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cache hit | cloud loads | edge loads | cloud LoRAs | edge LoRAs | cloud mem | edge mem | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 51.2% | 100.0% | 0 | 0 | 100 | 0 | 3.562 GiB | 0.000 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 46.2% | 47.5% | 42 | 0 | 8 | 0 | 2.125 GiB | 0.000 GiB | 1.0 |
| ours edge prefetch-all | 118.00 ms | 125.41 ms | 4.55 ms | 100.0% | 100.0% | 0 | 0 | 0 | 100 | 2.000 GiB | 1.562 GiB | 0.0 |
| ours edge cache-limited | 143.22 ms | 145.46 ms | 4.32 ms | 100.0% | 46.2% | 0 | 43 | 0 | 8 | 2.000 GiB | 0.125 GiB | 0.0 |

## ours edge cache 相对 all-cloud

| ours variant | baseline | p95 delta | p99 delta | SLO delta | cloud mem saved | privacy delta |
|---|---|---:|---:|---:|---:|---:|
| ours edge prefetch-all | all-cloud hot-cache | -631.92 ms | -732.04 ms | 48.8% | 1.562 GiB | -1.0 |
| ours edge prefetch-all | all-cloud cache-limited | -362.75 ms | -413.39 ms | 53.8% | 0.125 GiB | -1.0 |
| ours edge cache-limited | all-cloud hot-cache | -606.70 ms | -711.99 ms | 48.8% | 1.562 GiB | -1.0 |
| ours edge cache-limited | all-cloud cache-limited | -337.53 ms | -393.34 ms | 53.8% | 0.125 GiB | -1.0 |

## 直接结论

1. edge prefetch-all 下，ours p95 TTFT 为 118.00 ms，SLO 100%，cloud resident LoRAs=0，edge resident LoRAs=100。
2. edge cache-limited 下，edge hit rate 为 46.25%，触发 43 次 edge load；计入 32.27 ms edge load p95 后，p95 TTFT 为 143.22 ms，SLO 仍为 100%。
3. 两个 edge-cache variants 都明显低于 all-cloud hot-cache/cached-limited 的 hot/cold tail，并把 adapter memory 从 cloud 转移到 edge，privacy exposure=0。
4. 这仍是 measured-cost simulation，不是完整在线 Jetson residual serving，但已经覆盖目标中的 edge cache/prefetch 维度。

## 源文件
- `real_serving_hotcold_hot_a100_r10_20260629.json`
- `real_serving_hotcold_cache_limited_a100_slots8_r10_20260629.json`
- `real_serving_hotcold_ours_edgecache_prefetch_a100_r10_20260629.json`
- `real_serving_hotcold_ours_edgecache_limited_a100_slots8_r10_20260629.json`
