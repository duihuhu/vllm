# 真实 vLLM serving：10-adapter request-rate sweep（2026-06-29）

## 实验目的

这组实验专门验证最终目标中的 all-cloud 弱点场景：当 adapter 数量增加且云侧 LoRA cache 受限时，all-cloud 会因为动态 load/unload 拉高 tail latency；our 的目标是在 adapter 不常驻云端的前提下，逼近 hot-cache cloud，并超过 cache-limited cloud。

## 设置

| item | value |
|---|---|
| base model | Qwen3-0.6B |
| serving | 5090 vLLM OpenAI-compatible server, dynamic LoRA enabled |
| adapters | 10 logical Qwen3 animal LoRA adapters, Zipf alpha=1.1 |
| requests | 60 per case |
| request rates | 2 / 6 / 10 req/s |
| all-cloud hot-cache | cloud resident LoRAs=10 |
| all-cloud cache-limited | cloud cache slots=2, dynamic load/unload |
| ours edge-owned placeholder | cloud resident LoRAs=0, privacy exposure=0; not yet full hybrid residual |
| SLO used in this sweep | TTFT <= 200 ms and TPOT <= 30 ms |

## 结果表

| mode | req/s | completed | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | cache hit | load events | p95 load path | cloud LoRAs | cloud mem | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 2 | 60/60 | 37.79 ms | 44.60 ms | 4.94 ms | 2.24 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 2 | 60/60 | 371.29 ms | 383.85 ms | 5.52 ms | 2.24 req/s | 48.3% | 30.0% | 42 | 187.39 ms | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 2 | 60/60 | 33.95 ms | 41.21 ms | 4.30 ms | 2.24 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| all-cloud hot-cache | 6 | 60/60 | 46.91 ms | 50.74 ms | 5.64 ms | 6.68 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 6 | 60/60 | 376.37 ms | 379.17 ms | 5.99 ms | 6.66 req/s | 28.3% | 26.7% | 44 | 174.75 ms | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 6 | 60/60 | 43.14 ms | 44.57 ms | 4.58 ms | 6.68 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| all-cloud hot-cache | 10 | 60/60 | 46.34 ms | 50.03 ms | 6.28 ms | 11.06 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 10 | 60/60 | 375.30 ms | 378.29 ms | 5.08 ms | 11.04 req/s | 48.3% | 30.0% | 42 | 173.23 ms | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 10 | 60/60 | 44.58 ms | 49.01 ms | 5.78 ms | 11.07 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |

## 直接结论

1. `all-cloud hot-cache` 仍是 raw latency 上界：10 adapter 下 p95 TTFT 为 37.79 / 46.91 / 46.34 ms，SLO 均为 100%。
2. `all-cloud cache-limited` 暴露明显 tail：cloud cache slots=2 时，p95 TTFT 为 371.29 / 376.37 / 375.30 ms，SLO 只有 48.3% / 28.3% / 48.3%。
3. cache-limited 的 tail 主要来自 adapter load path：p95 load path 约 173-187 ms，load events 为 42-44 次，cache hit 只有 26.7%-30.0%。
4. `ours edge-owned placeholder` 的 cloud-side path 接近 hot-cache cloud：p95 TTFT 为 33.95 / 43.14 / 44.58 ms，SLO 均为 100%，cloud resident LoRAs=0，privacy exposure=0。
5. 这组结果支持“our 要超过的是 cache-limited all-cloud 弱点场景，而不是宣称无条件超过理想 hot-cache cloud”。

## 限制

`ours edge-owned placeholder` 还不是完整 hybrid LoRA residual path；它只证明 cloud-side base serving 和指标口径。下一步必须接入真实 edge-owned LoRA residual、Jetson cache/prefetch，并扩展到 50/100 adapters。

## 源文件

- `real_serving_hot_a10_r2_20260629.json`
- `real_serving_cache_limited_a10_slots2_r2_20260629.json`
- `real_serving_ours_placeholder_a10_r2_20260629.json`
- `real_serving_hot_a10_r6_20260629.json`
- `real_serving_cache_limited_a10_slots2_r6_20260629.json`
- `real_serving_ours_placeholder_a10_r6_20260629.json`
- `real_serving_hot_a10_r10_20260629.json`
- `real_serving_cache_limited_a10_slots2_r10_20260629.json`
- `real_serving_ours_placeholder_a10_r10_20260629.json`
