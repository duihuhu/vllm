# 真实 vLLM serving：50/100-adapter request-rate sweep（2026-06-29）

## 实验目的

这组实验继续推进 all-cloud 弱点验证：把 adapter catalog 从 10 扩大到 50/100，比较 all-cloud hot-cache、all-cloud cache-limited 和 ours edge-owned placeholder 在 request rate=6/10 req/s 下的 tail latency、SLO、throughput、云端 LoRA memory 和 privacy boundary。

## 设置

| item | value |
|---|---|
| base model | Qwen3-0.6B |
| serving | 5090 vLLM OpenAI-compatible server, dynamic LoRA enabled |
| adapters | 50/100 logical Qwen3 animal LoRA aliases, Zipf alpha=1.1 |
| requests | 80 per case |
| request rates | 6 / 10 req/s |
| all-cloud hot-cache | cloud resident LoRAs=adapter_count |
| all-cloud cache-limited | cloud cache slots=8, dynamic load/unload |
| ours edge-owned placeholder | cloud resident LoRAs=0, privacy exposure=0; not yet full hybrid residual |
| SLO used in this sweep | TTFT <= 200 ms and TPOT <= 30 ms |

## 结果表

| adapters | mode | req/s | completed | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | cache hit | load events | p95 load path | cloud LoRAs | cloud mem | privacy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | all-cloud hot-cache | 6 | 80/80 | 235.67 ms | 252.34 ms | 4.81 ms | 7.37 req/s | 88.8% | 100.0% | 0 | 0.00 ms | 50 | 2.781 GiB | 1.0 |
| 50 | all-cloud cache-limited | 6 | 80/80 | 384.37 ms | 547.84 ms | 23.01 ms | 7.42 req/s | 61.3% | 55.0% | 36 | 177.01 ms | 8 | 2.125 GiB | 1.0 |
| 50 | ours edge-owned placeholder | 6 | 80/80 | 43.12 ms | 46.71 ms | 4.52 ms | 7.49 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| 50 | all-cloud hot-cache | 10 | 80/80 | 233.44 ms | 308.68 ms | 11.84 ms | 12.26 req/s | 93.8% | 100.0% | 0 | 0.00 ms | 50 | 2.781 GiB | 1.0 |
| 50 | all-cloud cache-limited | 10 | 80/80 | 358.23 ms | 397.77 ms | 29.40 ms | 12.23 req/s | 63.7% | 56.2% | 35 | 174.74 ms | 8 | 2.125 GiB | 1.0 |
| 50 | ours edge-owned placeholder | 10 | 80/80 | 43.82 ms | 47.68 ms | 5.18 ms | 12.46 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| 100 | all-cloud hot-cache | 6 | 80/80 | 523.06 ms | 532.28 ms | 19.44 ms | 7.37 req/s | 50.0% | 100.0% | 0 | 0.00 ms | 100 | 3.562 GiB | 1.0 |
| 100 | all-cloud cache-limited | 6 | 80/80 | 275.13 ms | 417.65 ms | 16.06 ms | 7.42 req/s | 71.2% | 52.5% | 38 | 158.61 ms | 8 | 2.125 GiB | 1.0 |
| 100 | ours edge-owned placeholder | 6 | 80/80 | 40.00 ms | 45.54 ms | 4.30 ms | 7.49 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |
| 100 | all-cloud hot-cache | 10 | 80/80 | 541.51 ms | 665.12 ms | 52.10 ms | 12.12 req/s | 38.8% | 100.0% | 0 | 0.00 ms | 100 | 3.562 GiB | 1.0 |
| 100 | all-cloud cache-limited | 10 | 80/80 | 366.52 ms | 393.68 ms | 33.31 ms | 12.23 req/s | 60.0% | 52.5% | 38 | 121.81 ms | 8 | 2.125 GiB | 1.0 |
| 100 | ours edge-owned placeholder | 10 | 80/80 | 45.15 ms | 46.94 ms | 5.17 ms | 12.42 req/s | 100.0% | 100.0% | 0 | 0.00 ms | 0 | 2.000 GiB | 0.0 |

## ours 相对差值

| adapters | req/s | ours p95 vs hot-cache | ours p95 vs cache-limited | SLO vs hot-cache | SLO vs cache-limited | cloud mem saved vs hot | privacy delta vs hot |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 6 | -192.55 ms | -341.25 ms | 11.3% | 38.7% | 0.781 GiB | -1.0 |
| 50 | 10 | -189.62 ms | -314.41 ms | 6.2% | 36.3% | 0.781 GiB | -1.0 |
| 100 | 6 | -483.06 ms | -235.13 ms | 50.0% | 28.7% | 1.562 GiB | -1.0 |
| 100 | 10 | -496.36 ms | -321.37 ms | 61.3% | 40.0% | 1.562 GiB | -1.0 |

## 直接结论

1. adapter catalog 扩大后，all-cloud hot-cache 不再保持 10-adapter 时的 40 ms 级 p95：50 adapters 下 p95 TTFT 约 233-236 ms，100 adapters 下 p95 TTFT 约 523-542 ms。
2. cache-limited all-cloud 仍然暴露 adapter miss 和 tail：50 adapters 下 p95 TTFT 约 358-384 ms，100 adapters 下 p95 TTFT 约 275-367 ms；cache hit 约 52.5%-56.2%，load events 35-38 次。
3. ours edge-owned placeholder 的 cloud-side path 保持接近 40 ms 级 p95：50 adapters 下 p95 TTFT 43-44 ms，100 adapters 下 p95 TTFT 40-45 ms，SLO 均为 100%，cloud resident LoRAs=0，privacy exposure=0。
4. 在当前真实 vLLM dynamic LoRA setting 下，our-placeholder 不仅超过 cache-limited all-cloud，也超过 large-catalog hot-cache all-cloud 的 tail；但这仍是 placeholder，不能替代完整 hybrid residual 结论。

## 限制

- 这些 50/100 adapters 是逻辑 alias，底层复用三个已下载 animal LoRA 路径；它能压测 serving/cache/catalog 行为，但不是 distinct-adapter 质量实验。
- `ours edge-owned placeholder` 仍未执行真实 edge LoRA residual；下一步必须接入 Jetson edge-owned LoRA residual、edge cache/prefetch，再重复 50/100 sweep。
- all-cloud hot-cache 的 large-catalog tail 可能包含当前 vLLM dynamic LoRA 实现细节，需要后续用 distinct adapters 和不同 `max_loras`/batch setting 复核。

## 源文件

- `real_serving_hot_a50_r6_20260629.json`
- `real_serving_cache_limited_a50_slots8_r6_20260629.json`
- `real_serving_ours_placeholder_a50_r6_20260629.json`
- `real_serving_hot_a50_r10_20260629.json`
- `real_serving_cache_limited_a50_slots8_r10_20260629.json`
- `real_serving_ours_placeholder_a50_r10_20260629.json`
- `real_serving_hot_a100_r6_20260629.json`
- `real_serving_cache_limited_a100_slots8_r6_20260629.json`
- `real_serving_ours_placeholder_a100_r6_20260629.json`
- `real_serving_hot_a100_r10_20260629.json`
- `real_serving_cache_limited_a100_slots8_r10_20260629.json`
- `real_serving_ours_placeholder_a100_r10_20260629.json`
