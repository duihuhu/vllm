# Full Cloud Baselines vs High-KV Proxy（2026-07-02）

## Goal

补齐完整云端性能对比：同一 Qwen3-0.6B workload 下，对比 all-cloud hot-cache、all-cloud cache-limited，以及把云侧 LoRA 显存转成 KV/admission 后的 high-KV proxy。

## Compared Modes

| mode | server | cloud LoRA policy | cloud LoRA memory | KV/admission policy | meaning |
|---|---|---|---:|---|---|
| all-cloud hot-cache low-KV | 8018 | 10 logical LoRA 全部常驻 | 5.00 GiB | `max_model_len=512`, `gpu_memory_utilization=0.35` | 完整云端、理想 hot-cache，但 adapter 占云侧显存 |
| all-cloud cache-limited low-KV | 8018 | cloud slots=2, LRU load/evict | 1.00 GiB | 同 8018 low-KV | 完整云端、cache 受限 baseline |
| high-KV base proxy | 8017 | 云侧不常驻 LoRA | 0.00 GiB | `max_model_len=2048`, `gpu_memory_utilization=0.70`, `max_num_seqs=256`, `max_num_batched_tokens=8192` | ours 的 cloud-side memory benefit proxy |

## Results

| rate | mode | completed | cloud mem | adapter mem | resident LoRA | load events | hit rate | p95 load | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | all-cloud hot-cache low-KV | 64/64 | 11.45 GiB | 5.00 GiB | 10 | 0 | 1.00 | 0.00 ms | 69.31 ms | 8.53 ms | 1140.69 ms | 24.45 req/s | 1.00 | 24.45 req/s |
| 32 | all-cloud cache-limited low-KV | 64/64 | 7.45 GiB | 1.00 GiB | 2 | 30 | 0.53 | 170.54 ms | 361.81 ms | 7.01 ms | 931.98 ms | 25.57 req/s | 1.00 | 25.57 req/s |
| 32 | high-KV base proxy | 64/64 | 6.45 GiB | 0.00 GiB | 0 | 0 | 0.00 | 0.00 ms | 65.13 ms | 4.84 ms | 643.33 ms | 28.60 req/s | 1.00 | 28.60 req/s |
| 64 | all-cloud hot-cache low-KV | 128/128 | 11.45 GiB | 5.00 GiB | 10 | 0 | 1.00 | 0.00 ms | 159.79 ms | 9.85 ms | 1256.92 ms | 43.30 req/s | 1.00 | 43.30 req/s |
| 64 | all-cloud cache-limited low-KV | 128/128 | 7.45 GiB | 1.00 GiB | 2 | 74 | 0.42 | 127.00 ms | 247.34 ms | 5.97 ms | 825.77 ms | 46.08 req/s | 1.00 | 46.08 req/s |
| 64 | high-KV base proxy | 128/128 | 6.45 GiB | 0.00 GiB | 0 | 0 | 0.00 | 0.00 ms | 180.35 ms | 9.43 ms | 1202.50 ms | 44.73 req/s | 1.00 | 44.73 req/s |
| 96 | all-cloud hot-cache low-KV | 192/192 | 11.45 GiB | 5.00 GiB | 10 | 0 | 1.00 | 0.00 ms | 634.22 ms | 13.52 ms | 1808.32 ms | 56.78 req/s | 0.68 | 38.74 req/s |
| 96 | all-cloud cache-limited low-KV | 192/192 | 7.45 GiB | 1.00 GiB | 2 | 131 | 0.32 | 171.04 ms | 361.08 ms | 6.49 ms | 891.97 ms | 65.66 req/s | 1.00 | 65.66 req/s |
| 96 | high-KV base proxy | 192/192 | 6.45 GiB | 0.00 GiB | 0 | 0 | 0.00 | 0.00 ms | 426.51 ms | 12.68 ms | 1602.07 ms | 58.87 req/s | 1.00 | 58.87 req/s |

## Deltas

| rate | comparison | throughput delta | throughput delta | SLO-goodput delta | SLO-goodput delta | p95 TTFT delta | p95 TPOT delta | p95 e2e delta | cloud mem delta | adapter mem delta |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | high-KV proxy vs all-cloud hot-cache low-KV | 4.15 req/s | 16.98% | 4.15 req/s | 16.98% | -4.18 ms | -3.69 ms | -497.36 ms | -5.00 GiB | -5.00 GiB |
| 32 | high-KV proxy vs all-cloud cache-limited low-KV | 3.03 req/s | 11.83% | 3.03 req/s | 11.83% | -296.68 ms | -2.17 ms | -288.64 ms | -1.00 GiB | -1.00 GiB |
| 64 | high-KV proxy vs all-cloud hot-cache low-KV | 1.43 req/s | 3.31% | 1.43 req/s | 3.31% | 20.56 ms | -0.42 ms | -54.41 ms | -5.00 GiB | -5.00 GiB |
| 64 | high-KV proxy vs all-cloud cache-limited low-KV | -1.35 req/s | -2.94% | -1.35 req/s | -2.94% | -66.99 ms | 3.46 ms | 376.73 ms | -1.00 GiB | -1.00 GiB |
| 96 | high-KV proxy vs all-cloud hot-cache low-KV | 2.10 req/s | 3.69% | 20.13 req/s | 51.97% | -207.71 ms | -0.84 ms | -206.25 ms | -5.00 GiB | -5.00 GiB |
| 96 | high-KV proxy vs all-cloud cache-limited low-KV | -6.78 req/s | -10.33% | -6.78 req/s | -10.33% | 65.43 ms | 6.19 ms | 710.10 ms | -1.00 GiB | -1.00 GiB |

## Readout

1. 对 all-cloud hot-cache：high-KV proxy 在 r32/r96 上 raw throughput 更高，在 r64 上基本接近；r96 下 SLO-goodput 从 38.74 req/s 提升到 58.87 req/s。说明 hot-cache 全常驻 LoRA 在高压长输出下会占用云侧显存/调度余量，释放后重配 KV/admission 能把收益转成 SLO-goodput。
2. 对 all-cloud cache-limited：cache-limited 的 adapter load events 很多 （r96 为 131 次，hit rate 0.32），但由于只常驻 2 个 LoRA，它的云侧 adapter 显存压力小于 hot-cache。在这组 10-adapter workload 中，cache-limited 的 r64/r96 throughput 和 p95 e2e 反而优于 high-KV proxy，说明 cache-limited cloud 仍是强 baseline。
3. 因此当前结论不是“ours 全面优于所有 cloud baseline”。更准确的结论是：当 cloud hot-cache 因多 LoRA 常驻挤占 KV/admission 时，edge-owned adapter 释放云侧显存并重配 high-KV，可以显著提升高压 SLO-goodput；而 cache-limited cloud 仍是强 baseline，需要继续用完整 provider path 和更大 LoRA catalog/多租户工作集复跑。

更完整的比较框架见：

- `cloud_cache_tradeoff_analysis_20260702.md`
- `cloud_cache_tradeoff_analysis_20260702.json`

核心是同时看四个轴：cloud adapter memory、cold load tail、decode/TPOT、以及 LoRA working-set scaling。hot-cache 用更多云侧显存换无 cold miss；cache-limited 用 cold miss 换更低云侧 adapter 显存；ours 的目标是在云侧 adapter memory 接近 0 的同时，通过 edge prewarm/cache/fallback/overlap 控制 cold/residual path，并把显存转给 KV/admission。

特别地，ours 相比 cache-limited 在当前 slots=2 口径下只额外释放 1.00 GiB 云侧 adapter memory，约等于 9,362 个 Qwen3-0.6B BF16 KV tokens。它只有在 cache-limited 已经被 KV/admission 卡住，且 vLLM 重启/profile 后把这 1 GiB 分给 KV cache 与 admission 时，才会直接转成更高吞吐；如果瓶颈是 decode/TPOT，则不会自动胜出。

## Fairness Notes

- all-cloud hot-cache 和 cache-limited 都是完整云端 LoRA serving；cache-limited 在每轮前清理残留 LoRA，启动时只 warm slots=2。
- high-KV proxy 不跑 Jetson provider，所以它只回答“云侧省下来的显存能否转成 KV/admission 吞吐”，不回答完整 edge-owned adapter 的端到端性能。
- 下一步完整 ours 需要先修 8017 provider timeout/prewarm gate，然后用相同 r32/r64/r96 和 cache-limited/hot-cache baselines 同场复跑。

## Artifacts

- `multiLora/experiments/openai_8018_full_cloud_hot_lowkv_a10_r32_t128_reprewarm_20260702.json`
- `multiLora/experiments/openai_8018_full_cloud_cache_limited_lowkv_a10_r32_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r32_t128_20260702.json`
- `multiLora/experiments/openai_8018_full_cloud_hot_lowkv_a10_r64_t128_reprewarm_20260702.json`
- `multiLora/experiments/openai_8018_full_cloud_cache_limited_lowkv_a10_r64_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r64_t128_20260702.json`
- `multiLora/experiments/openai_8018_full_cloud_hot_lowkv_a10_r96_t128_reprewarm_20260702.json`
- `multiLora/experiments/openai_8018_full_cloud_cache_limited_lowkv_a10_r96_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r96_t128_20260702.json`
- `multiLora/experiments/full_cloud_memory_comparison_20260702.json`
