# Memory to Throughput Measured Sweep（2026-07-02）

## Goal

验证一个更精确的结论：ours 把 LoRA 从云侧移走以后，释放的云侧显存不会自动提高吞吐；只有在重启/reprofile vLLM，把显存显式分给 KV cache、`max_num_seqs` 和 `max_num_batched_tokens` 后，才可能转成吞吐和 SLO-goodput 收益。

## Setup

| profile | port | max model len | gpu memory util | max num seqs | max batched tokens | cloud LoRA memory | KV cache | KV tokens | max concurrency log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hot-cache cloud, low-KV | 8018 | 512 | 0.35 | default | default | 5.00 GiB | 7.35 GiB | 68,848 | 134.47x @ 512 tokens |
| base high-KV proxy | 8017 | 2048 | 0.70 | 256 | 8192 | 0.00 GiB | 18.32 GiB | 171,488 | 83.73x @ 2048 tokens |

直接 profile 结果显示，high-KV proxy 的 GPU KV tokens 是 low-KV hot-cache 配置的 2.49x。这里的 8017 不是完整 Jetson-provider ours，而是 cloud-side memory benefit proxy：云侧不再常驻 LoRA，把显存预算交给 KV/admission。

## Measured Results

| rate | profile | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput | mean gen tokens |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | hot-cache cloud, low-KV | 64/64 | 95.00 ms | 8.91 ms | 1201.82 ms | 24.63 req/s | 1.00 | 24.63 req/s | 128.00 |
| 32 | base high-KV proxy | 64/64 | 65.13 ms | 4.84 ms | 643.33 ms | 28.60 req/s | 1.00 | 28.60 req/s | 128.47 |
| 64 | hot-cache cloud, low-KV | 128/128 | 166.68 ms | 12.28 ms | 1515.96 ms | 43.26 req/s | 1.00 | 43.26 req/s | 128.00 |
| 64 | base high-KV proxy | 128/128 | 180.35 ms | 9.43 ms | 1202.50 ms | 44.73 req/s | 1.00 | 44.73 req/s | 122.26 |
| 96 | hot-cache cloud, low-KV | 192/192 | 833.94 ms | 16.61 ms | 2229.78 ms | 49.97 req/s | 0.53 | 26.29 req/s | 128.00 |
| 96 | base high-KV proxy | 192/192 | 426.51 ms | 12.68 ms | 1602.07 ms | 58.87 req/s | 1.00 | 58.87 req/s | 122.48 |

## Delta: high-KV proxy vs hot-cache low-KV

| rate | throughput delta | throughput gain | SLO-goodput delta | SLO-goodput gain | p95 TTFT delta | p95 TPOT delta | p95 e2e delta | cloud adapter memory delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.96 req/s | 16.09% | 3.96 req/s | 16.09% | -29.87 ms | -4.07 ms | -558.49 ms | -5.00 GiB |
| 64 | 1.48 req/s | 3.41% | 1.48 req/s | 3.41% | 13.68 ms | -2.84 ms | -313.46 ms | -5.00 GiB |
| 96 | 8.90 req/s | 17.82% | 32.59 req/s | 123.97% | -407.43 ms | -3.93 ms | -627.71 ms | -5.00 GiB |

## Interpretation

1. r32 下 high-KV proxy 已经有明显收益：throughput 从 24.63 到 28.60 req/s，p95 e2e 从 1201.82 到 643.33 ms。
2. r64 下 raw throughput 只小幅增加：43.26 到 44.73 req/s，说明这个点已经部分进入 decode/调度瓶颈；但 p95 TPOT 和 p95 e2e 仍明显更低。
3. r96 下差异最清楚：hot-cache low-KV 的 SLO 掉到 0.526，SLO-goodput 只有 26.30 req/s；high-KV proxy 保持 SLO=1.0，throughput 58.87 req/s，SLO-goodput 58.87 req/s。
4. 因此，“释放 LoRA 云侧显存 -> 更高吞吐”的正确路径不是运行时卸载，而是重启/reprofile 后把显存转成 KV cache 和 admission headroom。

## Fair Comparison Design

要比较 LoRA 数量不断增多时的收益，建议同时报告两类 baseline：

- **hot-cache cloud, fixed hardware**：云侧必须常驻全部 active LoRA；随着 LoRA 数增加，adapter memory 挤占 KV cache，能 hot-cache 的数量受到单卡显存限制。
- **hot-cache cloud, scaled hardware**：如果 cloud 也要保持同等 KV/admission 和全部 LoRA hot-cache，就需要更多/更大 GPU；这用于成本对比。
- **ours edge-owned**：云侧只放 base + KV/admission，adapter 在 Jetson/edge 预热和持有；LoRA 数增加主要增加端侧 adapter footprint 和 provider/cache 管理，而不是云侧 LoRA 常驻显存。

指标上不要只看 raw throughput。更公平的表应同时给出：cloud GPU memory、cloud adapter memory、KV tokens、max admitted seqs、throughput、SLO-goodput、p95 TTFT、p95 TPOT、p95 e2e、adapter exposure 和硬件成本/每 req 成本。

已补充完整云端 baseline 对比：

- `full_cloud_memory_comparison_20260702.md`
- `full_cloud_memory_comparison_20260702.json`

这组对比加入了 all-cloud cache-limited low-KV。结果修正了一个重要边界：
high-KV proxy 在 r96 下相对 all-cloud hot-cache low-KV 把 SLO-goodput 从
38.74 req/s 提升到 58.87 req/s；但 all-cloud cache-limited low-KV 因为只常驻
2 个 LoRA，云侧 adapter 显存更低，r96 SLO-goodput 为 65.66 req/s，反而高于
high-KV proxy。因此当前 claim 应写成“释放云侧 LoRA 显存并重配 KV/admission
可以超过 hot-cache low-KV 的高压 SLO-goodput”，不能写成“已经全面超过
cache-limited cloud”。

## Boundary

完整 8017 ours edge-owned provider 路径在这轮没有通过 prewarm gate：fallback_events=20，error_types={'TimeoutError': 20}，reasons=['prewarm_ttft_exceeded', 'prewarm_e2e_exceeded', 'provider_fallback_during_prewarm', 'provider_cache_not_ready']。
所以本文件证明的是 cloud-side memory/KV/admission 收益，而不是完整 Jetson provider path 的端到端收益。完整 ours 仍需要继续修 provider readiness/fallback 后再复跑。

## Artifacts

- `multiLora/experiments/openai_8018_memory_hot_lowkv_a10_r32_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r32_t128_20260702.json`
- `multiLora/experiments/openai_8018_memory_hot_lowkv_a10_r64_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r64_t128_20260702.json`
- `multiLora/experiments/openai_8018_memory_hot_lowkv_a10_r96_t128_20260702.json`
- `multiLora/experiments/openai_8017_memory_base_highkv_a10_r96_t128_20260702.json`
- `multiLora/experiments/openai_8018_memory_hot_lowkv_server_20260702.log`
- `multiLora/experiments/openai_8017_memory_ours_highkv_server_20260702.log`
- `multiLora/experiments/openai_8017_memory_ours_highkv_a10_r32_t128_20260702.json`
- `multiLora/experiments/memory_to_throughput_measured_20260702.json`
