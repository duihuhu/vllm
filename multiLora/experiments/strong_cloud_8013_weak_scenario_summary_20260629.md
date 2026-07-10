# Strong Cloud 8013 Weak-Scenario Summary

## 目的

这组实验把 cloud baseline 升级到 non-eager/CUDA graph，并开启 runtime LoRA updating，专门验证 all-cloud 的弱点场景是否仍然存在，以及 cost-anchored ours 是否还能超过 cache-limited cloud。

## 边界

- Cloud rows are real OpenAI-compatible vLLM serving with runtime LoRA load/unload enabled.
- 10/50/100 adapter catalogs are logical aliases over three downloaded Qwen3 animal LoRA snapshots; suitable for cache/catalog/load stress, not distinct-adapter quality proof.
- Ours rows are cost-anchored serving runs: cloud uses base model only, edge residual TTFT cost is injected from grouped CUDA mixed replay (71.45 ms), and edge cache load cost is injected from measured Jetson adapter load (32.27 ms). They are not yet full online Jetson residual request-rate results.

## 关键结果

| row | workload | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cache hit | loads | cloud LoRAs | edge LoRAs | privacy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a10_hot | A10 Zipf r6 hot-cache | 56.57 | 87.72 | 10.60 | 1.000 | 1.000 | 0 | 10 | 0 | 1.0 |
| a10_limited | A10 Zipf r6 cloud slots=2 | 308.89 | 389.93 | 7.01 | 0.775 | 0.375 | 25 | 2 | 0 | 1.0 |
| a50_limited | A50 Zipf r6 cloud slots=8 | 319.19 | 399.75 | 47.89 | 0.733 | 0.583 | 25 | 8 | 0 | 1.0 |
| a100_limited | A100 hot/cold r10 cloud slots=8 | 386.15 | 416.93 | 83.92 | 0.700 | 0.463 | 43 | 8 | 0 | 1.0 |
| a100_ours_prefetch | A100 hot/cold r10 ours edge prefetch | 117.58 | 136.23 | 5.80 | 1.000 | 1.000 | 0 | 0 | 100 | 0.0 |
| a100_ours_limited | A100 hot/cold r10 ours edge slots=8 | 144.57 | 146.26 | 7.88 | 1.000 | 0.463 | 43 | 0 | 8 | 0.0 |

## 读法

- 强 cloud hot-cache A10 p95 TTFT 为 56.57 ms；同一 A10 Zipf 下 cloud cache slots=2 后 p95 增到 308.89 ms，增加 252.33 ms，说明即使 non-eager/CUDA graph 很强，cloud LoRA cache miss 仍会形成 tail。
- A100 hot/cold、cloud slots=8 下，cache-limited cloud p95 TTFT 为 386.15 ms，SLO=0.700，adapter load events=43。
- 同一 A100 hot/cold 下，ours edge prefetch p95 TTFT 为 117.58 ms，比 cache-limited cloud 低 268.57 ms；edge cache-limited slots=8 p95 TTFT 为 144.57 ms，比 cache-limited cloud 低 241.58 ms。
- 因此，在强 cloud baseline 下，当前 cost-anchored ours 仍能支撑“超过 cache-limited all-cloud”的 p95/SLO/privacy 方向；但它还不是完整 online Jetson residual request-rate proof。

## 下一步

1. 把 cost-injection 的 71.45 ms residual 替换成 graph-safe/fused online Jetson residual。
2. 把 A10/A50/A100 扩成完整 request-rate sweep，并补 hot-cache cloud for A50/A100 strong baseline。
3. 用 distinct adapter catalog 复核，而不是只用 animal LoRA alias catalog。
