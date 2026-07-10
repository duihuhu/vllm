# Strong Cloud 8013 Sweep Matrix

## 目的

这份矩阵补齐强 cloud baseline 下的 10/50/100 adapters、Zipf/hot-cold、request-rate sweep、cloud cache limit、edge cache limit 和完整指标口径。

## 边界

- Cloud cache-limited rows are real OpenAI-compatible vLLM serving with runtime LoRA load/unload on 8013.
- Ours rows are cost-anchored: cloud serves the base model only; edge residual TTFT cost is injected as 71.45 ms from grouped CUDA mixed replay; edge adapter load cost is injected as 32.27 ms.
- The adapter catalogs are logical aliases over three downloaded Qwen3 animal LoRA snapshots; this stresses serving cache/catalog behavior but does not prove distinct-adapter quality.
- 8013 uses max_loras=16, so A50/A100 all-cloud hot-cache cannot be measured on this server; a separate high-max_loras server is needed for that upper-bound baseline.

## 聚合结论

- p95 wins: 12/12；p99 wins: 12/12；SLO wins: 12/12。
- mean p95 delta: -228.11 ms，worst p95 delta: -91.90 ms，best p95 delta: -449.61 ms。
- cloud adapter load events 总数 318；ours edge load events 总数 321；privacy exposure 从 cloud 1.0 降到 ours 0.0。

## 主表

| adapters | workload | rate | cloud p95 | ours p95 | delta | cloud p99 | ours p99 | cloud TPOT | ours TPOT | cloud SLO | ours SLO | cloud loads | edge loads | cloud LoRAs | edge LoRAs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | zipf | 2 | 400.91 | 135.52 | -265.39 | 411.00 | 142.22 | 5.61 | 4.58 | 0.350 | 1.000 | 26 | 26 | 2 | 2 |
| 10 | zipf | 10 | 400.81 | 145.69 | -255.11 | 401.97 | 151.62 | 9.08 | 8.13 | 0.525 | 1.000 | 21 | 27 | 2 | 2 |
| 10 | hot_cold | 2 | 242.37 | 135.67 | -106.70 | 398.31 | 135.92 | 5.83 | 4.20 | 0.775 | 1.000 | 9 | 9 | 2 | 2 |
| 10 | hot_cold | 10 | 270.79 | 143.97 | -126.82 | 402.62 | 145.35 | 9.84 | 5.15 | 0.775 | 1.000 | 10 | 9 | 2 | 2 |
| 50 | zipf | 2 | 249.54 | 135.98 | -113.56 | 476.45 | 136.45 | 5.99 | 4.36 | 0.617 | 1.000 | 25 | 25 | 8 | 8 |
| 50 | zipf | 10 | 594.20 | 144.60 | -449.61 | 605.46 | 149.73 | 97.89 | 8.21 | 0.400 | 1.000 | 26 | 25 | 8 | 8 |
| 50 | hot_cold | 2 | 226.80 | 134.90 | -91.90 | 232.44 | 135.64 | 5.83 | 4.31 | 0.750 | 1.000 | 21 | 21 | 8 | 8 |
| 50 | hot_cold | 10 | 530.45 | 143.57 | -386.89 | 575.13 | 146.09 | 104.62 | 5.28 | 0.583 | 1.000 | 21 | 21 | 8 | 8 |
| 100 | zipf | 2 | 412.61 | 135.76 | -276.85 | 581.92 | 138.05 | 6.34 | 4.40 | 0.537 | 1.000 | 36 | 36 | 8 | 8 |
| 100 | zipf | 10 | 415.57 | 147.14 | -268.43 | 584.19 | 155.18 | 83.30 | 8.46 | 0.512 | 1.000 | 37 | 36 | 8 | 8 |
| 100 | hot_cold | 2 | 229.23 | 134.71 | -94.52 | 400.75 | 140.84 | 11.38 | 4.42 | 0.550 | 1.000 | 43 | 43 | 8 | 8 |
| 100 | hot_cold | 10 | 444.67 | 143.07 | -301.60 | 584.57 | 145.67 | 130.33 | 8.25 | 0.350 | 1.000 | 43 | 43 | 8 | 8 |

## 读法

这组结果把目标中的多 adapter 数量、请求分布、request-rate sweep、cloud cache 限制、edge cache、TTFT/TPOT/throughput/SLO/p95/p99/load/memory/privacy 指标放到同一张表。
当前可以说：在强 non-eager/CUDA graph cloud serving 下，cache-limited all-cloud 仍然暴露明显 adapter load/cache tail；cost-anchored ours 在 12/12 场景中取得 p95 和 p99 优势，并把 cloud adapter exposure 从 1.0 降为 0.0。
当前还不能说：完整 online Jetson residual request-rate 已经达到这些结果，因为 ours 仍使用 71.45 ms grouped residual cost injection。

## 剩余缺口

- A50/A100 all-cloud hot-cache strong baseline 需要新启高 `max_loras` server；8013 的 `max_loras=16` 不足以常驻 50/100 LoRA。
- cost injection 需要替换为 graph-safe/fused online Jetson residual。
- alias catalog 需要用更多 distinct adapters 复核 quality 和 load 行为。
