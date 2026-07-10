# Real-serving Matrix Pilot: A10 Zipf r2（2026-06-30）

## 目的

这个 pilot 不是最终 288-run 结果，而是先验证 production proof pipeline 是否能真实跑通：

- 5090 上启动 OpenAI-compatible vLLM 8016。
- 使用 runtime LoRA load/unload 跑 `all_cloud_hot` 与 `all_cloud_cache_limited`。
- 使用 `ours_edge_owned` 跑 edge-owned adapter 的 optimized-target residual。
- 生成 suite summary，并用 validator 检查 rows/comparisons 覆盖。

## 配置

| item | value |
|---|---|
| adapter count | 10 logical adapters, aliased from 3 real Qwen3 animal LoRAs |
| workload | Zipf |
| request rate | 2 req/s |
| requests per run | 12 |
| cloud cache slots | 2 / 8 |
| edge cache slots | 2 / 8 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |
| total runs | 12 |
| edge residual target | 96.658 ms |
| edge residual source | `openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl:p95*0.1` |

## Validator

`real_serving_cloud_weakness_suite_20260630_pilot_a10_zipf_r2_validation.json`

| item | result |
|---|---|
| valid | true |
| rows | 12 / 12 |
| comparisons | 4 / 4 |
| errors | none |

## 结果

| cloud slots | edge slots | hot p95 TTFT | cache-limited p95 TTFT | ours p95 TTFT | ours vs limited | ours vs hot | SLO limited / ours | cloud memory saved | privacy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 159.06 ms | 40.19 ms | 130.97 ms | +90.77 ms | -28.09 ms | 1.0 / 1.0 | 1.00 GiB | -1.0 |
| 2 | 8 | 35.22 ms | 37.70 ms | 125.91 ms | +88.21 ms | +90.69 ms | 1.0 / 1.0 | 1.00 GiB | -1.0 |
| 8 | 2 | 33.48 ms | 40.34 ms | 129.32 ms | +88.98 ms | +95.85 ms | 1.0 / 1.0 | 4.00 GiB | -1.0 |
| 8 | 8 | 32.24 ms | 37.35 ms | 129.22 ms | +91.87 ms | +96.98 ms | 1.0 / 1.0 | 4.00 GiB | -1.0 |

Aggregate:

- `ours_p95_wins_vs_cache_limited_cloud = 0 / 4`
- mean ours p95 delta vs cache-limited cloud: `+89.96 ms`
- mean ours p95 delta vs hot cloud: `+63.86 ms`
- privacy exposure delta: `-1.0`

## 读法

这个 pilot 成功证明了真实 serving pipeline 可以闭环：动态 LoRA load/unload、Zipf trace、cloud/edge cache slots、ours optimized residual injection、TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy 指标，以及 validator 都能跑通。

但它不能支持“our 已经超过 all-cloud”。在这个很小的 10-adapter、12-request、2 req/s pilot 中，cloud cache-limited 的实际 load/unload tail 很轻，p95 TTFT 只有 37-40 ms；ours 额外加入 96.658 ms residual target 后，p95 TTFT 约 126-131 ms，因此比 cache-limited cloud 慢约 88-92 ms。

这个结果反而说明最终 proof 必须继续坚持 weak-scenario 设计：增加 adapter 数量、请求数、request rate、hot/cold 切换和 cloud cache pressure，才能真正暴露 all-cloud 的 load/cache tail。它也说明如果要在轻 load 场景下接近 hot-cache cloud，edge residual target 还要低于当前 96.658 ms，或者需要真实 fused/overlap provider 进一步降低/隐藏 tail。

## 下一步

1. 在相同 8016 server 上扩大到 `adapter_count=50/100`、`requests>=80`，优先跑 hot/cold 和 Zipf 高 rate。
2. 保留 cloud slots `2/8` 与 edge slots `2/8`，继续用 validator 检查完整性。
3. 如果继续使用 optimized target，应明确它是 `90% hidden longtrace p95`；如果要证明 production tail，需把 `edge-cost-scale` 调回 `1.0` 或替换为真实 fused/overlap provider trace。
4. 全量 288-run 只有在 pilot/medium matrix 稳定后再跑，避免把时间花在已知轻 load 下不支持主 claim 的配置上。
