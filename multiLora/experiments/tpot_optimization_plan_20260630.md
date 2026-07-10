# TPOT-first Optimization Plan（2026-06-30）

## Why

当前 A10 hot-cold r8 measured 节点已经在 TTFT 上赢了 cache-limited cloud 和 hot-cache cloud，但 TPOT 仍是短板。本计划把下一步优化聚焦到 decode/token path。

## Current Baseline

| item | value |
|---|---:|
| ours p95 TPOT | 25.17 ms |
| estimated request-only p95 TPOT | 5.17 ms |
| raw edge TPOT residual | 57.71 ms |
| visible edge TPOT residual now | 20.00 ms |
| cache-limited cloud p95 TPOT | 5.29 ms |
| hot-cache cloud p95 TPOT | 9.17 ms |

## Projection

| TPOT overlap scale | remote every N tokens | visible residual | per-token residual | projected p95 TPOT |
|---:|---:|---:|---:|---:|
| 0.65 | 1 | 20.00 ms | 20.00 ms | 25.17 ms |
| 0.65 | 2 | 20.00 ms | 10.00 ms | 15.17 ms |
| 0.65 | 4 | 20.00 ms | 5.00 ms | 10.17 ms |
| 0.65 | 8 | 20.00 ms | 2.50 ms | 7.67 ms |
| 0.75 | 1 | 14.43 ms | 14.43 ms | 19.59 ms |
| 0.75 | 2 | 14.43 ms | 7.21 ms | 12.38 ms |
| 0.75 | 4 | 14.43 ms | 3.61 ms | 8.77 ms |
| 0.75 | 8 | 14.43 ms | 1.80 ms | 6.97 ms |
| 0.85 | 1 | 8.66 ms | 8.66 ms | 13.82 ms |
| 0.85 | 2 | 8.66 ms | 4.33 ms | 9.49 ms |
| 0.85 | 4 | 8.66 ms | 2.16 ms | 7.33 ms |
| 0.85 | 8 | 8.66 ms | 1.08 ms | 6.25 ms |
| 0.90 | 1 | 5.77 ms | 5.77 ms | 10.94 ms |
| 0.90 | 2 | 5.77 ms | 2.89 ms | 8.05 ms |
| 0.90 | 4 | 5.77 ms | 1.44 ms | 6.61 ms |
| 0.90 | 8 | 5.77 ms | 0.72 ms | 5.89 ms |

## Recommended Immediate Run

先跑 `edge_tpot_overlap_scale=0.85` + `edge_tpot_remote_every_n_tokens=4`。在当前 measured node 的 request-only TPOT 估计下，它把 projected p95 TPOT 压到约 7.33 ms，低于 hot-cache cloud 的 9.17 ms。

这不是最终结论，因为 every-N 表示 decode partial/stale residual 的上限模拟；下一步必须配合真实质量测试，确认不是用质量换 TPOT。

## Implementation Status

- `multi_adapter_request_rate_benchmark.py` 已新增 `--edge-tpot-remote-every-n-tokens`。
- `run_real_serving_cloud_weakness_suite.py` 已新增 `--edge-tpot-cost-scale` 和 `--edge-tpot-overlap-scale`。
- suite summary 已记录 per-token TPOT residual 和 remote multiplier。
- validator 已增加 failed/finite/hidden/raw/multiplier guardrail。

## Next Checks

1. 先跑 A10 hot-cold r8 的 ours-only TPOT optimization measured run。
2. 如果 TPOT 符合投影，再补三模式对比。
3. 对同一 prompts 做 quality check，比较 every-1/every-2/every-4/every-8。
4. 再扩展到 Zipf 和更长 requests。

## Sources

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json`
- `multiLora/experiments/tpot_optimization_plan_20260630.json`
