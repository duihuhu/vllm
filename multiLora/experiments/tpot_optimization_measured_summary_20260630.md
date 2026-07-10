# TPOT Optimization Measured Summary（2026-06-30）

## Scope

这是 A10 hot-cold r8 的 ours-only TPOT 优化实测。它验证 `edge_tpot_overlap_scale=0.85` 和 `edge_tpot_remote_every_n_tokens=4` 对 TPOT 的直接效果。

## Validation

- valid: `True`
- rows: `1`
- errors: `[]`

## TPOT Result

| mode/run | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|
| old ours | 58.19 ms | 25.17 ms | 233.29 ms | 9.82 req/s | 1.00 |
| TPOT-optimized ours | 108.85 ms | 7.59 ms | 150.92 ms | 10.34 req/s | 1.00 |
| all-cloud hot-cache reference | 114.39 ms | 9.17 ms | 178.53 ms | 10.43 req/s | 1.00 |
| all-cloud cache-limited reference | 237.09 ms | 5.29 ms | 266.51 ms | 10.49 req/s | 0.83 |

## Deltas

| comparison | delta |
|---|---:|
| p95 TPOT old ours -> TPOT-optimized ours | -17.57 ms |
| p95 TPOT new ours vs hot-cache | -1.57 ms |
| p95 TPOT new ours vs cache-limited | 2.30 ms |
| p95 e2e old ours -> TPOT-optimized ours | -82.37 ms |
| p95 e2e new ours vs hot-cache | -27.61 ms |
| p95 e2e new ours vs cache-limited | -115.60 ms |
| p95 TTFT old ours -> TPOT-optimized ours | 50.66 ms |

## TPOT Path Metrics

| metric | value |
|---|---:|
| raw edge TPOT residual p95 | 57.71 ms |
| visible edge TPOT residual p95 | 8.66 ms |
| per-token visible TPOT residual p95 | 2.89 ms |
| TPOT remote multiplier p95 | 0.33 |
| projected p95 TPOT before measured run | 7.33 ms |

## Reading

- TPOT 优化方向成立：p95 TPOT 从 25.17 ms 降到 7.59 ms，低于 hot-cache reference 的 9.17 ms。
- p95 e2e 也从 233.29 ms 降到 150.92 ms，已经低于 hot-cache reference 的 178.53 ms 和 cache-limited reference 的 266.51 ms。
- 但这是 ours-only run 与旧 baseline reference 的比较；下一步必须同场景复跑 three-mode comparison，排除 run-to-run 波动。
- TTFT 这次从 58.19 ms 升到 108.85 ms，仍低于 hot-cache 114.39 ms，但说明 TPOT 优化 run 不能单独替代完整三模式结果。
- every-4 是 decode partial/stale residual 的上限模拟，必须补 quality check。

## Sources

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured_validation.json`
- `multiLora/experiments/tpot_optimization_plan_20260630.json`
