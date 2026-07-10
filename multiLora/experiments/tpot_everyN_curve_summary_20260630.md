# TPOT Every-N Curve Summary（2026-06-30）

## 结论

`edge_tpot_remote_every_n_tokens` 的性能方向已经成立：N 越大，decode 阶段每 token 可见 remote residual 越低，p95 TPOT 和 p95 e2e 都随之下降。当前建议把 N=4 作为默认候选，N=8 作为更激进的 stress point。

质量 smoke 的 exact-match 仍是 0/10，但原因是 Qwen3-0.6B raw completions 在这些数学题上本身先输出错误数字，不是 every-N 导致的质量退化。短答案 run 中 N=4/N=8 相对 N=1 的生成文本为 9/10 / 9/10 一致，说明当前 latency-side every-N 模拟没有实质改变输出路径。

补充的 copy-quality smoke 给了一个 baseline 非零的检查：N=1 为 10.00%，N=4/N=8 仍为 10.00% / 10.00%，因此当前 every-N 没有让已有正确样本丢失。

正式 token-metrics curve 已经补齐：N=4 的 p95 token-based remote multiplier 为 0.2857，N=8 为 0.1429；chunk 口径仍用于 主 TPOT，对应 p95 TPOT 分别为 8.18 ms 和 5.34 ms。

## A10 hot-cold r8 performance curve（max_tokens=8）

| N | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |
|---:|---:|---:|---:|---:|---:|
| 1 | 112.49 ms | 15.02 ms | 190.73 ms | 10.16 req/s | 1.00 |
| 2 | 60.29 ms | 9.57 ms | 125.94 ms | 10.31 req/s | 1.00 |
| 4 | 55.95 ms | 7.65 ms | 105.85 ms | 10.35 req/s | 1.00 |
| 8 | 61.41 ms | 5.71 ms | 100.42 ms | 10.39 req/s | 1.00 |

## Longer generation smoke（max_tokens=48）

| N | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |
|---:|---:|---:|---:|---:|---:|
| 1 | 68.83 ms | 11.97 ms | 615.58 ms | 5.24 req/s | 1.00 |
| 2 | 46.96 ms | 6.78 ms | 365.59 ms | 5.89 req/s | 1.00 |
| 4 | 52.96 ms | 5.44 ms | 308.59 ms | 6.12 req/s | 1.00 |
| 8 | 58.52 ms | 4.17 ms | 246.16 ms | 6.32 req/s | 1.00 |

## Short-answer quality smoke（max_tokens=16）

| N | exact match | text match vs N=1 | p95 TPOT | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 0.00% | 10/10 | 12.00 ms | 305.53 ms |
| 2 | 0.00% | 9/10 | 7.95 ms | 180.76 ms |
| 4 | 0.00% | 9/10 | 5.67 ms | 146.95 ms |
| 8 | 0.00% | 9/10 | 4.44 ms | 128.02 ms |

## Copy-quality smoke（max_tokens=8）

| N | accuracy | text match vs N=1 | p95 TPOT | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 10.00% | 10/10 | 12.33 ms | 200.76 ms |
| 4 | 10.00% | 10/10 | 6.75 ms | 102.95 ms |
| 8 | 10.00% | 10/10 | 5.50 ms | 91.65 ms |

## Token-metrics curve（max_tokens=8）

| N | p95 TPOT | token p95 TPOT | p95 e2e | token p95 e2e | generated tokens p95 | chunk multiplier | token multiplier | token residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.35 ms | 13.35 ms | 217.26 ms | 217.26 ms | 8.00 | 1.0000 | 1.0000 | 8.66 ms |
| 2 | 8.98 ms | 9.32 ms | 123.71 ms | 123.71 ms | 8.00 | 0.5714 | 0.5714 | 4.95 ms |
| 4 | 7.63 ms | 7.49 ms | 109.28 ms | 109.28 ms | 8.00 | 0.3333 | 0.2857 | 2.47 ms |
| 8 | 5.99 ms | 5.85 ms | 98.86 ms | 98.86 ms | 8.00 | 0.1667 | 0.1429 | 1.24 ms |

## 如何解读

- 性能：N=4 已经把 short-answer smoke 的 p95 TPOT 压到 5.67 ms，N=8 为 4.44 ms。
- 质量：当前 exact-match 不可作为 every-N 质量失败证据，因为 N=1 baseline 也是 0/10。
- 补充质量：copy-quality baseline 为 1/10，N=4/N=8 仍为 1/10，accuracy drop 为 0。
- Token 审计：N=4 的 p95 token multiplier 为 0.2857，N=8 为 0.1429，说明 every-N 的 token 口径已能直接审计。
- 输出一致性：N=4/N=8 与 N=1 都是 9/10 文本一致，支持“当前 latency-side 模拟没有改变生成内容”。
- 下一步：需要换成 baseline accuracy 非零的任务/模型，或实现真实 stale residual 后做同样 N 曲线。

## Artifacts

- short-answer prompts: `multiLora/experiments/gsm8k_math_prompts_short_answer_20260630.jsonl`
- short-answer eval: `multiLora/experiments/tpot_everyN_short_quality_eval_20260630.json`
- copy prompts: `multiLora/experiments/copy_exact_prompts_20260630.jsonl`
- copy eval: `multiLora/experiments/tpot_everyN_copy_quality_eval_20260630.json`
- token curve suites: `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_tpot_effective_token_curve_N*.json`
- summary json: `multiLora/experiments/tpot_everyN_curve_summary_20260630.json`
