# stale=128 Quality Smoke（2026-07-03）

## 目的

验证 `bucket=128, stale=128` 的 TPOT 优化是否明显损伤输出质量。

本轮使用真实 OpenAI serving 路径，而不是早期 latency-side every-N 模拟：

- cloud baseline: `all-cloud hot`
- ours 对照: `stale=1`, `stale=8`, `stale=128`
- prompt: `multiLora/experiments/copy_exact_prompts_20260630.jsonl`
- scoring: `evaluate_tpot_every_n_quality_20260630.py`
- metric: generated text 是否包含 `target_text`

## 结果

| case | target hit | accuracy | p95 TTFT | p95 TPOT | p95 e2e | SLO | cloud adapter memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot | 15/30 | 0.50 | 31.12 ms | 3.88 ms | 86.46 ms | 1.00 | 5.00 GiB |
| ours stale=1 | 0/10 | 0.00 | 2865.11 ms | 389.99 ms | 7644.51 ms | 0.00 | 0.00 GiB |
| ours stale=8 | 0/30 | 0.00 | 34.49 ms | 4.33 ms | 90.67 ms | 1.00 | 0.00 GiB |
| ours stale=128 | 0/30 | 0.00 | 33.94 ms | 4.18 ms | 99.22 ms | 1.00 | 0.00 GiB |

## 结论

这次质量实验不能支持“stale=128 质量无损”。

更准确的结论是：

1. `stale=128` 相比 `stale=8` 没有观察到额外 target-hit drop：两者都是 0/30。
2. 但是当前 `ours` 的 qkv-only edge residual 路径相对 `all-cloud hot` 明显质量失败：cloud hot 是 15/30，ours 是 0/30。
3. 因此当前主要质量问题不是 `stale=128` interval 本身，而是 partial/qkv-only edge residual approximation 或 residual injection path。

性能上，`stale=128` 仍然是有效 TPOT 优化候选；但论文/最终系统里不能直接宣称它 quality-safe。必须先恢复 edge-owned 路径的质量，再重新验证 stale interval。

## 下一步

- 用更少近似的 placement 复测质量，例如更多 layers/modules，或 exact/full LoRA residual path。
- 做 request-level output parity：同一 prompt、同一 adapter、同一采样参数，对比 all-cloud hot 与 ours 输出。
- 在质量恢复后，再比较 `stale=8/32/64/128` 的 quality/performance tradeoff。

## Artifacts

- `multiLora/experiments/stale128_quality_copy_summary_20260703.json`
- `multiLora/experiments/stale128_quality_copy_eval_20260703.json`
- `multiLora/experiments/stale128_quality_copy_eval_with_stale1_20260703.json`
- `multiLora/experiments/openai_8018_quality_copy_all_cloud_hot_a10_r2_t16_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_stale1_a10_r1_t16_nogate_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_stale8_a10_r2_t16_20260703.json`
- `multiLora/experiments/openai_8016_quality_copy_ours_stale128_a10_r2_t16_20260703.json`
