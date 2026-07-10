# OpenAI Partial Placement QKV-Only Contrast

## Result

| mode | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | provider rows | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot_lora | 266.47 | 271.00 | 96.50 | 2.847 | 0.000 | 0 | 1.0 |
| our_qkv_only | 570.86 | 574.62 | 201.36 | 2.256 | 0.000 | 10 | 0.0 |
| our_full_four_module | 7054.18 | 7057.71 | 1570.98 | 0.450 | 0.000 | 24 | 0.0 |

## Interpretation

- QKV-only partial placement reduces p95 TTFT by 6483.31 ms vs four-module remote (91.9%).
- Provider trace rows drop from 24 to 10.
- QKV-only remains 304.39 ms slower than all-cloud hot-cache LoRA, or 2.14x p95 TTFT.

## Boundary

This is a single-adapter production calibration. It validates partial placement as a real OpenAI-path optimization, but it does not replace the full 10/50/100 adapter cloud-weakness matrix.

## 质量边界

这条 qkv-only 路径最初是作为 runtime/performance bridge 引入的，不是 full LoRA 的质量等价替代。

- 2026-06-28：先导出 fused `qkv_proj`，是因为 Qwen3 会把 PEFT 语义上的 `q_proj/k_proj/v_proj` 映射到 runtime `qkv_proj`；当时目标是证明 Jetson real-weight provider integration。
- 2026-06-29：本实验把 qkv-only 作为 partial placement 性能策略，用来减少 provider calls 和 TTFT tail。
- 2026-07-03：copy-quality smoke 显示当前 qkv-only edge residual path 相对 all-cloud hot 质量失败：all-cloud hot 为 15/30 target hits，而 qkv-only stale=8/128 为 0/30。

因此 qkv-only 只能作为 smoke/performance anchor。最终 serving claim 必须使用 full-module exact residual，或单独经过质量验证的 quality-aware partial placement。
