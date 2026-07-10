# 8016 Targeted Break QKV Ablation（2026-06-30）

## 目的

上一轮 8016 breakable cudagraph smoke 为了保证 capture 阶段记录 eager break，采用了“所有 LoRA layer 都进入 break wrapper 后再动态检查 metadata”的做法。它成功让 non-eager/CUDA graph path 真实触发 Jetson provider，但 debug trace 中出现大量非目标 layer 的 `lora_hook_metadata` 检查。

本轮加入环境变量 `VLLM_EDGE_LORA_BREAK_LAYERS`，只对指定 layer 记录 eager break。本实验设置：

```text
VLLM_EDGE_LORA_BREAK_LAYERS=model.layers.0.self_attn.qkv_proj
```

目标是验证：减少无效全层 eager-break 检查后，8016 qkv-only production path 是否更接近 all-cloud。

## 结果

| run | requests | max tokens | p95 TTFT | p95 TPOT | SLO | provider trace rows | debug rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| full-break qkv-only | 2 | 2 | 506.32 ms | 1.04 ms | 0.0 | 2 | 240 |
| targeted-break qkv-only | 2 | 2 | 578.45 ms | 0.89 ms | 0.0 | 2 | 18 |
| targeted-break qkv-only | 4 | 2 | 345.45 ms | 10.58 ms | 0.5 | 5 | 48 |

targeted break 成功把无效 debug/hook 检查数量显著降下来：2-request run 从 240 行降到 18 行；4-request run 为 48 行。provider trace 仍然只命中目标层：

```text
model.layers.0.self_attn.qkv_proj
```

## Provider RTT

targeted 4-request run 的 provider RTT 仍然抖动明显：

| call | activation bytes | response bytes | provider RTT | provider compute |
|---:|---:|---:|---:|---:|
| 1 | 24580 | 98532 | 291.09 ms | 0.67 ms |
| 2 | 24580 | 98532 | 547.99 ms | 0.63 ms |
| 3 | 2052 | 8419 | 59.58 ms | 0.62 ms |
| 4 | 16388 | 65764 | 232.60 ms | 0.64 ms |
| 5 | 16388 | 65764 | 59.56 ms | 0.58 ms |

这说明当前 p95 不主要由 Jetson compute 决定，provider compute 只有约 0.6 ms；瓶颈仍然是 provider roundtrip、payload、socket/overlay jitter，以及返回完整 delta payload 的成本。

## 结论

targeted break 解决了一个工程问题：避免每个 LoRA layer 都进入 eager break 检查。但它没有单独把 production path 推到接近 all-cloud。当前更强的结论是：

1. graph-safe non-eager edge residual 已经能真实触发；
2. targeted break 可以减少无效 Python break/check；
3. 主要性能瓶颈转移到 provider RTT 和 payload；
4. 下一步应优先做 grouped/fused provider、response payload 压缩/直接消费、以及 serving-level overlap，而不是继续只减少 hook 检查。

这个实验进一步支持最终 topic 的方向：要靠 partial/mixed/cache/batch scheduler 和 fused provider 组合，而不是单点 hook 优化，才能逼近或超过 all-cloud。
