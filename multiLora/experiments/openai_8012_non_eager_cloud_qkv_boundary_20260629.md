# OpenAI 8012 Non-Eager Boundary Check

## 目的

这次实验不是为了证明 edge residual 已经接近 cloud，而是检查一个关键问题：如果 cloud baseline 使用非 eager / CUDA graph 路径，当前 edge residual hook 是否还能触发，以及 cloud hot-cache baseline 会变强多少。

## 配置

| item | value |
|---|---|
| server | 5090:8012 |
| eager mode | non-eager, CUDA graph enabled |
| sampler workaround | `VLLM_USE_FLASHINFER_SAMPLER=0` |
| model | Qwen3-0.6B |
| LoRA | Qwen3-0.6B Meow |
| workload | 4 requests, 2 req/s, 4 decode tokens |

8012 日志显示 CUDA graph capture 完成，并且配置里 `cudagraph_specialize_lora=True`。

## 结果

| row | p95 TTFT | p95 TPOT | throughput | provider trace rows | 是否有效 edge residual 性能 |
|---|---:|---:|---:|---:|---|
| all-cloud hot-cache LoRA, non-eager 8012 | 72.33 ms | 6.71 ms | 4.10 req/s | n/a | yes, cloud baseline |
| qkv-only edge policy, non-eager 8012 | 41.15 ms | 2.60 ms | 4.06 req/s | 0 | no |
| all-cloud hot-cache LoRA, eager 8011 reference | 266.47 ms | 96.50 ms | 2.85 req/s | n/a | yes, old cloud reference |
| qkv-only edge residual, eager 8011 reference | 570.86 ms | 201.36 ms | 2.26 req/s | 10 | yes |

## 解释

非 eager / CUDA graph 让 all-cloud hot-cache baseline 明显变强：同样 4 请求、2 req/s、4 token 校准下，p95 TTFT 从 8011 eager 的 266.47 ms 降到 8012 non-eager 的 72.33 ms。因此后续论文里，cloud hot-cache baseline 应该尽量使用这种更强的 serving 配置。

但 8012 的 qkv-only edge policy run 不能作为 edge residual 性能结果：provider trace 是 0 行，说明没有真正调用 Jetson provider。它的 41.15 ms p95 TTFT 只是 base-like fast path，而不是“edge residual 比 cloud 更快”。

这个发现很重要：当前 edge residual 是 Python-side hook，eager 8011 路径能触发 provider trace；non-eager / cudagraph LoRA 路径可能绕过 hook。若最终目标是“性能接近甚至超过 cloud”，就不能只拿 eager cloud baseline 比。下一步必须把 edge residual 做成 graph-safe/fused 路径，例如 fused custom op/kernel、可控 no-compile boundary，或让 scheduler/runtime 在 CUDA graph 路径下仍保留 provider 调用。

## 对最终目标的影响

最终目标仍然是：通过 partial/mixed/cache/batch scheduler 去逼近 cloud 性能，同时保留 edge-owned adapter 的隐私和部署优势。这个实验把目标进一步收紧：

- cloud baseline 要用强 baseline：non-eager/CUDA graph hot-cache。
- ours 不能只优化策略层，还要解决 runtime 层 hook 与 compiled serving path 的兼容。
- qkv-only partial 在 eager production path 中已证明 provider rows 从 24 降到 10、p95 从 7054.18 ms 降到 570.86 ms；但在更强的 non-eager cloud baseline 面前，下一步必须叠加 grouped/fused provider、overlap，以及 graph-safe residual execution。
