# OpenAI 8016 Async N=8 QKV Serving Smoke（2026-07-01）

## 配置

| item | value |
|---|---|
| server | 5090 localhost:8016, GPU3 |
| edge worker | Jetson 100.119.106.3:9210 |
| policy | layer0 qkv_proj only, INT8 wire, torch_cuda codec |
| stale N | 8 |
| async refresh | VLLM_EDGE_LORA_ASYNC_REFRESH=1 |
| requests | 16 |
| request rate | 2 req/s |
| max tokens | 8 |
| warm/cold | fresh server, includes first cache seeds |

## Serving 结果

| metric | value |
|---|---:|
| completed | 16 |
| failed | 0 |
| mean_ttft_ms | 100.96 |
| p95_ttft_ms | 289.80 |
| mean_tpot_ms | 3.63 |
| p95_tpot_ms | 5.09 |
| mean_e2e_ms | 126.39 |
| p95_e2e_ms | 323.01 |
| slo_attainment | 0.81 |
| throughput_req_s | 2.65 |

## Provider trace

| metric | value |
|---|---:|
| trace_rows | 13 |
| real_foreground | 3 |
| reuse_foreground | 9 |
| background_completed | 1 |
| async_started | 1 |
| async_pending | 0 |
| provider_rtt_real_p95 | 277.66 |
| provider_rtt_background_p95 | 231.65 |

Refresh reasons:
- `cache_miss`: 1
- `reuse`: 8
- `shape_device_dtype_mismatch`: 2
- `async_refresh_started`: 1
- `async_refresh_completed`: 1

Cache keys:
- `[[24, 4096], "cuda:0", "torch.bfloat16"]`: 2
- `[[16, 4096], "cuda:0", "torch.bfloat16"]`: 8
- `[[2, 4096], "cuda:0", "torch.bfloat16"]`: 2
- `null`: 1

## 结论

- provider 内置 async refresh 在完整 OpenAI serving path 中真实启动并完成：`async_started=1`，`background_completed=1`，`async_pending=0`。
- 分桶 cache 修复后，serving 中不同 output shape 可以分别缓存；仍有新 shape 首次 cache seed，但后续同 shape 可复用。
- 本次 p95 TPOT 为 5.09 ms，显著低于旧 sync N=1 的 905.02 ms 和 sync/stale N=4 serving smoke 的 7.07 ms；但该对比 workload 不完全同口径，后续还需 N=8 async vs N=8 sync 的同 server A/B。
