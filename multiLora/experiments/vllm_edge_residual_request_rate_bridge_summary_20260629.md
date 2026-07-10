# Edge Residual Request-Rate Bridge Summary

## What Ran

| item | value |
|---|---:|
| status | pass |
| requests | 2 |
| request rate | 2.0 req/s |
| micro-batch size | 2 |
| max tokens | 2 |
| provider trace rows | 12 |

## Request Metrics

| metric | value |
|---|---:|
| p95 TTFT | 3007.22 ms |
| p99 TTFT | 3007.22 ms |
| p95 TPOT | 1503.61 ms |
| throughput | 0.62 req/s |
| SLO attainment | 0.000 |

## Provider Metrics

| metric | value |
|---|---:|
| provider calls | 12 |
| server compute | 12.31 ms |
| mean provider compute | 1.03 ms |
| p95 provider compute | 2.00 ms |
| activation bytes | 147492 |
| delta bytes | 204836 |

## Interpretation

- 这是第一条带 request-rate 口径的真实 vLLM forward -> Jetson real-weight residual bridge。
- provider validation 已通过：四个 layer0 runtime modules 都被调用，wire dtype 分别为 qkv/gate_up INT8、o_proj INT4、down_proj FP16。
- 当前 p95 TTFT 约 3.0 s，SLO 为 0，不能支持最终性能 claim。
- Jetson provider compute 总和只有 12.31 ms，说明瓶颈主要不在 Jetson GEMM，而在当前 in-process eager path、RPC/同步、缺少 serving-level grouped batching。

## Boundary

Real vLLM forward path with Jetson residual provider, but run in-process with micro-batches. It is a bridge toward OpenAI serving request-rate proof, not the final production server result.

## Repro Notes

- 5090 需要选择空闲 GPU，例如 `CUDA_VISIBLE_DEVICES=1`。
- 当前 RTX 5090/CUDA 组合需要 `VLLM_USE_FLASHINFER_SAMPLER=0`。
- Jetson 需要 9210-9213 四个 real-weight worker 常驻。
