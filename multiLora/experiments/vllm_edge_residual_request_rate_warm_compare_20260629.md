# Edge Residual Request-Rate Warm Compare

## Results

| run | requests | warmup batches | p95 TTFT | p95 TPOT | throughput | SLO | provider compute | mean provider call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold bridge | 2 | 0 | 3007.22 ms | 1503.61 ms | 0.62 req/s | 0.000 | 12.31 ms | 1.03 ms |
| warm bridge | 4 | 1 | 3654.42 ms | 1827.21 ms | 0.81 req/s | 0.000 | 19.21 ms | 0.53 ms |

## Reading

- warmup 后正式请求仍然是 2.30-3.65 s 级别，不是单纯首次 LoRA/Triton JIT 导致。
- warm run 的 provider compute 总和为 19.21 ms，mean provider call 只有 0.53 ms。
- 因此真实 request-rate path 的瓶颈仍在 vLLM eager/in-process generate、RPC/同步、未 grouped 的 provider 调用和缺少 serving-level batching。
- 这个结果强化了下一步方向：不要继续只优化 Jetson GEMM；要做 grouped/fused resident worker 或 serving-level scheduler batching。

## Boundary

这里的 TTFT 是 in-process `LLM.generate` micro-batch 近似指标，不是 OpenAI streaming server 的真实 TTFT；它用于 bridge production proof 缺口，而不是最终性能 claim。
