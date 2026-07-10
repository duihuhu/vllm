# Request-Rate Mode Compare

## Same-Harness Results

| mode | p95 TTFT | p95 TPOT | throughput | SLO | provider calls | provider compute |
|---|---:|---:|---:|---:|---:|---:|
| base_only | 162.52 ms | 81.26 ms | 2.71 req/s | 1.000 | 0 | 0.00 ms |
| local_lora | 290.74 ms | 145.37 ms | 2.49 req/s | 0.500 | 0 | 0.00 ms |
| edge_residual | 3654.42 ms | 1827.21 ms | 0.81 req/s | 0.000 | 36 | 19.21 ms |

## Deltas

| comparison | p95 TTFT delta |
|---|---:|
| local LoRA - base | 128.22 ms |
| edge residual - local LoRA | 3363.68 ms |
| edge residual - base | 3491.90 ms |

## Reading

- 同一个 in-process request-rate harness 下，base/local LoRA 都是百毫秒级，不是 3 秒级。
- edge residual 比 local LoRA 慢 3363.68 ms，说明当前瓶颈主要来自 edge provider/RPC 同步路径。
- provider compute 总量只有 19.21 ms，因此继续优化 Jetson GEMM 不是主线；应做 grouped provider、serving-level batching 或 fused resident worker。
- 这个对照仍不是 production OpenAI streaming benchmark，但它把真实 edge path 的性能缺口定位得更准。
