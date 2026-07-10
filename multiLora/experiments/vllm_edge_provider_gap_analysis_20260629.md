# Edge Provider Gap Analysis

## Why This Matters

这份分析把真实 edge request-rate bridge 的 3 秒级 p95 拆开，判断它到底是 Jetson LoRA compute 慢，还是当前 provider/RPC 同步路径太细。

## Same-Harness Modes

| mode | p95 TTFT | p95 TPOT | throughput | SLO |
|---|---:|---:|---:|---:|
| base_only | 162.52 ms | 81.26 ms | 2.71 req/s | 1.000 |
| local_lora | 290.74 ms | 145.37 ms | 2.49 req/s | 0.500 |
| edge_residual | 3654.42 ms | 1827.21 ms | 0.81 req/s | 0.000 |

## Formal Provider Trace

Total trace rows=36；warmup rows=12；formal rows=24；formal batches=2；每个 batch 3 个 step，每步 4 个 module call。

| metric | value |
|---|---:|
| edge - local p95 TTFT gap | 3363.68 ms |
| formal provider roundtrip sum | 5245.03 ms |
| max formal batch provider RTT | 3313.47 ms |
| formal provider compute sum | 12.54 ms |
| max formal batch compute | 6.42 ms |
| max batch provider RTT / edge-local gap | 0.985x |
| provider compute / provider RTT | 0.0019 |
| request payload | 0.309 MiB |
| response payload | 0.432 MiB |

## By Formal Batch

| batch | steps | provider RTT | compute | max step RTT |
|---|---:|---:|---:|---:|
| 0 | 3 | 1931.56 ms | 6.12 ms | 1133.76 ms |
| 1 | 3 | 3313.47 ms | 6.42 ms | 1782.91 ms |

## By Module

| module | calls | sum RTT | mean RTT | p95 RTT | compute | req MiB | resp MiB | dtype |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| down_proj | 6 | 1857.79 ms | 309.63 ms | 509.80 ms | 3.11 ms | 0.205 | 0.070 | fp16 |
| gate_up_proj | 6 | 1714.72 ms | 285.79 ms | 636.30 ms | 3.02 ms | 0.034 | 0.206 | int8 |
| o_proj | 6 | 875.74 ms | 145.96 ms | 350.60 ms | 3.09 ms | 0.034 | 0.018 | int4 |
| qkv_proj | 6 | 796.79 ms | 132.80 ms | 339.96 ms | 3.33 ms | 0.034 | 0.138 | int8 |

## Grouped/Fused Target Projection

使用已有 Jetson CUDA grouped replay 的 b8 anchor：mean RTT=71.45 ms，p95 RTT=115.90 ms。若把每个 batch 的每个 decode/prefill step 中四个 module call 合成一次 grouped provider operation，则 p95 对应的慢 batch provider time 粗略投影为：

| projection | value |
|---|---:|
| current max-batch provider RTT | 3313.47 ms |
| grouped provider time, mean anchor | 214.35 ms |
| grouped provider time, p95 anchor | 347.69 ms |
| projected edge p95 TTFT, mean anchor | 505.09 ms |
| projected edge p95 TTFT, p95 anchor | 638.43 ms |

## Reading

当前 3 秒级 edge p95 主要由 provider/RPC roundtrip 解释；正式阶段最慢 batch 的 provider RTT 为 3313.47 ms，compute 只有 6.42 ms。
这说明下一步不能继续只优化 Jetson GEMM，而要减少串行 provider 同步点：grouped provider、serving-level batching、fused resident worker 或把 grouped cost anchor 接入 weak-scenario scheduler。
同时，grouped 投影仍未达到最终 100-200 ms 级目标，因此 grouped 是必要但不充分；最终还需要更深的 serving-level overlap/cache/batch 调度。
