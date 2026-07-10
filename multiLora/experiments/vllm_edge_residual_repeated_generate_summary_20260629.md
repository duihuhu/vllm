# Repeated Generate Edge Residual Summary

这个实验只初始化一次 vLLM engine，然后连续 6 轮调用 `generate`，每轮 3 个 prompts、4 个 decode tokens，并通过同一组 Jetson real-weight CUDA workers 执行 layer0 四个 LoRA runtime modules。

| metric | value |
|---|---:|
| status | pass |
| rounds | 6 |
| request interval | 0.2 s |
| provider trace rows | 120 |
| expected calls per round | 20 |
| mean generate | 5732.50 ms |
| p95 generate | 6123.29 ms |
| total server compute | 68.49 ms |
| steady mean generate, excluding first | 5796.98 ms |
| steady mean server compute, excluding first | 10.40 ms |

## Per Round

| round | generate | provider calls | server compute | activation bytes | delta bytes |
|---:|---:|---:|---:|---:|---:|
| 0 | 5410.11 ms | 20 | 16.50 ms | 294972 | 409660 |
| 1 | 5683.50 ms | 20 | 10.73 ms | 294972 | 409660 |
| 2 | 6243.46 ms | 20 | 10.45 ms | 294972 | 409660 |
| 3 | 5648.36 ms | 20 | 10.34 ms | 294972 | 409660 |
| 4 | 5762.79 ms | 20 | 10.31 ms | 294972 | 409660 |
| 5 | 5646.81 ms | 20 | 10.16 ms | 294972 | 409660 |

## Claim Boundary

This benchmark initializes one LLM engine and repeatedly calls generate with real Jetson residual workers. It proves repeated in-process requests can reuse the same worker connections and produce complete provider traces. It is not yet an OpenAI serving request-rate benchmark and should not be reported as TTFT/TPOT.
