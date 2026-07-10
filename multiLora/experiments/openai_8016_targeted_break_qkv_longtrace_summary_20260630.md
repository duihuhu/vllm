# 8016 Targeted-break QKV Long Trace Summary（2026-06-30）

## Scope

这次 run 用同一个 8016 graph-safe targeted-break qkv-only production path，清空 trace 后跑 24 requests、2 req/s、2 decode tokens，用于替换此前只有 5 条 provider trace 的 anchor。

## Serving summary

| metric | value |
|---|---:|
| requests completed/failed | 24 / 0 |
| p95 TTFT | 2116.78 ms |
| p99 TTFT | 2169.56 ms |
| p95 TPOT | 444.70 ms |
| p99 TPOT | 852.40 ms |
| throughput | 2.66 req/s |
| SLO | 0.250 |

## Provider trace

| metric | value |
|---|---:|
| provider calls | 16 |
| mean RTT | 334.01 ms |
| p50 RTT | 231.07 ms |
| p95 RTT | 966.58 ms |
| p99 RTT | 985.53 ms |
| min/max RTT | 58.32 / 990.27 ms |
| mean provider compute | 0.57 ms |
| mean request payload | 14.93 KiB |
| mean response payload | 59.72 KiB |

## Reading

- provider compute 仍小于 1 ms，tail 来自 provider RTT / serving path，而不是 Jetson LoRA GEMM。
- 16 条 provider trace 比之前 5 条更稳，p95 RTT 为 966.58 ms，p99 RTT 为 985.53 ms；比旧 p95 anchor 496.61 ms 更保守。
- 这说明后续 proof 应优先使用 longtrace anchor 做保守版本，旧 5-call anchor 只能作为早期 smoke。
