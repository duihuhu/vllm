# CUDA Worker Multi-Connection Summary

本次改动解决之前 Jetson CUDA worker 每个连接结束后退出的问题。新增 `--max-connections` 参数，默认仍为 1；设置为 0 可持续接受连接。

## Protocol Smoke

| metric | value |
|---|---:|
| connections | 2 |
| requests per connection | 3 |
| total requests | 6 |
| mean RTT | 76.74 ms |
| p95 RTT | 177.19 ms |
| mean compute | 0.75 ms |

## Real-Weight vLLM Second Connection

| metric | value |
|---|---:|
| status | pass |
| provider trace rows | 20 |
| expected provider calls | 20 |
| validation errors | 0 |

## Worker Logs

| module | accepted | closed | server closed | real weights |
|---|---:|---:|---:|---:|
| qkv_proj | 2 | 2 | true | true |
| o_proj | 2 | 2 | true | true |
| gate_up_proj | 2 | 2 | true | true |
| down_proj | 2 | 2 | true | true |

## Claim Boundary

This proves the CUDA worker no longer needs to be restarted after each client connection and that real-weight vLLM residual smoke can pass on a second connection. It is a necessary step toward request-rate serving, but not yet the full 10/50/100-adapter hybrid serving benchmark.
