# Coalesced RPC Projection

This projection uses the real repeated-generate provider trace and asks what happens if each step's qkv/o/gate_up/down RPCs are coalesced into one provider operation. It is a design target, not an implemented end-to-end result.

| metric | value |
|---|---:|
| current provider calls / round | 20 |
| coalesced target calls / round | 5 |
| roundtrip count reduction | 4.0x |
| batch=8 grouped anchor mean RTT | 71.45 ms |
| batch=8 grouped anchor p95 RTT | 115.90 ms |

## Generate Projection

| path | mean generate | p95 generate |
|---|---:|---:|
| local LoRA | 370.51 ms | 523.79 ms |
| current edge residual | 6276.36 ms | 8715.88 ms |
| projected coalesced, step max | 2510.78 ms | 2853.10 ms |
| projected coalesced, b8 grouped mean anchor | 727.76 ms | 881.05 ms |
| projected coalesced, b8 grouped p95 anchor | 949.99 ms | 1103.28 ms |

## Serving Context

| mode | p95 TTFT | privacy exposure |
|---|---:|---:|
| all-cloud hot-cache | 749.92 ms | 1.0 |
| all-cloud cache-limited | 480.75 ms | 1.0 |
| ours edge prefetch, b8 grouped anchor | 118.00 ms | 0.0 |
| ours edge cache-limited, b8 grouped anchor | 143.22 ms | 0.0 |

## Conclusion

The real repeated-generate path currently pays 20 provider round trips per round. A coalesced module RPC protocol would reduce that to 5 step-level calls for the same layer0 scope. Using the measured batch=8 grouped CUDA replay mean RTT as an anchor, the estimated repeated-generate mean falls close to local-LoRA latency plus about 357 ms of edge residual communication. This is a design target, not an implemented end-to-end result; cross-module coalescing still needs a real provider protocol because qkv/o/gate_up/down have different shapes and ranks.
