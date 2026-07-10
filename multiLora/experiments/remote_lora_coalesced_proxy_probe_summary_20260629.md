# Coalesced Proxy Probe Summary

The proxy accepts one external frame carrying qkv/o/gate_up/down subrequests, forwards them to local Jetson CUDA workers, and returns one grouped response. This validates the protocol shape but still keeps four local socket calls.

| rows | direct mean wall | proxy mean wall | speedup | direct p95 wall | proxy p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 463.88 ms | 538.57 ms | 0.861x | 688.04 ms | 747.38 ms |
| 23 | 4106.76 ms | 4148.58 ms | 0.990x | 4520.26 ms | 4354.60 ms |

## Projection Context

| metric | value |
|---|---:|
| current provider calls / round | 20 |
| coalesced target calls / round | 5 |
| current edge repeated mean | 6276.36 ms |
| projected b8 grouped mean | 727.76 ms |

## Conclusion

The Python coalesced proxy validates the one-external-frame/multi-module protocol shape, but it does not improve mean wall time because it still performs four local socket forwards inside Jetson. Rows=3 is slower than direct remote sequential, and rows=23 is roughly tied with a slightly better p95. The next implementation should move coalescing into the C++/CUDA worker itself instead of using a Python proxy.
