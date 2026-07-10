# Module RPC Parallelism Probe

This probe isolates qkv/o/gate_up/down worker RPC scheduling from the vLLM decode dependency chain. Workers use synthetic CUDA weights with the same module shapes and mixed wire dtypes as the layer0 Meow path.

| rows | sequential mean wall | parallel mean wall | speedup | sequential p95 wall | parallel p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 438.85 ms | 555.62 ms | 0.790x | 563.91 ms | 836.30 ms |
| 23 | 4051.10 ms | 4203.50 ms | 0.964x | 4478.19 ms | 4477.96 ms |

## Context

| metric | value |
|---|---:|
| local repeated generate mean | 370.51 ms |
| edge repeated generate mean | 6276.36 ms |
| provider roundtrip total | 29646.73 ms |
| provider roundtrip mean | 247.06 ms |
| edge total server compute | 67.94 ms |

## Conclusion

Direct parallel dispatch across qkv/o/gate_up/down module workers does not improve wall time in the current socket/overlay setup. Rows=3 is slower than sequential, and rows=23 is roughly tied but still slightly slower. This rules out naive module parallelism as the next end-to-end optimization and points to grouped/coalesced RPC: one scheduler/provider operation should pack multiple module segments, amortize request/response overhead, and reduce the number of round trips observed in the vLLM repeated-generate trace.
