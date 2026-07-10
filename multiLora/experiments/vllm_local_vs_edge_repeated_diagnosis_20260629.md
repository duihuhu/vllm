# Local vs Edge Repeated Generate Diagnosis

| metric | local LoRA | edge residual |
|---|---:|---:|
| mean generate | 370.51 ms | 6276.36 ms |
| p95 generate | 523.79 ms | 8715.88 ms |
| throughput rounds/s | 2.699 | 0.159 |

## Edge RPC Breakdown

| metric | value |
|---|---:|
| provider calls | 120 |
| provider roundtrip total | 29646.73 ms |
| provider roundtrip mean | 247.06 ms |
| provider roundtrip p95 | 960.58 ms |
| provider roundtrip p99 | 1328.27 ms |
| provider roundtrip max | 1425.64 ms |
| edge total server compute | 67.94 ms |

## Per Round

| round | local generate | edge generate | RPC sum | server compute | provider calls |
|---:|---:|---:|---:|---:|---:|
| 0 | 573.13 ms | 5880.05 ms | 4573.49 ms | 16.37 ms | 20 |
| 1 | 375.79 ms | 5481.57 ms | 4941.59 ms | 10.15 ms | 20 |
| 2 | 322.08 ms | 5791.79 ms | 5262.44 ms | 10.10 ms | 20 |
| 3 | 318.90 ms | 9604.20 ms | 5117.78 ms | 10.33 ms | 20 |
| 4 | 311.79 ms | 4849.62 ms | 4271.40 ms | 10.43 ms | 20 |
| 5 | 321.36 ms | 6050.93 ms | 5480.03 ms | 10.55 ms | 20 |

## Diagnosis

Local LoRA repeated generate is sub-second, while edge residual repeated generate is multi-second. The edge provider RPC roundtrip sum accounts for most of the edge generate latency, whereas Jetson server compute is about 10 ms per steady round. The next optimization should reduce serial fine-grained RPCs by grouping module calls, parallelizing providers, or moving toward a serving-level batched scheduler.
