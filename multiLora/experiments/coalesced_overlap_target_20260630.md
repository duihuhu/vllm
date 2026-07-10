# Coalesced/Overlap Target（2026-06-30）

这张表把 grouped/coalesced provider 之后还需要多少 overlap/hiding 量化出来。它回答：已有 grouped RTT anchor 要变成 40/20/10 ms effective residual，需要隐藏多少比例。

## Required Hiding

| anchor | measured RTT | target residual | required hidden | visible fraction |
|---|---:|---:|---:|---:|
| current_optimized_residual | 96.66 ms | 40.00 ms | 58.6% | 41.4% |
| current_optimized_residual | 96.66 ms | 20.00 ms | 79.3% | 20.7% |
| current_optimized_residual | 96.66 ms | 10.00 ms | 89.7% | 10.3% |
| b8_grouped_mean | 71.45 ms | 40.00 ms | 44.0% | 56.0% |
| b8_grouped_mean | 71.45 ms | 20.00 ms | 72.0% | 28.0% |
| b8_grouped_mean | 71.45 ms | 10.00 ms | 86.0% | 14.0% |
| b8_grouped_p95 | 115.90 ms | 40.00 ms | 65.5% | 34.5% |
| b8_grouped_p95 | 115.90 ms | 20.00 ms | 82.7% | 17.3% |
| b8_grouped_p95 | 115.90 ms | 10.00 ms | 91.4% | 8.6% |
| b16_grouped_mean | 101.01 ms | 40.00 ms | 60.4% | 39.6% |
| b16_grouped_mean | 101.01 ms | 20.00 ms | 80.2% | 19.8% |
| b16_grouped_mean | 101.01 ms | 10.00 ms | 90.1% | 9.9% |
| b16_grouped_p95 | 131.26 ms | 40.00 ms | 69.5% | 30.5% |
| b16_grouped_p95 | 131.26 ms | 20.00 ms | 84.8% | 15.2% |
| b16_grouped_p95 | 131.26 ms | 10.00 ms | 92.4% | 7.6% |
| b8_direct_stable_p95 | 65.30 ms | 40.00 ms | 38.7% | 61.3% |
| b8_direct_stable_p95 | 65.30 ms | 20.00 ms | 69.4% | 30.6% |
| b8_direct_stable_p95 | 65.30 ms | 10.00 ms | 84.7% | 15.3% |

## Negative Coalescing Evidence

| method | rows | direct mean | coalesced mean | speedup |
|---|---:|---:|---:|---:|
| python_coalesced_proxy | 3 | 463.88 ms | 538.57 ms | 0.861x |
| python_coalesced_proxy | 23 | 4106.76 ms | 4148.58 ms | 0.990x |
| cxx_coalesced_worker | 3 | 486.02 ms | 556.72 ms | 0.873x |
| cxx_coalesced_worker | 23 | 4086.02 ms | 4223.28 ms | 0.967x |
| cxx_coalesced_buffer_pool | 3 | 473.03 ms | 575.19 ms | 0.822x |
| cxx_coalesced_buffer_pool | 23 | 4094.68 ms | 4167.50 ms | 0.983x |

## Projection Context

| item | value |
|---|---:|
| roundtrip count reduction target | 4.0x |
| current edge repeated-generate mean | 6276.36 ms |
| projected b8 grouped mean generate | 727.76 ms |
| projected b8 grouped p95-anchor generate | 949.99 ms |

## 读法

- 只把外部 frame 合并不够：Python proxy、C++ coalesced worker、buffer-pool variant 的 speedup 都小于 1。
- b8 grouped mean 71.45 ms 要进 40 ms，需要隐藏 44.0%；要进 20 ms，需要隐藏 72.0%；要进 10 ms，需要隐藏 86.0%。
- b16 grouped p95 131.26 ms 要进 20 ms，需要隐藏 84.8%；要进 10 ms，需要隐藏 92.4%。
- 因此下一步不是重复普通 coalescing，而是 fused/co-scheduled resident worker，或者在 serving scheduler 中把 provider latency overlap 到 decode/queue 中。
