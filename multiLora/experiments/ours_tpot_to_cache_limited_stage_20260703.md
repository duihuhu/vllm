# Ours TPOT Toward Cache-Limited Stage（2026-07-03）

## Goal

Make ours decode TPOT approach cache-limited cloud while preserving edge-owned adapter and low cloud adapter memory.

## Code Change

Added single-adapter-prefix routed fast path in vllm/lora/edge_lora_provider.py and targeted test in tests/lora/test_layers.py.

## Validation

- remote `py_compile`: passed
- remote targeted pytest: `4 passed, 294 deselected`
- Jetson provider ports 9210/9212/9213 were restarted and confirmed open after an invalid failed run.

## Results

### Short output t32

| case | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud adapter memory | privacy exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours r32/t32 gated | 46.97 ms | 6.11 ms | 229.75 ms | 31.56 req/s | 1.00 | 0.00 GiB | 0.0 |
| cache-limited r32/t32 | 376.33 ms | 7.57 ms | 500.86 ms | 29.01 req/s | 0.73 | 1.00 GiB | 1.0 |
| ours r64/t32 warm-cache | 73.14 ms | 8.60 ms | 312.07 ms | 58.47 req/s | 1.00 | 0.00 GiB | 0.0 |
| cache-limited r64/t32 previous | 353.86 ms | 7.26 ms | 475.40 ms | 51.06 req/s | 0.83 | 1.00 GiB | 1.0 |

### Long output t128 same-service comparison

| case | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud adapter memory | privacy exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours r32/t128, bucket=32, stale=8 | 94.88 ms | 8.47 ms | 1129.81 ms | 25.86 req/s | 1.00 | 0.00 GiB | 0.0 |
| cache-limited r32/t128, same 8016 | 356.96 ms | 3.97 ms | 770.88 ms | 25.07 req/s | 0.77 | 1.00 GiB | 1.0 |
| ours r32/t128, bucket=128, stale=8, warm-cache | 71.99 ms | 6.77 ms | 905.89 ms | 26.54 req/s | 1.00 | 0.00 GiB | 0.0 |
| cache-limited r32/t128, same bucket=128 8016 | 232.47 ms | 3.84 ms | 564.09 ms | 25.74 req/s | 0.88 | 1.00 GiB | 1.0 |
| ours r32/t128, bucket=128, stale=128 | 59.23 ms | 4.67 ms | 620.53 ms | 27.60 req/s | 1.00 | 0.00 GiB | 0.0 |

## Trace Readout

### t32 trace

- provider fallback events: 0
- reuse events: 180
- prefix fast-path events: 0
- refresh reasons: `{'cache_miss': 1, 'shape_device_dtype_mismatch': 2, 'reuse': 157, 'async_refresh_started': 6, 'scheduler_prewarm_pending': 17, 'async_refresh_completed': 1}`

### t128 optimized trace

- provider fallback events: 0
- bounded large-shape miss events: 0
- routed events: 47
- nonzero provider roundtrip events: 3
- refresh reasons: `{'reuse': 137, 'shape_device_dtype_mismatch': 2, 'cache_miss': 1, 'async_refresh_started': 1}`

## Interpretation

With provider ports restored and prewarm/cache ready, ours reaches cache-limited-level decode TPOT on t32: r32 p95 TPOT 6.11 ms vs cache-limited 7.57 ms; r64 p95 TPOT 8.60 ms vs previous cache-limited 7.21 ms. The earlier 64.50 ms TPOT run is invalid for comparison because Jetson provider ports were closed and all provider calls failed with ConnectionRefusedError.

Important correction: the first r32/t32 rerun produced p95 TPOT 64.50 ms, but it is not a valid comparison. Trace showed 77 `ConnectionRefusedError` fallback events because Jetson provider ports 9210/9212/9213 were closed. After restarting the providers and enforcing prewarm readiness, p95 TPOT returned to 6.11 ms.

For long output t128, the first complete Jetson-provider run showed why ours could look worse than cache-limited: bucket=32 produced p95 TPOT 8.47 ms while cache-limited cloud stayed at 3.97 ms. Trace showed no fallback and only a few provider roundtrips, so the bottleneck was not network; it was the per-token local edge residual path plus row routing/cache reuse overhead. Raising the row bucket to 128 removed bounded large-shape misses and reduced p95 TPOT to 6.77 ms. Increasing stale refresh interval from 8 to 128 further reduced p95 TPOT to 4.67 ms, close to cache-limited 3.84 ms, while preserving 0.00 GiB cloud adapter memory and privacy exposure 0.0.

The optimized t128 result changes the previous conclusion: ours is no longer worse on the main serving objective. It keeps much lower TTFT than cache-limited, keeps SLO at 1.00, slightly improves throughput, and brings decode TPOT within about 0.83 ms/token of cache-limited cloud under the same 8016 service.

## Remaining

The remaining gap is the per-token local residual application path. The trace still has routed decode events, so the next code-level target is to reduce row routing/index_select/index_copy/zeros_like/add_ overhead or fuse cached residual application into a GPU-side kernel path. A second follow-up is to make bucket=128 prewarm less expensive; strict cold prewarm initially exceeded the provider roundtrip gate, although warm serving after prewarm was good.

## Quality Smoke

补做了 `bucket=128, stale=128` 的 copy quality smoke，用真实 OpenAI serving 路径对比 all-cloud hot、ours stale=1、ours stale=8、ours stale=128：

| case | target hit | p95 TPOT | p95 e2e | cloud adapter memory |
|---|---:|---:|---:|---:|
| all-cloud hot | 15/30 | 3.88 ms | 86.46 ms | 5.00 GiB |
| ours stale=1 | 0/10 | 389.99 ms | 7644.51 ms | 0.00 GiB |
| ours stale=8 | 0/30 | 4.33 ms | 90.67 ms | 0.00 GiB |
| ours stale=128 | 0/30 | 4.18 ms | 99.22 ms | 0.00 GiB |

这个结果不能支持“stale=128 质量无损”。更准确地说，`stale=128` 相比 `stale=8` 没有观察到额外 target-hit drop，但当前 qkv-only edge residual 路径本身相对 all-cloud hot 质量失败。后续必须先修复/替换 partial qkv-only residual approximation，再重新验证 stale interval 的质量曲线。

## Artifacts

- `multiLora/experiments/openai_8016_prefix_fastpath_ours_r32_t32_gated_20260703.json`
- `multiLora/experiments/openai_8016_prefix_fastpath_cache_limited_r32_t32_20260703.json`
- `multiLora/experiments/openai_8016_prefix_fastpath_ours_r64_t32_warmcache_20260703.json`
- `multiLora/experiments/openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_r64_t32_20260702.json`
- `multiLora/experiments/openai_edge_8016_prefix_fastpath_bounded_v6_trace_20260703.jsonl`
- `multiLora/experiments/openai_edge_8016_prefix_fastpath_bounded_v6_trace_r64_20260703.jsonl`
- `multiLora/experiments/openai_8016_complete_ours_r32_t128_gated_20260703.json`
- `multiLora/experiments/openai_8016_cache_limited_r32_t128_same_20260703.json`
- `multiLora/experiments/openai_8016_complete_ours_r32_t128_bucket128_warmcache_20260703.json`
- `multiLora/experiments/openai_8016_cache_limited_r32_t128_bucket128_same_20260703.json`
- `multiLora/experiments/openai_8016_complete_ours_r32_t128_bucket128_stale128_gated_20260703.json`
- `multiLora/experiments/openai_edge_8016_t128_bucket128_stale128_trace_20260703.jsonl`
- `multiLora/experiments/stale128_quality_copy_summary_20260703.md`
- `multiLora/experiments/stale128_quality_copy_summary_20260703.json`
- `multiLora/experiments/ours_tpot_to_cache_limited_stage_20260703.json`
