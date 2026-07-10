# Objective Evidence Audit

目标：通过 partial/mixed/cache/batch scheduler 逼近 all-cloud hot-cache，并在 cache-limited、large-catalog、hot/cold switching 等 all-cloud 弱点场景中达到或超过 all-cloud，同时保留 edge-owned adapter 的隐私和部署优势。

## Headline

| scenario | all-cloud hot-cache | all-cloud cache-limited | ours edge prefetch | ours edge limited |
|---|---:|---:|---:|---:|
| A100 hot-cold p95 TTFT | 749.92 ms | 480.75 ms | 118.00 ms | 143.22 ms |
| A100 hot-cold p99 TTFT | 857.45 ms | 538.80 ms | 125.41 ms | 145.46 ms |
| SLO attainment | 0.512 | 0.463 | 1.000 | 1.000 |
| privacy exposure | 1.0 | 1.0 | 0.0 | 0.0 |

## Requirement Audit

| requirement | status | evidence | boundary |
|---|---|---|---|
| 多 adapter 数量 10/50/100 | covered_by_real_serving_and_trace_suite | real serving covers adapter_counts=[10, 50, 100]; trace suite covers 10/50/100 x 4 arrival rates. | real serving adapters are logical aliases over three downloaded Qwen3 animal LoRAs; not a distinct-adapter quality benchmark. |
| adapter 请求分布 Zipf / hot-cold | covered | Zipf alpha=1.1 in request-rate sweeps; hot-cold covered by real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json. | hot-cold only has real serving summary for A100/R10. |
| 并发请求 request-rate sweep | covered_by_real_serving_and_trace_suite | real serving rates=[2.0, 6.0, 10.0]; trace suite rates=[2.0, 4.0, 8.0, 16.0]. | real serving rates are 2/6/10 for A10 and 6/10 for A50/A100; trace suite extends to 16. |
| cloud LoRA cache 限制 | covered | real serving uses slots=2 for A10 and slots=8 for A50/A100; hot-cold A100 cache-limited cloud hit rate=0.475, load events=42. | cloud cache load path measured through current vLLM APIs. |
| our edge cache/prefetch | covered_as_cost_injection_simulation | edge prefetch p95 TTFT=118.00 ms, edge cache-limited p95 TTFT=143.22 ms; edge memory=1.5625 GiB for 100 resident adapters. | edge cache/prefetch rows are simulated from measured cost anchors while requests still use cloud base-model serving. |
| 指标 TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy | covered_in_summaries | real serving rows include p95/p99 TTFT, p95/p99 TPOT, throughput_req_s, SLO attainment, cache/load events, memory, and privacy_exposure. | energy/power is not yet included in the objective table; quality metrics are handled by separate LoRA quality ablations. |
| our 接近或超过 all-cloud | partially_proven_for_weak_scenarios | A100 hot-cold edge prefetch p95 TTFT is 118.00 ms vs all-cloud hot-cache 749.92 ms and cache-limited 480.75 ms; privacy exposure drops from 1.0 to 0.0. Trace suite optimized target wins p95 against cache-limited cloud in 12/12 scenarios under 100 ms cloud load, and 12/12 under 500 ms cloud load. | Final production proof is not complete: real online Jetson residual serving has passed smoke/repeated-generate, but full 10/50/100 request-rate serving still uses placeholder/cost-injection rows. |

## Paper-Facing Table

Main proof table: `multiLora/experiments/weak_scenario_main_proof_table_20260629.md`.

## Current Blocker

The claim is strong for designed cloud-weakness baselines and cost-anchored edge cache/prefetch, but not yet final for full production real-residual request-rate serving. Recent worker probes show naive parallel/proxy/C++ coalescing do not improve latency, so the next proof path should prioritize serving-level cache/batch scheduler evaluation with grouped-cost anchors or a deeper fused resident worker.
