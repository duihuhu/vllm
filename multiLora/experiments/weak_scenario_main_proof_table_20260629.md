# Weak-Scenario Main Proof Table

这张表面向论文/汇报主结果：把真实 serving、cost-anchored ours、trace-level suite 分开标注，避免把 projection 写成 production proof。

## Main Rows

| scenario | evidence | cloud hot p95 | cloud limited p95 | ours p95 | delta vs limited | SLO hot/limited/ours | cloud LoRAs hot/limited/ours | privacy cloud/ours | boundary |
|---|---|---:|---:|---:|---:|---|---|---|---|
| Zipf A10 R10 | real serving, ours placeholder | 46.34 | 375.30 | 44.58 | -330.72 | 1.000/0.483/1.000 | 10/2/0 | 1.0/0.0 | Ours is base-serving placeholder; useful for cloud-resident-LoRA and cache stress, not final real residual serving. |
| Zipf A50 R10 | real serving, ours placeholder | 233.44 | 358.23 | 43.82 | -314.41 | 0.938/0.637/1.000 | 50/8/0 | 1.0/0.0 | Ours is base-serving placeholder; useful for cloud-resident-LoRA and cache stress, not final real residual serving. |
| Zipf A100 R10 | real serving, ours placeholder | 541.51 | 366.52 | 45.15 | -321.37 | 0.388/0.600/1.000 | 100/8/0 | 1.0/0.0 | Ours is base-serving placeholder; useful for cloud-resident-LoRA and cache stress, not final real residual serving. |
| Hot-cold A100 R10 edge prefetch | real serving + cost-anchored edge simulation | 749.92 | 480.75 | 118.00 | -362.75 | 0.512/0.463/1.000 | 100/8/0 | 1.0/0.0 | Edge cache/load and edge residual are simulated from measured cost evidence while requests still use cloud base-model serving. |
| Hot-cold A100 R10 edge limited | real serving + cost-anchored edge simulation | 749.92 | 480.75 | 143.22 | -337.53 | 0.512/0.463/1.000 | 100/8/0 | 1.0/0.0 | Edge cache/load and edge residual are simulated from measured cost evidence while requests still use cloud base-model serving. |

## Trace-Level Suite

| case | evidence | p95 wins | SLO wins | mean p95 delta | worst p95 delta | privacy delta | boundary |
|---|---|---:|---:|---:|---:|---:|---|
| optimized_target_cloudw4_cloudload100 | trace-level proxy suite | 12/12 | 3/12 | -28.55 | -28.55 | -1.0 | This is a trace-level proxy suite, not the final production vLLM request-rate benchmark. |
| optimized_target_cloudw4_cloudload500 | trace-level proxy suite | 12/12 | 12/12 | -428.55 | -428.55 | -1.0 | This is a trace-level proxy suite, not the final production vLLM request-rate benchmark. |
| optimized_target_cloudw4_measured_load | trace-level proxy suite | 12/12 | 12/12 | -5844.91 | -5844.91 | -1.0 | This is a trace-level proxy suite, not the final production vLLM request-rate benchmark. |

## Takeaway

The strongest paper-facing claim today is that, under designed cloud-weakness scenarios, cost-anchored edge-owned adapter caching plus partial/mixed/cache/batch scheduling can approach all-cloud hot-cache performance and beat cache-limited all-cloud while eliminating cloud adapter privacy exposure. The remaining gap is full production real-residual request-rate serving.
