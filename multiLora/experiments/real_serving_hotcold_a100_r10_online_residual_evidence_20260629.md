# Hot/Cold 100-Adapter Online Residual Evidence Bridge

这份文件把三类证据放在一起：真实 all-cloud 弱点场景、ours edge cache/cost 对比，以及真实 online Jetson residual smoke。它的目的是收紧 claim 边界，而不是把 smoke 包装成完整 request-rate serving。

## Serving Baseline

| mode | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cloud LoRAs | edge LoRAs | cloud memory | edge memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 51.2% | 100 | 0 | 3.56 GiB | 0.00 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 46.2% | 8 | 0 | 2.12 GiB | 0.00 GiB | 1.0 |
| ours edge prefetch-all | 118.00 ms | 125.41 ms | 4.55 ms | 100.0% | 0 | 100 | 2.00 GiB | 1.56 GiB | 0.0 |
| ours edge cache-limited | 143.22 ms | 145.46 ms | 4.32 ms | 100.0% | 0 | 8 | 2.00 GiB | 0.12 GiB | 0.0 |

## Online Residual Smoke

| metric | value |
|---|---:|
| status | pass |
| prompts | 3 |
| max decode tokens | 4 |
| provider trace rows | 20 |
| expected provider calls | 20 |
| total server compute | 16.85 ms |
| prefill four-module compute | 8.28 ms |
| mean decode four-module compute | 2.14 ms |
| p95 decode four-module compute | 2.33 ms |
| total activation bytes | 294972 |
| total delta bytes | 409660 |

20 次 provider call 来自 `(1 prefill + 4 decode) * 4 modules`。这证明真实 vLLM forward 已经通过 scheduler-owned metadata 调到 Jetson CUDA real-weight workers，并且 mixed wire/torch_cuda codec 生效。

## Claim Boundary

The current evidence supports that our design can approach or beat all-cloud in 100-adapter hot/cold weak scenarios under measured-cost edge residual/cache assumptions, and that the real online residual path works at smoke scale. It does not yet prove full request-rate hybrid serving with real residual workers.

## Requirement Status

| requirement | status | evidence |
|---|---|---|
| 10/50/100 adapter all-cloud weak scenarios | covered_for_serving_baselines | Zipf sweeps for 10/50/100 and hot/cold 100-adapter serving summaries exist. |
| cloud LoRA cache limit | covered | all-cloud cache-limited rows use cloud_cache_slots=8. |
| our edge cache/prefetch | measured_cost_simulation | edge prefetch-all and edge cache-limited rows inject measured optimized residual and Jetson adapter-load costs. |
| real online Jetson residual path | covered_as_smoke_not_request_rate | vLLM forward produced 20 provider-side trace rows for batched prefill + 4 decode steps over four layer0 modules. |
| full our request-rate benchmark with real residual | remaining | Current request-rate ours rows are placeholder/cost-injection; persistent multi-connection residual serving is still needed. |
