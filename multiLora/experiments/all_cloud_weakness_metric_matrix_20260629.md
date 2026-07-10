# All-Cloud Weakness Metric Matrix

## Scope

这张表专门覆盖目标里列出的指标：TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、adapter load/transfer cost 和 privacy boundary。

## Provider-Gap Summary

| scope | p95 TTFT delta vs cache-limited | p99 TTFT delta | ours p95 TPOT | throughput | SLO | cloud memory saved | adapter load events | p95 load path | privacy delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zipf mean anchor, 12 scenarios | -285.65 ms | -286.38 ms | 137.03 ms | 7.44 | 0.00 | 4.00 GiB | 0 | 0.00 ms | -1.0 |
| zipf p95 anchor, 12 scenarios | -152.31 ms | -153.04 ms | 181.47 ms | 7.44 | 0.00 | 4.00 GiB | 0 | 0.00 ms | -1.0 |
| hot/cold prefetch mean | -219.84 ms | -270.49 ms | 4.55 ms | 8.89 | n/a | 0.12 GiB | 0 | 0.00 ms | -1.0 |
| hot/cold edge-limited p95 | -61.28 ms | -117.10 ms | 4.32 ms | 8.86 | n/a | 0.12 GiB | 43 | 32.27 ms | -1.0 |

## Baseline Context

| scope | cloud limited p95 TTFT | cloud limited p99 TTFT | cloud limited p95 TPOT | cache hit | load events | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| zipf mean anchor baseline | 573.56 ms | 574.32 ms | 65.58 ms | 0.66 | 20447 | 10.45 GiB | 1.0 |
| zipf p95 anchor baseline | 573.56 ms | 574.32 ms | 65.58 ms | 0.66 | 20447 | 10.45 GiB | 1.0 |
| hot/cold baseline | 480.75 ms | 538.80 ms | 40.25 ms | 0.47 | 42 | 2.12 GiB | 1.0 |

## Reading

- p95/p99 TTFT：cloud miss=500 ms 的 Zipf suite 中，provider-gap mean/p95 两档都比 cache-limited cloud 快；hot/cold 中保守 p95 residual 也仍快。
- TPOT/SLO：provider-gap rows 的 TPOT/SLO 仍弱，说明后续必须做 serving-level overlap/batching，不能只靠 adapter cache。
- memory/load/privacy：ours 把 cloud-side adapter exposure 从 1.0 降到 0.0，adapter load events 从 cloud 侧移出；cloud memory 下降，但 edge 侧承担 adapter cache。
- boundary：Zipf rows 是 trace-level proxy；hot/cold rows 是 measured-cost projection；都不是最终 production real-residual request-rate。

## Takeaway

Provider-gap anchored results cover the requested metric surface: TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy. They show p95/p99 TTFT and privacy advantages in cloud-weakness settings, but SLO and TPOT still require serving-level overlap/batching.
