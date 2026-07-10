# Paper-ready Weak-scenario Evaluation Table（2026-06-30）

## Claim wording

**Safe claim.** In cloud cache-limited weak scenarios with large adapter catalogs and hot/cold shifts, edge-owned adapter scheduling can beat cache-limited all-cloud p95 while keeping cloud-side adapter exposure at 0.0. Conservative longtrace anchors show that the current mean path can win p95, but tail-robust SLO requires hiding roughly 90% of remote RTT through fused provider, batching, and serving overlap.

**Do not claim.** Current production system already beats unlimited hot-cache all-cloud or satisfies SLO without the optimized tail-hiding path.

Hot-cache gap details are separated in `hot_cache_gap_audit_20260630.md/json`. In short: optimized rows can beat cache-limited cloud; Zipf optimized 90% hidden still has about 212.76 ms p95 gap vs hot-cache cloud, so hot-cache should be treated as an upper-bound reference, not the main exceed baseline.

## Main Table

| scope | scenario | mode | p95 result | SLO result | p95 TTFT | p95 TPOT | privacy | evidence | claim |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Zipf cache grid | cloud miss=500 ms, slots cloud=8 edge=8 | current longtrace mean anchor | 12/12 wins | 0/12 wins | 523.68 ms | 399.59 ms | 0.0 | `production_targeted_8016_longtrace_anchor_proof_20260630.md` | mean path can beat cache-limited cloud p95, but not SLO |
| Zipf cache grid | cloud miss=500 ms, slots cloud=8 edge=8 | optimized 75% hidden long-p95 | 12/12 wins | 0/12 wins | 431.31 ms | 307.22 ms | 0.0 | `longtrace_optimized_scheduler_cache_grid_20260630.md` | target p95/SLO threshold under full Zipf grid |
| Zipf cache grid | cloud miss=500 ms, slots cloud=8 edge=8 | optimized 90% hidden long-p95 | 12/12 wins | 12/12 wins | 286.32 ms | 162.23 ms | 0.0 | `longtrace_optimized_scheduler_cache_grid_20260630.md` | target p95/SLO threshold under full Zipf grid |
| Hot/cold 100 adapters | A100 hot/cold, cloud slots=8 | ours hot/cold long-p95 75% hidden prefetch | -192.55 ms vs limited | p95<=200 proxy false | 288.19 ms | not recomputed | 0.0 | `hotcold_longtrace_optimized_20260630.md` | hot/cold optimized target |
| Hot/cold 100 adapters | A100 hot/cold, cloud slots=8 | ours hot/cold long-p95 90% hidden prefetch | -337.54 ms vs limited | p95<=200 proxy true | 143.21 ms | not recomputed | 0.0 | `hotcold_longtrace_optimized_20260630.md` | hot/cold optimized target |
| Hot/cold 100 adapters | A100 hot/cold, cloud slots=8 | ours hot/cold long-p95 90% hidden edge limited | -312.32 ms vs limited | p95<=200 proxy true | 168.43 ms | not recomputed | 0.0 | `hotcold_longtrace_optimized_20260630.md` | hot/cold optimized target |

## Reading

- 这张表不是替代所有实验日志，而是论文/汇报主表入口。
- p95 claim 与 SLO claim 要分开：75% hidden 主要支撑 p95，90% hidden 才开始支撑 SLO。
- hot-cache all-cloud 仍是 raw-performance upper bound；当前更稳妥的主 claim 是超过 cache-limited all-cloud weak scenario。
