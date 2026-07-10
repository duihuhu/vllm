# Scheduler Component Ablation (2026-06-29)

## Purpose

这份表专门回答：为什么最终系统需要 partial/mixed/cache/batch scheduler，而不是只把 LoRA 放到 Jetson。它把不同证据源分开标注，用于支撑机制设计，不把 proxy 误写成 production proof。

## Deployment Anchor

| scenario | cloud cache-limited p95 | ours edge-limited p95 | ours edge-prefetch p95 | SLO cloud-limited/edge-limited/prefetch | privacy cloud/ours |
|---|---:|---:|---:|---|---|
| A100 hot/cold R10 | 480.75 ms | 143.22 ms | 118.00 ms | 0.463/1.000/1.000 | 1.0/0.0 |

## Component Evidence

| component | evidence | before | after | main effect | boundary |
|---|---|---|---|---|---|
| partial placement | real-block trace proxy | full INT8 remote p95 1659.70 ms, wire 14.28 MiB | partial INT8 k8 p95 348.49 ms, wire 3.17 MiB | p95 -1311.21 ms; wire -77.8% | Trace-level real-adapter block cost; not full serving. |
| mixed precision policy | CUDA-cost scheduler proxy | dynamic INT8-wire p95 216.08 ms, bytes 0.17 MiB | dynamic mixed-wire p95 216.08 ms, bytes 0.16 MiB | bytes -5.0%; mean TTFT 1.43 ms | Mixed lowers bytes but naive segment execution does not improve SLO by itself; it needs grouped/fused backend. |
| edge adapter cache | workload cache scheduler proxy | no cache p95 463.30 ms, hit 0.000 | hot prefetch p95 317.84 ms, hit 0.530 | p95 -145.47 ms; SLO 0.000->0.441 | Proxy uses 1000 adapters and 512 MB synthetic adapter load; used only to isolate cache effect. |
| batch scheduler | workload cache scheduler proxy | batch1 hot prefetch p95 317.84 ms | batch4 hot prefetch p95 251.66 ms | p95 -66.18 ms; SLO 0.441->0.480 | Proxy isolates queue/batch effect, not vLLM serving. |
| grouped/fused mixed execution | Jetson CUDA replay | b8 naive mixed RTT 185.03 ms (p95 288.52) | b8 grouped mixed RTT 71.45 ms (p95 115.90) | mean RTT -113.58 ms; p95 -172.63 ms | Persistent CUDA replay; proves backend target, not full online serving with all layers. |
| edge prefetch vs limited edge cache | A100 hot/cold real serving + cost-anchored edge | edge limited p95 143.22 ms, edge mem 0.12 GiB | edge prefetch p95 118.00 ms, edge mem 1.56 GiB | p95 -25.22 ms; prefetch trades edge memory for lower tail | Edge cache/load and edge residual are simulated from measured cost evidence while requests still use cloud base-model serving. |

## Reading

- `partial placement` 是避免 full adapter remote residual 的第一步；full INT8 remote 在 trace proxy 中 p95 达到秒级。
- `mixed precision` 本身主要提供 quality/bytes tradeoff；如果 backend 仍是 naive segment execution，它不会自动改善 SLO。
- `cache/prefetch` 直接攻击 cloud/edge adapter load tail，是多 adapter 场景中最关键的系统状态。
- `batch/grouped execution` 降低 queue、RPC 和 segment overhead，是让 mixed precision 真正变成性能收益的实现条件。
- 当前 deployment anchor 已经说明 cost-anchored ours 能超过 cache-limited all-cloud；剩余证明是 production real-residual request-rate serving。

## Takeaway

No single knob proves the final goal alone. Partial placement removes full-adapter remote cost, mixed precision supplies a quality/bytes choice, cache/prefetch removes adapter-load tail, and batch/grouped execution reduces queue and RPC tail. The combined A100 hot/cold cost-anchored deployment beats cache-limited all-cloud on p95/SLO/privacy, but production real-residual request-rate serving remains the final missing proof.
