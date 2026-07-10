# Approach/Exceed All-Cloud Proof

## 目标

这份文档只回答一个问题：our 是否已经在 all-cloud 弱点场景中接近或超过 all-cloud。这里把目标拆成两层：

- `exceed cache-limited cloud`：多 adapter、cloud cache 受限、adapter miss tail 明显时，our 的 p95/p99/SLO/memory/privacy 是否优于 cache-limited cloud。
- `approach hot-cache cloud`：相对 all-cloud hot-cache 这个理想上界，our 还差多少 ms，需要多少 serving-level overlap 才能把 gap 压到可接受范围。

## 覆盖面

| requirement | current coverage |
|---|---|
| adapter 数量 | 10/50/100 adapters |
| 请求分布 | Zipf alpha=1.2；A100 hot/cold switching |
| request-rate sweep | 2/4/8/16 req/s，每个 Zipf scenario 5000 requests |
| cloud cache limit | cloud cache slots=8 |
| our edge cache/prefetch | Zipf edge cache 常驻目标 adapter；hot/cold 有 prefetch-all 和 edge-limited 两类 |
| 指标 | TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、load cost、privacy |

## 结论一：超过 cache-limited cloud 的证据

| case | cloud load | p95 wins | SLO wins | p95 delta vs limited | p99 delta vs limited | p95 delta vs hot | ours p95 TPOT | throughput | cloud memory saved | cloud load events -> ours | privacy delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| provider_gap_mean_cloudload100 | 100 ms | 0/12 | 0/12 | 114.35 ms | 113.62 ms | 214.35 ms | 137.03 ms | 7.44 req/s | 4.00 GiB | 20447 -> 0 | -1.0 |
| provider_gap_mean_cloudload500 | 500 ms | 12/12 | 0/12 | -285.65 ms | -286.38 ms | 214.35 ms | 137.03 ms | 7.44 req/s | 4.00 GiB | 20447 -> 0 | -1.0 |
| provider_gap_p95_cloudload100 | 100 ms | 0/12 | 0/12 | 247.69 ms | 246.96 ms | 347.69 ms | 181.47 ms | 7.44 req/s | 4.00 GiB | 20447 -> 0 | -1.0 |
| provider_gap_p95_cloudload500 | 500 ms | 12/12 | 0/12 | -152.31 ms | -153.04 ms | 347.69 ms | 181.47 ms | 7.44 req/s | 4.00 GiB | 20447 -> 0 | -1.0 |

读法：cloud miss=100 ms 时，保守 provider-gap target 还不能赢；cloud miss=500 ms 时，mean/p95 两档 provider-gap target 都取得 12/12 p95 wins，并且 cloud-side adapter exposure 从 1.0 降到 0.0。这说明当前最稳的 claim 是：当 cloud adapter load tail 足够明显时，our 可以超过 cache-limited cloud。

## 结论二：接近 hot-cache cloud 需要的 overlap

| anchor | overlap | visible remote | ours p95 | hot p95 | gap vs hot | ratio vs hot | gap vs limited | SLO wins limited |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| provider_gap_mean_cloudload500 | 0% | 100% | 287.91 ms | 73.56 ms | 214.35 ms | 3.91x | -285.65 ms | 0/12 |
| provider_gap_mean_cloudload500 | 50% | 50% | 180.73 ms | 73.56 ms | 107.18 ms | 2.46x | -392.82 ms | 12/12 |
| provider_gap_mean_cloudload500 | 75% | 25% | 127.15 ms | 73.56 ms | 53.59 ms | 1.73x | -446.41 ms | 12/12 |
| provider_gap_mean_cloudload500 | 90% | 10% | 94.99 ms | 73.56 ms | 21.44 ms | 1.29x | -478.56 ms | 12/12 |
| provider_gap_p95_cloudload500 | 0% | 100% | 421.25 ms | 73.56 ms | 347.69 ms | 5.73x | -152.31 ms | 0/12 |
| provider_gap_p95_cloudload500 | 50% | 50% | 247.40 ms | 73.56 ms | 173.85 ms | 3.36x | -326.15 ms | 0/12 |
| provider_gap_p95_cloudload500 | 75% | 25% | 160.48 ms | 73.56 ms | 86.92 ms | 2.18x | -413.08 ms | 12/12 |
| provider_gap_p95_cloudload500 | 90% | 10% | 108.33 ms | 73.56 ms | 34.77 ms | 1.47x | -465.23 ms | 12/12 |

读法：0% overlap 时已经能超过 cache-limited cloud，但离 hot-cache cloud 还有 214-348 ms。50%-75% overlap 后 SLO 才能赢；90% overlap 时，mean/p95 两档分别只剩约 21 ms 和 35 ms 的 p95 gap，平均 ratio 约 1.29x-1.47x，才可以说“正在接近 hot-cache cloud”。

## Hot/Cold 交叉验证

| case | residual | ours p95 | cloud limited p95 | gap vs limited | cloud hot p95 | gap vs hot | ratio vs hot | p99 gap vs limited | p95 TPOT | throughput | load events | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| provider_gap_prefetch_mean | 214.35 ms | 260.90 ms | 480.75 ms | -219.84 ms | 749.92 ms | -489.02 ms | 0.35x | -270.49 ms | 4.55 ms | 8.89 | 0 | 0.0 |
| provider_gap_prefetch_p95 | 347.69 ms | 394.24 ms | 480.75 ms | -86.50 ms | 749.92 ms | -355.68 ms | 0.53x | -137.15 ms | 4.55 ms | 8.89 | 0 | 0.0 |
| provider_gap_limited_mean | 214.35 ms | 286.12 ms | 480.75 ms | -194.62 ms | 749.92 ms | -463.80 ms | 0.38x | -250.44 ms | 4.32 ms | 8.86 | 43 | 0.0 |
| provider_gap_limited_p95 | 347.69 ms | 419.46 ms | 480.75 ms | -61.28 ms | 749.92 ms | -330.46 ms | 0.56x | -117.10 ms | 4.32 ms | 8.86 | 43 | 0.0 |

读法：A100 hot/cold 真实 serving artifact 上，provider-gap residual 接入后四个 ours rows 仍比 cache-limited cloud 快 61-220 ms，并且 privacy exposure=0.0。这补充证明了 hot/cold switching 这个 all-cloud 弱点场景。

## 当前可以和不能 claim

- 可以 claim：在 cloud cache-limited、large-catalog、hot/cold switching 且 cloud adapter miss tail 明显的场景中，edge-owned adapter + partial/mixed/cache/batch scheduler 可以在 p95/p99 和 privacy 上超过 cache-limited all-cloud。
- 可以 claim：若 serving-level scheduler 能隐藏 50%-75% remote provider latency，则 SLO 也能从 0/12 推进到 12/12；若隐藏到 90%，与 hot-cache cloud 的平均 p95 gap 缩小到 21-35 ms。
- 不能 claim：production real-residual request-rate serving 已完成，或在 cloud miss 只有 100 ms 时也稳定超过 all-cloud。

## Boundary

Zipf rows are trace-level provider-gap projections anchored to real edge request-rate provider measurements. Hot/cold rows are measured-cost projections over existing serving artifacts. This artifact proves the current evidence for approach/exceed claims, but does not close the production real-residual request-rate gap.
