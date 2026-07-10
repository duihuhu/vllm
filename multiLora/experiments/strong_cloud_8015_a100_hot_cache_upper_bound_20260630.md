# Strong Cloud 8015 A100 Hot-Cache Upper Bound

## 目的

补 A100 all-cloud unlimited hot-cache upper bound，校准“接近/超过 all-cloud”的准确表述。

## 边界

- A100 all-cloud hot-cache is measured on 8015 with max_loras=100.
- Rows use logical aliases over three Qwen3 animal LoRA snapshots, so this is a serving/cache upper-bound calibration rather than distinct-adapter quality proof.
- Ours rows are still cost-anchored, using 71.45 ms grouped residual cost and 32.27 ms edge adapter load cost.

## 结果

| scenario | hot p95 | limited p95 | ours p95 | ours-hot | ours-limited | hot p99 | limited p99 | ours p99 | hot TPOT | limited TPOT | ours TPOT | hot SLO | limited SLO | ours SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A100 Zipf r10 | 56.12 | 415.57 | 147.14 | 91.02 | -268.43 | 75.34 | 584.19 | 155.18 | 9.30 | 83.30 | 8.46 | 1.000 | 0.512 | 1.000 |
| A100 hot/cold r10 | 41.81 | 444.67 | 143.07 | 101.26 | -301.60 | 45.96 | 584.57 | 145.67 | 8.56 | 130.33 | 8.25 | 1.000 | 0.350 | 1.000 |

## 读法

A100 unlimited hot-cache p95 为 41.81-56.12 ms，是非常强的 upper bound。cost-anchored ours p95 为 143.07-147.14 ms，距离 hot-cache upper bound 约 91-101 ms。
但同一 A100 workload 下，cache-limited all-cloud p95 为 415.57-444.67 ms，ours 比 cache-limited 低 268-302 ms，并且 cloud LoRAs=0、privacy exposure=0.0。
因此强 claim 应写成：our exceeds cache-limited all-cloud and approaches, but does not yet match, unlimited hot-cache all-cloud。
