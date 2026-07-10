# Strong Cloud 8014 A50 Hot-Cache Upper Bound

## 目的

补 strong all-cloud unlimited hot-cache upper bound，避免把 cache-limited win 误写成无条件超过 all-cloud。

## 边界

- A50 all-cloud hot-cache is measured on 8014 with max_loras=50.
- A100 hot-cache could not be measured on 8013 because max_loras=16; the first 8014 max_loras=100 attempt failed with no available KV cache memory at gpu_memory_utilization=0.25 while sharing GPU3 with 8013.
- Rows use logical aliases over three Qwen3 animal LoRA snapshots.

## 结果

| scenario | hot p95 | limited p95 | ours p95 | ours-hot | ours-limited | hot SLO | limited SLO | ours SLO | hot cloud LoRAs | limited cloud LoRAs | ours cloud LoRAs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A50 Zipf r2 | 55.24 | 249.54 | 135.98 | 80.73 | -113.56 | 1.000 | 0.617 | 1.000 | 50 | 8 | 0 |
| A50 Zipf r10 | 49.30 | 594.20 | 144.60 | 95.30 | -449.61 | 1.000 | 0.400 | 1.000 | 50 | 8 | 0 |
| A50 hot/cold r10 | 48.42 | 530.45 | 143.57 | 95.15 | -386.89 | 1.000 | 0.583 | 1.000 | 50 | 8 | 0 |

## 读法

A50 unlimited hot-cache p95 约 48-55 ms，是非常强的 raw-latency upper bound。cost-anchored ours p95 约 135-145 ms，不能 claim 超过这个 upper bound。
但在同一 A50 workload 下，cache-limited all-cloud p95 为 226-594 ms，ours 比 cache-limited 低 92-450 ms，并且 cloud LoRAs=0、privacy exposure=0.0。
因此正确 claim 是：our 超过 cache-limited all-cloud，并朝 hot-cache upper bound 靠近；不是无条件超过 unlimited all-cloud hot-cache。
