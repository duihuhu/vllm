# Residual Gate Sensitivity（2026-06-30）

这张表回答：如果后续 grouped/coalesced provider + overlap/batch scheduler 真的把 residual 降到 40/20/10 ms，现有 48 个 e2e comparison 中分别有多少可以预计赢 cache-limited cloud。

## Method

对每个 scenario，如果 `budget_e2e_cache_ms >= candidate residual`，就记为该 residual 下 p95 e2e 预计能赢 cache-limited cloud；TPOT 使用 `budget_tpot_cache_ms` 同样判断。这是基于已有 summary 的预算投影，不是新的 serving run。

## Overall Sensitivity

| residual | e2e wins vs cache | e2e wins vs hot | TPOT wins vs cache | TPOT wins vs hot |
|---:|---:|---:|---:|---:|
| 96.66 ms | 0/48 | 5/48 | 0/48 | 0/48 |
| 60.00 ms | 5/48 | 9/48 | 0/48 | 6/48 |
| 40.00 ms | 16/48 | 15/48 | 3/48 | 8/48 |
| 30.00 ms | 28/48 | 24/48 | 4/48 | 8/48 |
| 20.00 ms | 47/48 | 31/48 | 15/48 | 16/48 |
| 10.00 ms | 48/48 | 47/48 | 19/48 | 23/48 |

## Workload/Rate View

下面只列 40/20/10 ms 三个 gate。`e2e wins` 和 `TPOT wins` 都是 vs cache-limited cloud。

| gate | workload | rate | e2e wins | TPOT wins | mean e2e budget | mean TPOT budget |
|---:|---|---:|---:|---:|---:|---:|
| 40.00 ms | hot_cold | 2.00 | 2/8 | 0/8 | 30.73 ms | 7.80 ms |
| 40.00 ms | hot_cold | 16.00 | 4/8 | 2/8 | 57.23 ms | 18.37 ms |
| 40.00 ms | zipf | 2.00 | 1/8 | 0/8 | 29.61 ms | 5.61 ms |
| 40.00 ms | zipf | 4.00 | 2/8 | 0/8 | 35.87 ms | 2.28 ms |
| 40.00 ms | zipf | 8.00 | 5/8 | 0/8 | 36.53 ms | 13.05 ms |
| 40.00 ms | zipf | 16.00 | 2/8 | 1/8 | 33.93 ms | 17.75 ms |
| 20.00 ms | hot_cold | 2.00 | 8/8 | 2/8 | 30.73 ms | 7.80 ms |
| 20.00 ms | hot_cold | 16.00 | 8/8 | 4/8 | 57.23 ms | 18.37 ms |
| 20.00 ms | zipf | 2.00 | 7/8 | 2/8 | 29.61 ms | 5.61 ms |
| 20.00 ms | zipf | 4.00 | 8/8 | 0/8 | 35.87 ms | 2.28 ms |
| 20.00 ms | zipf | 8.00 | 8/8 | 3/8 | 36.53 ms | 13.05 ms |
| 20.00 ms | zipf | 16.00 | 8/8 | 4/8 | 33.93 ms | 17.75 ms |
| 10.00 ms | hot_cold | 2.00 | 8/8 | 3/8 | 30.73 ms | 7.80 ms |
| 10.00 ms | hot_cold | 16.00 | 8/8 | 4/8 | 57.23 ms | 18.37 ms |
| 10.00 ms | zipf | 2.00 | 8/8 | 2/8 | 29.61 ms | 5.61 ms |
| 10.00 ms | zipf | 4.00 | 8/8 | 1/8 | 35.87 ms | 2.28 ms |
| 10.00 ms | zipf | 8.00 | 8/8 | 4/8 | 36.53 ms | 13.05 ms |
| 10.00 ms | zipf | 16.00 | 8/8 | 5/8 | 33.93 ms | 17.75 ms |

## 读法

- 40 ms 是第一道 e2e 工程门槛：它能让一部分场景开始赢，但还不是稳定最终证明。
- 20 ms 对应更稳的 e2e gate，因为它接近 p10 e2e budget 21.44 ms。
- 10 ms 是 TPOT gate，因为平均 p95 TPOT budget 只有 10.81 ms。
- 因此第 4 步复跑前，至少要看到 measured residual 进入 20-40 ms，若要写 TPOT/e2e 完整 claim，则必须继续逼近 10 ms。
