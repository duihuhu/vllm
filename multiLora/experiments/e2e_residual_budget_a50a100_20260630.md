# E2E/TPOT Residual Budget: A50/A100（2026-06-30）

## 目的

当前 request-rate sweep 已经证明 ours 在 all-cloud cache-limited weak scenarios 中有稳定 TTFT p95 / SLO / privacy / cloud memory 优势。但最终目标还包括接近或超过 all-cloud 的端到端性能。本文件用已有 real-serving 数据量化：要让 p95 e2e / p95 TPOT 接近或超过 cloud，edge residual 需要压到什么范围。

## 方法

| item | value |
|---|---|
| current residual target | 96.658 ms |
| residual source | longtrace p95 * 0.1 optimized target |
| usable comparisons | 48 |
| covered workloads | zipf r2/r4/r8/r16; hot_cold r2/r16 |
| excluded rows | A50/A100 hot_cold r4/r8 old summary lacks p95 e2e fields |
| e2e budget formula | approximate, assumes max_tokens=8 so residual contributes about 8x to e2e |

## Combined Budget

| metric | result |
|---|---:|
| current p95 e2e wins vs cache-limited cloud | 0 / 48 |
| current p95 e2e wins vs hot-cache cloud | 5 / 48 |
| mean residual budget to match cache-limited p95 e2e | 37.32 ms |
| p50 residual budget to match cache-limited p95 e2e | 34.72 ms |
| p10 residual budget to match cache-limited p95 e2e | 21.44 ms |
| min residual budget to match cache-limited p95 e2e | 19.57 ms |
| mean residual hiding needed for p95 e2e | 61.4% |
| mean residual budget to match cache-limited p95 TPOT | 10.81 ms |
| mean residual hiding needed for p95 TPOT | 88.8% |

## By Workload And Rate

| workload | rate | scenarios | e2e wins vs cache | mean e2e residual budget | mean e2e hiding needed | mean TPOT residual budget |
|---|---:|---:|---:|---:|---:|---:|
| zipf | 2 | 8 | 0 / 8 | 29.61 ms | 69.4% | 5.61 ms |
| zipf | 4 | 8 | 0 / 8 | 35.87 ms | 62.9% | 2.28 ms |
| zipf | 8 | 8 | 0 / 8 | 36.53 ms | 62.2% | 13.05 ms |
| zipf | 16 | 8 | 0 / 8 | 33.93 ms | 64.9% | 17.75 ms |
| hot_cold | 2 | 8 | 0 / 8 | 30.73 ms | 68.2% | 7.80 ms |
| hot_cold | 16 | 8 | 0 / 8 | 57.23 ms | 40.8% | 18.37 ms |

## 读法

当前 96.658 ms residual target 已经足够支撑 TTFT p95/SLO 的 weak-scenario 优势，但还不足以支撑 e2e/TPOT claim。在字段完整的 48 个 comparison 中，ours 当前 p95 e2e 是 0/48 赢 cache-limited cloud。

如果目标是 p95 e2e 追平 cache-limited cloud，平均 residual 预算约为 37.32 ms，即需要隐藏约 61.4% 的当前 residual。更保守地看，p10 预算约 21.44 ms，说明要让大多数场景稳定成立，residual 应该压到 20-40 ms 区间。

如果目标是 p95 TPOT 追平 cache-limited cloud，平均 residual 预算只有 10.81 ms，即需要隐藏约 88.8% 的当前 residual。这解释了为什么 TTFT/SLO 已经强，但 TPOT/e2e 还没有完成：当前 residual 以 per-token 方式进入 TPOT。

## 下一步实验目标

1. grouped/fused encode 的第一阶段目标：把 measured residual 从 96.658 ms 压到 40 ms 以下，验证 p95 e2e 是否开始接近 cache-limited cloud。
2. overlap serving + batch scheduler 的第二阶段目标：把 effective residual 压到 20 ms 左右，验证大多数场景 p95 e2e 是否稳定赢。
3. TPOT 目标更严格：如果要 claim TPOT 接近 cloud，effective per-token residual 需要接近 10 ms。
4. 复跑同一张 `paper_ready_request_rate_sweep_a50a100_20260630.md` 的矩阵，用真实 measured fused/overlap residual 替换 optimized target。

## 边界

- e2e 预算是近似值，因为 suite summary 没有保留 raw per-request rows，p95 聚合不是线性的。
- 当前预算假设 max_tokens=8；更长生成会让 per-token residual 的影响更大。
- 负载下 throughput 还需要真实 scheduler 复跑，不能只由 residual 预算推出。
