# 8016 Targeted-break QKV Production Rate Sweep（2026-06-30）

## Scope

同一个 8016 graph-safe targeted-break qkv-only production path，固定 12 requests、2 decode tokens，扫描 request rate=1/2/4 req/s。trace 按每个 rate 的 provider line range 切片，用于观察 provider RTT tail 是否随 request-rate 恶化。

## Results

| rate | completed | provider calls | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | throughput | SLO | provider mean RTT | provider p95 RTT | provider p99 RTT | provider max RTT | mean compute |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12/12 | 8 | 1861.73 ms | 1878.48 ms | 489.26 ms | 953.89 ms | 1.14 | 0.167 | 370.06 ms | 903.33 ms | 1015.31 ms | 1043.31 ms | 0.60 ms |
| 2 | 12/12 | 8 | 1354.90 ms | 1565.77 ms | 661.67 ms | 661.67 ms | 2.22 | 0.167 | 308.10 ms | 620.09 ms | 635.82 ms | 639.75 ms | 0.53 ms |
| 4 | 12/12 | 6 | 590.42 ms | 592.45 ms | 15.80 ms | 17.91 ms | 4.25 | 0.333 | 182.97 ms | 274.59 ms | 286.22 ms | 289.13 ms | 0.51 ms |

## 结论

- 这个短 production sweep 没有显示 request-rate 越高 tail 越差；4 req/s 反而更低，说明当前 tail 更像 provider/socket/serving 抖动与小样本 batching 共同作用，而不是单纯算力饱和。
- 三个 rate 的 provider compute 都约 0.5-0.6 ms，继续证明瓶颈不在 Jetson LoRA compute。
- rate=1/2 下 p95 TTFT 已达到 1.3-1.9s，SLO 只有 0.167；rate=4 仍只有 0.333。当前 production path 不能直接支撑 SLO 或 hot-cache parity。
- 这个 sweep 是 production 入口的 tail trend evidence；最终 10/50/100 distinct adapter serving 仍需要在 fused/overlap 后重跑。
