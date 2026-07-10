# Async-refresh TPOT Conclusion（2026-07-01）

## 背景

同步 every-N token-step 曲线已经证明：N=4/8 能显著降低 mean token-step latency，但 p95 仍会采样到 scheduled refresh step，因此仍接近 58-60 ms provider RTT。这里进一步验证：如果 refresh 放到后台，前台 token path 只消费 cached residual，可见 TPOT p95 是否能下降。

## Async-refresh 结果

| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.19 ms | 8.23 ms | 16 | 8 | 8 | 8 | 60.52 ms | 59.01 ms | 7.00 |
| 8 | 8.19 ms | 8.21 ms | 8 | 8 | 8 | 0 | 59.86 ms | 58.57 ms | 7.00 |
| 16 | 8.18 ms | 8.21 ms | 4 | 4 | 4 | 0 | 59.55 ms | 58.20 ms | 14.00 |

## 结论

- async refresh 把真实 Jetson refresh p95 约 59-60 ms 留在后台，前台 visible p95 降到约 8.2 ms。
- N=4 visible p95 也低，但 16 次 scheduled refresh 只有 8 次真正启动，另 8 次因为上一次 refresh 仍 pending 被跳过，说明 4*8 ms 间隔不够覆盖 当前 provider RTT。
- N=8 在本实验中是第一个稳定点：8 次 scheduled refresh 都启动并完成，没有 pending skip，visible p95=8.21 ms。
- 因此下一步 serving 实现建议优先做 `N=8 + async refresh/overlap`，再回到 N=4 看 batch scheduler 能否吸收 pending refresh。

## 下一步

1. 在真实 vLLM serving path 中记录 `provider_start/provider_ready/token_need_time/provider_wait`。
2. 实现 token scheduler 的 async refresh：decode 当前 token 使用 cached residual，后台刷新下一批 residual。
3. 用 N=8 先做 quality smoke，再尝试 N=4 + batch scheduler。
4. 复跑 OpenAI serving N 曲线，比较 visible TPOT p95 是否接近 async prototype。

## Artifacts

- `async_refresh_token_step_benchmark_20260701.md/json`
- `async_refresh_tpot_conclusion_20260701.md/json`
- `token_step_tpot_conclusion_20260701.md/json`
