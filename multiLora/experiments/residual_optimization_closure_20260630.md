# Residual Optimization Closure（2026-06-30）

这张表把当前目标收敛成 4 个连续 gate：先压 measured residual，再做 serving overlap/batch，随后验证 TPOT，最后复跑同一套 all-cloud weak-scenario matrix。

## 当前状态

| item | result |
|---|---:|
| TTFT p95 wins vs cache-limited cloud | 64/64 |
| mean TTFT p95 delta vs cache-limited | -178.21 ms |
| SLO positive wins vs cache-limited | 61/64 |
| p95 e2e wins vs cache-limited now | 0/48 |
| current residual target | 96.66 ms |
| mean p95 e2e residual budget | 37.32 ms |
| p10 p95 e2e residual budget | 21.44 ms |
| mean p95 TPOT residual budget | 10.81 ms |
| projected e2e wins at 40 ms | 16/48 |
| projected e2e wins at 20 ms | 47/48 |
| projected e2e wins at 10 ms | 48/48 |
| projected TPOT wins at 10 ms | 19/48 |
| b8 grouped mean hidden for 40 ms | 44.0% |
| b8 grouped mean hidden for 20 ms | 72.0% |
| b8 grouped mean hidden for 10 ms | 86.0% |
| b16 grouped p95 hidden for 20 ms | 84.8% |
| b16 grouped p95 hidden for 10 ms | 92.4% |

## Step-by-step Gates

| step | gate | current evidence | status | next action |
|---:|---|---|---|---|
| 1 | measured residual < 40 ms | b8 grouped mean/p95 RTT=71.45 ms/115.90 ms; b16 grouped mean/p95 RTT=101.01 ms/131.26 ms; direct encode saves 0.02 ms at b8 and 0.03 ms at b16; b8 mean -> 20 ms needs 72.0% hidden | not met | Keep grouped compute, but move beyond ordinary coalescing: use fused/co-scheduled resident execution or serving overlap. |
| 2 | effective residual around 20 ms | naive parallel speedup rows=3: 0.790x; rows=23: 0.964x | not met | Implement serving-level batch/overlap, not independent module RPC fan-out. |
| 3 | per-token/effective residual around 10 ms | current p95 e2e wins=0/48; e2e budget mean/p10=37.32 ms/21.44 ms; TPOT budget=10.81 ms; at 10 ms projected TPOT wins=19/48 | not met | Measure token-path residual after fused/overlap; treat 10 ms as a TPOT-start gate, not as full TPOT proof. |
| 4 | Rerun 10/50/100 adapters, Zipf/hot-cold, r2/r4/r8/r16 with measured fused/overlap residual | current sweep rows=192, comparisons=64, TTFT wins=64/64, privacy delta=-1.0 | waiting for steps 1-3 | After measured residual passes the gates above, rerun the full validator-backed matrix and compare TTFT, TPOT, e2e, throughput, SLO, p95/p99, memory, load, bytes, and privacy. |

## 读法

- 当前已经可以支撑 weak-scenario 下的 TTFT/SLO/privacy/memory 方向，但不能把它写成 e2e/TPOT/throughput 已经超过 all-cloud。
- grouped/fused encode 的作用是必要但不充分：server-side encode/compute 已经很小，主要问题是 sequential RTT 和 token-path residual。
- 普通 coalescing 已经被负结果排除：Python proxy、C++ coalesced worker 和 buffer-pool variant 都没有 mean speedup；下一步不能重复这条路。
- naive module parallelism 已经被负结果排除；下一步应该做 grouped/coalesced provider operation，并由 serving-level scheduler overlap 到 decode/queue 中。
- 10 ms 是 TPOT-start gate，因为平均 p95 TPOT budget 只有 10.81 ms；但 sensitivity 显示 10 ms 下也只有部分 TPOT comparison 能赢，不能写成完整 TPOT proof。
- 第 4 步复测只有在 measured residual 进入 20-40 ms 区间后才有意义；若要写 TPOT/e2e 完整 claim，则必须继续逼近或低于 10 ms，并用真实 serving run 验证。

## Sources

- `multiLora/experiments/paper_ready_request_rate_sweep_a50a100_20260630.json`
- `multiLora/experiments/e2e_residual_budget_a50a100_20260630.json`
- `multiLora/experiments/remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json`
- `multiLora/experiments/p0_stable_grouped_direct_encode_summary_20260626.json`
- `multiLora/experiments/remote_lora_module_parallelism_probe_summary_20260629.json`
- `multiLora/experiments/residual_gate_sensitivity_20260630.json`
- `multiLora/experiments/coalesced_overlap_target_20260630.json`
