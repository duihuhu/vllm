# 当前目标阶段性总结（2026-06-30）

## 本阶段目标

当前大目标是证明：`our = cloud base + edge-owned adapter + partial/mixed/cache/batch scheduler` 可以在性能上接近甚至超过 all-cloud，同时保留 adapter 由 edge 持有的隐私和部署优势。

这一轮不再追求完整大矩阵，而是收敛到一个阶段性实验节点：完成第一个正式 weak scenario 的三模式实测对比，并把结果、边界和下一步工作记录清楚。

## 已完成的关键任务

1. 梳理了最终 claim 的两条 baseline：`all_cloud_hot` 是理想性能上界，`all_cloud_cache_limited` 是当前主 exceed baseline。
2. 用真实 Jetson qkv worker 量化了 provider path：p95 residual 约 57.71 ms，几乎等于 5090 到 Jetson overlay ping，说明主要瓶颈是网络 floor。
3. 把目标从“继续压单次 provider RTT”调整为 Gate 2：通过 serving overlap/batch scheduler 隐藏 57 ms provider latency。
4. 修改 benchmark/suite/validator，使其同时记录 raw residual、hidden overlap 和 visible residual。
5. 在 5090 GPU3 上启动 runtime LoRA server，完成三模式 measured comparison。
6. 本轮完成 A10 hot-cold r8 weak scenario measured run，并通过 validator 校验。

## 阶段性实验节点

| item | value |
|---|---:|
| adapter count | 10 |
| workload | hot_cold |
| request rate | 8.00 req/s |
| requests per mode | 24 |
| cloud cache slots | 2 |
| edge cache slots | 2 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |
| validation | True |

## 实测结果

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 114.39 ms | 128.63 ms | 9.17 ms | 178.53 ms | 10.43 req/s | 1.00 | 11.45 GiB | 1.00 |
| all_cloud_cache_limited | 237.09 ms | 271.71 ms | 5.29 ms | 266.51 ms | 10.49 req/s | 0.83 | 7.45 GiB | 1.00 |
| ours_edge_owned | 58.19 ms | 60.84 ms | 25.17 ms | 233.29 ms | 9.82 req/s | 1.00 | 6.45 GiB | 0.00 |

## 直接对比

| comparison | result |
|---|---:|
| ours p95 TTFT vs cache-limited cloud | -178.90 ms |
| ours p95 TTFT vs hot-cache cloud | -56.20 ms |
| ours p95 e2e vs cache-limited cloud | -33.23 ms |
| ours p95 e2e vs hot-cache cloud | 54.76 ms |
| ours p95 TPOT vs cache-limited cloud | 19.87 ms |
| ours throughput vs cache-limited cloud | -0.67 req/s |
| cloud memory saved vs cache-limited | 1.00 GiB |
| cloud memory saved vs hot-cache | 5.00 GiB |
| privacy exposure delta | -1.00 |

## Overlap 检查

ours 的 raw provider residual p95 是 57.71 ms；通过 overlap 隐藏 37.71 ms；visible residual p95 收敛到 20.00 ms。

这说明 Gate 2 的度量链路已经打通：后续真实 scheduler 只要能产生相同字段，就可以直接替换当前 overlap target。

## 当前可以写的结论

- 在这个 A10 hot-cold r8 weak scenario 中，ours 的 p95 TTFT 同时超过 cache-limited cloud 和 hot-cache cloud。
- ours 的 p95 e2e 已经超过 cache-limited cloud，但仍慢于 hot-cache cloud。
- ours 保持 cloud adapter residency 为 0，cloud memory 比 cache-limited 少 1.00 GiB，比 hot-cache 少 5.00 GiB。
- cache-limited cloud 的 SLO 是 0.83，ours 和 hot-cache 都是 1.00，说明当前场景下 ours 没有牺牲 SLO。

## 还不能写成的结论

- 不能说当前系统已经全面超过 all-cloud hot-cache；p95 e2e 仍比 hot-cache 慢 54.76 ms。
- 不能说 TPOT 已经接近 cloud；ours p95 TPOT 是 25.17 ms，而 cache-limited cloud 是 5.29 ms。
- 不能说高 request-rate throughput 已解决；本轮 ours throughput 是 9.82 req/s，略低于 cloud 的 10.49/10.43 req/s。
- 不能把 A10/24-request 单点直接推广到 10/50/100 adapters 的完整矩阵。

## 下一步工作计划

1. 扩大到 A10 Zipf 与更长请求数，确认当前 hot-cold r8 结果不是短 run 偶然值。
2. 扩展到 A50/A100，并覆盖 r2/r4/r8/r16 request-rate sweep。
3. 实现真实 serving overlap/batch scheduler trace，记录 provider_start、provider_ready、need_time、provider_wait。
4. 针对 TPOT 和 throughput 做下一轮优化，因为 TTFT 已经出现阶段性胜利，token path 仍是主要短板。
5. 最终复跑完整矩阵：10/50/100 adapters、Zipf/hot-cold、cloud/edge slots 2/8、三模式 baseline。

## 阶段性状态

当前目标可以在这里阶段性关闭：我们已经拿到第一个正式 weak-scenario 三模式 measured win，且文档、validator、summary 都已落盘。下一轮目标应从“扩大矩阵 + 真实 scheduler trace”重新开启。

## Artifacts

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured_validation.json`
- `multiLora/experiments/current_goal_phase_closure_20260630.json`
- `multiLora/experiments/current_goal_phase_closure_20260630.md`
- `multiLora/experiments/step_by_step_experiment_and_code_review_20260630.md`
