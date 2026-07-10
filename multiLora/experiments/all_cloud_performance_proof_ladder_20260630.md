# All-cloud Performance Proof Ladder（2026-06-30）

## 目标

最终要证明的不是 hybrid 系统“能跑”，而是 `our = cloud base + edge-owned adapter + partial/mixed/cache/batch scheduler` 在性能上接近或超过 all-cloud，同时保留 adapter 不进入 cloud 的隐私和部署优势。

这个目标必须拆成两条比较线：

| 比较线 | 问题 | 结论口径 |
|---|---|---|
| our vs all-cloud hot-cache | our 是否接近理想 cloud raw-performance 上界 | 用 gap 表述，不能轻易 claim 全面超过 |
| our vs all-cloud cache-limited | cloud 不能常驻所有 adapter 时，our 是否超过现实多 adapter cloud baseline | 这是当前主 exceed claim |

## Claim Ladder

| level | claim | 当前证据 | 状态 |
|---|---|---|---|
| L0 | all-cloud hot-cache 是强 baseline，不应使用 eager/弱配置当 cloud 对照 | 8014/8015 upper-bound 显示 A50/A100 hot-cache p95 可到约 41-56 ms | 已校准 |
| L1 | all-cloud 在多 adapter、cache-limited、hot/cold 切换时会出现 load/cache tail | 8013 strong-cloud sweep 覆盖 10/50/100 adapters、Zipf/hot-cold、rate=2/10、cloud slots=2/8；cache-limited p95 明显高于 hot-cache | 已证明 |
| L2 | cost-anchored ours 在 weak scenario 中可以超过 cache-limited all-cloud | 8013 sweep 中 cost-anchored ours 取得 12/12 p95 wins、12/12 p99 wins、12/12 SLO wins，mean p95 delta=-228.11 ms，privacy exposure 1.0 -> 0.0 | 已有强 proxy |
| L3 | production edge residual 已接入强 cloud 路径，但当前 tail 仍太重 | 8016 graph-safe qkv-only longtrace 中 provider RTT mean/p95/p99 为 334.01/966.58/985.53 ms；long p95 anchor 在 cloud miss=500 ms 下是 0/12 p95 wins | 负结果，定位瓶颈 |
| L4 | 如果 fused/overlap/cache/batch scheduler 隐藏 75%-90% remote RTT，our 可以恢复 p95/SLO 优势 | longtrace optimized grid：cloud miss=500 ms 时，75% hidden 为 48/48 p95 wins；90% hidden 为 48/48 p95 wins、36/48 SLO wins | 优化目标已量化 |
| L5 | production real-residual 多 adapter serving 真实超过 all-cloud cache-limited，并接近 hot-cache | `paper_ready_request_rate_sweep_a50a100_20260630.md` 合并 A50/A100、Zipf/hot-cold、r2/r4/r8/r16：64/64 TTFT p95 wins vs cache-limited，mean delta=-178.21 ms | 部分完成：TTFT/SLO/privacy 支撑 weak-scenario claim；TPOT/e2e/throughput 仍待 fused/overlap |
| L6 | e2e/TPOT 要完成还需要把 residual 压到明确预算内 | `e2e_residual_budget_a50a100_20260630.md`：48 个可分析 comparison 中当前 e2e 0/48 赢 cache-limited；p95 e2e 平均 residual budget 37.32 ms，p10 budget 21.44 ms；p95 TPOT 平均 budget 10.81 ms；`residual_gate_sensitivity_20260630.md` 显示 40/20/10 ms residual 下预计 e2e wins 为 16/48、47/48、48/48，10 ms 下 TPOT wins 仍只有 19/48；`coalesced_overlap_target_20260630.md` 显示 b8 grouped mean 要进 20 ms 需要 72.0% hidden，b16 grouped p95 要进 20 ms 需要 84.8% hidden，且普通 coalescing 已被负结果排除；`residual_optimization_closure_20260630.md` 将下一步收敛为 4 个 gate | 下一步优化门槛已量化 |
| L7 | 第 4 步完整复跑前，需要先通过最终目标覆盖 validator | `final_goal_coverage_validator_20260630.md/json` 把最终目标拆成 10 个验收项：当前 pass=4、partial=3、blocked=3、overall_complete=false。已通过项是 full matrix design、cloud/edge cache sweep、TTFT p95 weak-scenario wins、memory/privacy；阻塞项是 TPOT/e2e、high-rate throughput、residual implementation gates | 还不能进入最终完成状态 |
| L8 | 下一步执行计划已经收敛为 gate plan | `next_gate_execution_plan_20260630.md/json`：overall_status=not_ready_for_gate_4；Gate 1 p95 measured residual <40 ms，Gate 2 effective residual <=20 ms，Gate 3 token-path residual 约 10 ms，Gate 4 才跑 288 commands / 96 scenarios measured matrix | 可执行但未达标 |
| L9 | gate status validator 明确当前还不能跑第 4 步 | `next_gate_status_validator_20260630.md/json`：overall_status=not_ready_for_gate_4，can_run_gate_4=false，can_completion_audit=false，first_non_pass_gate=1；Gate 1 缺真实 fused/overlap measured trace 或 p95 residual 未证明 <40 ms | 当前卡在 Gate 1 |
| L10 | Gate 1 trace summary 工具已就绪 | `build_gate1_provider_trace_summary_20260630.py` 会把 `fused_overlap_provider_trace_20260630.jsonl` 转成 `fused_overlap_provider_trace_summary_20260630.md/json`；用旧 8016 longtrace 校验得到 p95 residual=966.58 ms、gate1_pass=false | 等真实 fused trace |
| L11 | Gate 1 replay wrapper 已就绪，但 worker 端口未开 | `run_gate1_fused_trace_replay_20260630.py` 会调用 replay client、转换 `rows[].roundtrip_ms` 为 `provider_roundtrip_ms` JSONL、再跑 Gate 1 summary；convert-only 校验 grouped b8 p95=115.92 ms、gate1_pass=false。远端探测显示 5090 具备脚本/trace，但 Jetson `100.119.106.3:9040` connection refused | 需先启动 fused/co-scheduled worker |
| L12 | 真实 qkv worker Gate 1 smoke 已跑通但未过线 | Jetson `100.119.106.3:9210` 启动 Qwen3 Meow layer0 fused-qkv 真实权重 worker；5090 跑 b1/block1/limit4 trace，`fused_overlap_provider_trace_summary_qkv_smoke_b1_20260630.md/json` 显示 mean/p95/p99 residual=57.54/57.71/57.74 ms，compute mean=0.49 ms，gate1_pass=false。b8/block28/limit80 尝试超过 3 分钟未完成 | 真实路径进到 58 ms，但仍需 <40 ms |
| L13 | Gate 1 当前受网络 floor 限制 | `gate1_network_floor_summary_20260630.md/json`：5090->Jetson overlay ping avg=57.44 ms，qkv p95 residual=57.71 ms，p95-ping avg=0.28 ms，compute/p95=0.85%；两侧 LAN IP 互 ping/tcp 均不通 | 需低 RTT 路径或 serving overlap |
| L14 | Gate 2 目标转为隐藏 57 ms provider latency | `gate2_overlap_scheduler_target_20260630.md/json`：以真实 qkv p95=57.71 ms 为 anchor，进入 40/20/10 ms effective residual 分别需要隐藏 17.71/37.71/47.71 ms，即 30.7%/65.3%/82.7%。20 ms 对应 projected e2e 47/48 wins，10 ms 对应 TPOT-start 19/48 wins。`multi_adapter_request_rate_benchmark.py` 已新增 `--edge-overlap-ttft-lead-ms` 和 `--edge-overlap-tpot-lead-ms`，可把 raw provider residual 与 visible residual 分开记录 | 下一步实现 measured overlap/batch scheduler trace |
| L15 | Gate 2 overlap 已接入完整 all-cloud weak-scenario 矩阵 | `run_real_serving_cloud_weakness_suite.py` 已新增 `--edge-overlap-scale`，并生成 `real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun.json`：10/50/100 adapters、Zipf/hot-cold、r2/r4/r8/r16、cloud/edge slots 2/8、3 modes 共 288 commands / 96 scenarios；validator `real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun_validation.json` 为 `valid=true`，且 96 个 ours 命令全部带 `--edge-overlap-ttft-lead-ms 37.71158255` | 矩阵入口已准备好；仍需真实 measured overlap run |
| L16 | Gate 2 overlap measured smoke 已跑通 | 在 5090 的健康端口 8012 上完成 `real_serving_cloud_weakness_suite_20260630_gate2_overlap_8012_smoke.json`：ours-only、A10 Zipf r2、4 requests。`gate2_overlap_8012_smoke_validation_20260630.json` 为 `valid=true`；p95 raw residual=57.71 ms、hidden=37.71 ms、visible residual=20.00 ms，p95 TTFT=67.73 ms，p95 TPOT=23.90 ms，p95 e2e=114.26 ms，SLO=1.0，privacy exposure=0.0 | 只证明 measured serving 链路和字段正确；仍不是 all-cloud 三模式 comparison |
| L17 | Gate 2 三模式 measured comparison 已打通 | 在 5090 端口 8016 启动 runtime LoRA server 并完成 `real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke.json`：8 adapters、Zipf、2 req/s、4 requests、三模式共 3 runs。validator `real_serving_cloud_weakness_suite_20260630_gate2_overlap_8016_three_mode_smoke_validation.json` 为 `valid=true`，summary `gate2_overlap_8016_three_mode_smoke_summary_20260630.md/json` 显示 ours p95 TTFT=54.22 ms，hot-cache=82.39 ms，cache-limited=42.69 ms；ours vs hot-cache delta=-28.17 ms，vs cache-limited delta=+11.52 ms，cloud memory saved=1.00 GiB，privacy delta=-1.0 | 三模式比较链路已通；轻载 8-adapter 不是最终 weak-scenario win |
| L18 | 第一个正式 A10 hot-cold weak scenario 已 ready-to-run | 生成 `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun.json`：10 adapters、hot-cold、8 req/s、24 requests、cloud slots=2、edge slots=2、三模式共 3 commands；validator `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun_validation.json` 为 `valid=true`。`gate2_a10_hotcold_r8_weak_scenario_runbook_20260630.md` 记录了 `max-loras 16` server 启动命令、正式 measured run 命令和 validation 命令 | dry-run/runbook 已完成，随后已进入 measured run |
| L19 | 第一个正式 A10 hot-cold weak scenario measured win 已完成 | GPU 3 空出后，在 5090 端口 8016 完成 `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json`：10 adapters、hot-cold、8 req/s、24 requests、cloud/edge slots=2、三模式 measured comparison。validator `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured_validation.json` 为 `valid=true`；`current_goal_phase_closure_20260630.md/json` 汇总显示 ours p95 TTFT=58.19 ms，cache-limited=237.09 ms，hot-cache=114.39 ms；ours p95 e2e=233.29 ms，cache-limited=266.51 ms，hot-cache=178.53 ms；SLO ours=1.00、cache-limited=0.83；cloud memory saved vs cache-limited=1.00 GiB，vs hot-cache=5.00 GiB，privacy exposure 1.0->0.0 | 当前阶段节点完成：TTFT 已在正式 weak scenario 中同时赢两个 cloud baseline；e2e 赢 cache-limited 但未赢 hot-cache，TPOT/throughput 仍是下一阶段短板 |

## 当前可写的主结论

当前安全结论是：在 cloud cache-limited、large adapter catalog、hot/cold switching 这些 all-cloud 弱点场景中，edge-owned adapter scheduling 已经有足够的 cost/proxy/optimized evidence 支持其超过 cache-limited all-cloud p95，并把 cloud-side adapter exposure 从 1.0 降到 0.0。

更保守地写：真实 production 8016 路径已经打通，但 p95/p99 provider tail 仍会抹掉优势；因此最终 production claim 依赖下一步 fused provider、serving overlap、edge cache/prefetch 和 batch scheduler。现有 longtrace grid 已把门槛量化为：约 75% remote RTT hiding 支撑稳定 p95 win，约 90% remote RTT hiding 才开始支撑广泛 SLO win。

## 不能写成的结论

- 不能写：当前 production 系统已经全面超过 all-cloud hot-cache。
- 不能写：只要 adapter 在 edge，性能自然接近 cloud。
- 不能写：INT4/INT8/mixed wire 单独就能带来最终性能优势。
- 不能把 hot/cold artifact 中 optimized rows 低于 hot-cache p95 的现象推广成“普遍超过 hot-cache cloud”；该 run 的 hot-cache tail 本身较高，只能作为 workload-specific 证据。

## 最终实验闭环

| requirement | 已有证据 | 还缺什么 |
|---|---|---|
| 10/50/100 adapters | 8013 strong-cloud sweep、8016 proxy grid、A10/A50/A100 real-serving pilots | production distinct-adapter serving and longer runs |
| Zipf 分布 | A10 Zipf pilot、A50/A100 Zipf medium pilot、production-targeted cache grid | fused/overlap 后真实复跑和 longer runs |
| hot/cold 切换 | A50/A100 hot-cold medium pilots、hotcold longtrace optimized projection | fused/overlap 后真实复跑和 longer runs |
| request-rate sweep | A50/A100 Zipf/hot-cold real-serving pilots 覆盖 r2/r4/r8/r16；8016 qkv-only 1/2/4 req/s | longer runs and fused/overlap rerun |
| cloud LoRA cache limit | cloud slots=2/8，miss=100/500 ms，8013 runtime load/unload | 更系统的 measured cloud load cost sweep |
| our edge cache/prefetch | edge slots=2/8，prefetch/edge-limited projection | production cache manager + prefetch policy |
| TTFT/TPOT/throughput/SLO/p95/p99 | paper-ready full metrics table | 用真实 fused path 替换 projection rows |
| cloud memory/load/privacy | full metrics table、privacy exposure 1.0 -> 0.0 | cloud-stub/no-real-adapter activation |

## 可执行 production 矩阵入口

本轮已经把 `run_real_serving_cloud_weakness_suite.py` 扩展为完整 production proof runner。它会展开：

- adapter counts: `10 / 50 / 100`
- workloads: `zipf / hot_cold`
- request rates: `2 / 4 / 8 / 16 req/s`
- cloud cache slots: `2 / 8`
- edge cache slots: `2 / 8`
- modes: `all_cloud_hot / all_cloud_cache_limited / ours_edge_owned`

总计 `3 × 2 × 4 × 2 × 2 × 3 = 288` 个 serving runs。每个 run 调用 `multi_adapter_request_rate_benchmark.py`，输出 TTFT、TPOT、throughput、SLO、p95/p99、cache hit、adapter load/unload、cloud/edge memory 和 privacy exposure。

已生成 dry-run artifact：

`real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun.json`

并已用 coverage validator 检查通过：

`real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun_validation.json`

validator 入口是：

```bash
.venv/bin/python multiLora/experiments/validate_real_serving_cloud_weakness_suite.py \
  multiLora/experiments/real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun.json
```

当前 dry-run validation 结果为：`valid=true`，expected commands `288`，expected scenarios `96`。后续真实跑完后，也必须用同一个 validator 检查 actual rows/comparisons 是否覆盖完整矩阵。

2026-06-30 已完成一个 real-serving pilot：`real_serving_matrix_pilot_a10_zipf_r2_20260630.md/json`。它覆盖 10 adapters、Zipf、2 req/s、cloud slots 2/8、edge slots 2/8，共 12 个真实 serving runs，validator 结果为 `valid=true`。pilot 证明了 pipeline 闭环，但不支持最终性能胜利：在这个轻 load 小场景里，cache-limited cloud p95 TTFT 只有 37-40 ms，ours 因 96.658 ms residual target 导致 p95 TTFT 约 126-131 ms，0/4 p95 wins vs cache-limited cloud。下一步必须扩大到更明显的 weak scenario，例如 50/100 adapters、更多 requests、更高 request rate 和 hot/cold switching。

随后完成 `real_serving_matrix_medium_a50_hotcold_r4r8_20260630.md/json`：50 adapters、hot/cold、4/8 req/s、cloud slots 2/8、edge slots 2/8，共 24 个真实 serving runs，validator `valid=true`。这组 medium pilot 已经开始支撑主 claim：ours 取得 8/8 p95 wins vs cache-limited cloud，mean p95 delta=-122.93 ms，SLO positive wins=8/8，privacy exposure delta=-1.0，平均节省 cloud memory 2.50 GiB。边界是它仍使用 `p95*0.1=96.658 ms` optimized residual target，而不是真实 fused/overlap provider 实测。

继续完成 `real_serving_matrix_medium_a100_hotcold_r4r8_20260630.md/json`：100 adapters、hot/cold、4/8 req/s、cloud slots 2/8、edge slots 2/8，共 24 个真实 serving runs，validator `valid=true`。这组 A100 pilot 进一步支撑 weak-scenario claim：ours 取得 8/8 TTFT p95 wins vs cache-limited cloud，mean TTFT p95 delta=-224.20 ms，mean ours/cache-limited TTFT p95 为 135.53/359.73 ms，SLO positive wins=8/8，privacy exposure delta=-1.0，平均节省 cloud memory 2.50 GiB。新的关键边界是：ours p95 TPOT 平均约 101.42 ms，高于 cache-limited cloud 的 30.63 ms，说明当前还不能 claim 端到端全面超过 cloud；下一步必须用 grouped/fused encode、overlap serving 和 batch scheduler 把 residual TPOT 压下来。

再补齐 `real_serving_matrix_medium_a50a100_zipf_r4r8_20260630.md/json`：50/100 adapters、Zipf、4/8 req/s、cloud slots 2/8、edge slots 2/8，共 48 个真实 serving runs，validator `valid=true`。这组 Zipf pilot 显示结论不只依赖 hot/cold switching：ours 取得 16/16 TTFT p95 wins vs cache-limited cloud，mean TTFT p95 delta=-176.90 ms，SLO positive wins=15/16，privacy exposure delta=-1.0。edge cache 机制也有直接证据：edge slots 从 2 到 8 时，A50 edge hit rate 从 0.375 到 0.792，A100 从 0.292 到 0.750，edge load events 明显下降。边界同样是 p95 TPOT 约 101 ms，e2e p95 约 843-844 ms，仍不能 claim 端到端超过 cloud。

最后补齐 request-rate 两端 `real_serving_matrix_rate_extremes_a50a100_zipf_hotcold_r2r16_20260630.md/json`，并生成合并版 `paper_ready_request_rate_sweep_a50a100_20260630.md/json`。合并表覆盖 50/100 adapters、Zipf/hot-cold、2/4/8/16 req/s、cloud/edge slots 2/8，共 192 rows / 64 comparisons。核心结果：ours 取得 64/64 TTFT p95 wins vs cache-limited cloud，mean TTFT p95 delta=-178.21 ms，SLO positive wins=61/64，平均 cloud memory saved=2.50 GiB，privacy exposure delta=-1.0。最强 weak scenario 是 hot_cold+r16，ours/cache-limited/hot-cache mean p95 TTFT 为 134.79/463.57/543.57 ms。边界是 high-rate throughput：ours 约 12.5 req/s，低于 cloud 17-18 req/s，说明 batch/overlap scheduler 仍是最终吞吐 claim 的必要条件。

同时生成 `e2e_residual_budget_a50a100_20260630.md/json`、`residual_gate_sensitivity_20260630.md/json` 和 `coalesced_overlap_target_20260630.md/json`，把端到端剩余差距量化为下一步工程门槛。在 48 个带 p95 e2e 字段的 comparisons 中，当前 ours 是 0/48 p95 e2e wins vs cache-limited cloud；要让 p95 e2e 平均追平 cache-limited cloud，residual 需要从 96.658 ms 压到约 37.32 ms；要让更稳定的大多数场景成立，p10 budget 约 21.44 ms。sensitivity 进一步显示：40 ms residual 下预计 e2e 只有 16/48 wins，20 ms 下达到 47/48，10 ms 下达到 48/48；但 10 ms 下 TPOT wins 仍只有 19/48，说明 10 ms 是 TPOT-start gate，不是完整 TPOT proof。coalesced/overlap target 进一步校准实现路径：b8 grouped mean 71.45 ms 要进 20 ms 需要隐藏 72.0%，b16 grouped p95 131.26 ms 要进 20 ms 需要隐藏 84.8%；Python proxy、C++ coalesced worker、buffer-pool variant 的 speedup 都小于 1，说明普通一帧多 segment coalescing 已被排除。因此下一步不能只做小幅编码优化或重复普通 coalescing，必须做 fused/co-scheduled resident worker，或用 serving scheduler 把 provider latency overlap 到 decode/queue 中。

推荐真实运行命令如下，后续在 5090 上启动对应 vLLM server 后，把 `--dry-run` 去掉即可：

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py \
  --base-url http://localhost:8016 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json \
  --prompts multiLora/experiments/gsm8k_math_prompts.jsonl \
  --output-dir multiLora/experiments \
  --date 20260630_production_matrix \
  --adapter-counts 10 50 100 \
  --workloads zipf hot_cold \
  --request-rates 2 4 8 16 \
  --requests 80 \
  --cloud-cache-slot-list 2 8 \
  --edge-cache-slot-list 2 8 \
  --adapter-mb 512 \
  --base-cloud-memory-gib 6.45 \
  --ttft-slo-ms 200 \
  --tpot-slo-ms 120 \
  --max-tokens 16 \
  --alias-adapters \
  --simulate-edge-cache \
  --edge-prefetch-all \
  --edge-adapter-load-ms 0 \
  --edge-cost-trace-jsonl multiLora/experiments/openai_edge_8016_targeted_break_qkv_long_trace_20260630.jsonl \
  --edge-cost-trace-percentile p95 \
  --edge-cost-scale 0.1
```

这条命令当前仍是 optimized-target production matrix：runner 会从 8016 longtrace provider trace 中读取 p95 RTT，并乘以 `edge-cost-scale=0.1`，得到 90% hiding target。当前 dry-run 自动计算出的 residual 为 `96.658 ms`。最终要把 trace/scale 替换为真实 fused/overlap provider 的 measured production trace，或把 scale 设为 `1.0` 跑未优化真实 tail。

## 下一步实验优先级

这部分已经收敛到 `residual_optimization_closure_20260630.md/json`、`final_goal_coverage_validator_20260630.md/json`、`next_gate_execution_plan_20260630.md/json` 和 `next_gate_status_validator_20260630.md/json`。closure 把后续工程工作分成 4 个 gate，coverage validator 把最终目标拆成 pass/partial/blocked 验收项，execution plan 给出每个 gate 的通过条件、命令入口和预期产物，status validator 则自动判定当前能否进入第 4 步：

1. 先做 fused/co-scheduled provider operation，把 measured residual 从 96.658 ms 压到 40 ms 以下，验证 p95 e2e 是否开始接近 cache-limited cloud。已有 direct encode 数据显示只省 0.02-0.03 ms；`coalesced_overlap_target_20260630.md` 也显示普通 coalescing 已经负结果，因此不能只优化 per-segment encode 或重复一帧多 segment 协议。
2. 再做 overlap serving + batch scheduler，把 effective residual 压到 20 ms 左右，验证大多数场景 p95 e2e 是否稳定赢。已有 module parallelism probe 显示 naive parallel RPC 不是正确方向：rows=3 speedup 只有 0.790x，rows=23 也只有 0.964x。
3. 若要 claim TPOT 接近 cloud，继续把 per-token/effective residual 逼近或低于 10 ms。当前平均 p95 TPOT residual budget 只有 10.81 ms，但 `residual_gate_sensitivity_20260630.md` 显示 10 ms 下 TPOT wins 仍只有 19/48，所以这只是 TPOT-start gate，不是完整 TPOT proof。
4. 最后用同一组 baseline 复跑 10/50/100 adapters、Zipf/hot-cold、request-rate sweep，并记录 TTFT、TPOT、e2e、throughput、SLO、p95/p99、cloud/edge memory、adapter load events、wire bytes、privacy。
