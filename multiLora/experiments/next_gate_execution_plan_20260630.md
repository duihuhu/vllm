# Next Gate Execution Plan（2026-06-30）

这份计划把第 4 步完整复跑前的阻塞项转成可执行 gate。当前状态不是缺矩阵，而是 gates 1-3 还没有 measured fused/overlap 证据；因此第 4 步只能先保留为待触发命令。

## 当前状态

| item | value |
|---|---:|
| overall status | not_ready_for_gate_4 |
| current residual | 96.66 ms |
| projected e2e wins at 20 ms | 47/48 |
| projected TPOT wins at 10 ms | 19/48 |
| final matrix commands | 288 |
| final matrix scenarios | 96 |

## Gate Plan

| gate | name | pass condition | current status |
|---:|---|---|---|
| 1 | measured fused/co-scheduled residual gate | 生成真实 fused/co-scheduled provider trace；p95 provider residual < 40 ms，且 trace 不是通过 edge-cost-scale projection 得到。 | blocked: no measured fused/overlap provider trace yet |
| 2 | serving overlap/batch effective residual gate | 在 serving-level overlap/batch scheduler 下，effective p95 residual <= 20 ms；以当前 57.71 ms qkv p95 anchor 计，需要隐藏 37.71 ms / 65.3%；若冲 10 ms TPOT-start gate，需要隐藏 82.7%。 | blocked: overlap/batch scheduler evidence not measured |
| 3 | TPOT token-path residual gate | token path 上 measured/effective p95 residual 接近或低于 10 ms；并记录 p95 TPOT、p99 TPOT、p95 e2e、p99 e2e 是否接近 all-cloud。 | blocked: TPOT still unproven by measured serving data |
| 4 | same-matrix measured rerun | 同一 10/50/100、Zipf/hot-cold、r2/r4/r8/r16、cloud/edge slots 2/8 矩阵用 measured fused/overlap trace 跑完；final validator 中 blocked=0，且 TTFT、TPOT/e2e、throughput、SLO、p95/p99、memory、load、privacy 全部有表。 | waiting: gates 1-3 are not met |

## Gate Commands

### Gate 1: measured fused/co-scheduled residual gate

当前 optimized residual target 是 96.66 ms；40 ms 时 e2e 预计只有 16/48 wins，说明 40 ms 只是进入区间，不是最终充分条件。

```bash
# run replay against the selected fused/co-scheduled provider path
.venv/bin/python multiLora/experiments/run_gate1_fused_trace_replay_20260630.py
```

Expected artifacts:
- `multiLora/experiments/gate1_fused_trace_replay_result_20260630.json`
- `multiLora/experiments/fused_overlap_provider_trace_20260630.jsonl`
- `multiLora/experiments/fused_overlap_provider_trace_summary_20260630.json`
- `multiLora/experiments/fused_overlap_provider_trace_summary_20260630.md`

Next unblock: If p95 < 40 ms, run gate 2 with scheduler overlap enabled.

### Gate 2: serving overlap/batch effective residual gate

20 ms residual 时 projected e2e wins 为 47/48；这是进入第 4 步前最重要的 e2e gate。当前真实 qkv provider p95 是 57.71 ms，主要由网络 floor 决定，因此 Gate 2 的核心是把 raw RTT overlap 成 visible wait。

```bash
# rerun provider trace through the overlap/batch serving path
.venv/bin/python multiLora/experiments/multi_adapter_request_rate_benchmark.py --mode ours_edge_owned --edge-residual-ttft-ms 57.7116 --edge-residual-tpot-ms 57.7116 --edge-overlap-ttft-lead-ms 37.7116 --edge-overlap-tpot-lead-ms 37.7116 --edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json <existing serving args>
```

Expected artifacts:
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_full_matrix_dryrun_validation.json`
- `multiLora/experiments/overlap_scheduler_effective_residual_20260630.json`
- `multiLora/experiments/overlap_scheduler_effective_residual_20260630.md`

Next unblock: If effective p95 <= 20 ms, run gate 3 for token-path/TPOT.

### Gate 3: TPOT token-path residual gate

10 ms residual 时 projected e2e wins 为 48/48，但 projected TPOT wins 仍只有 19/48；因此 10 ms 是 TPOT-start gate，不是完整 TPOT 证明。

```bash
# run token-path benchmark after gates 1-2
.venv/bin/python multiLora/experiments/<token_path_tpot_benchmark>.py --provider-trace multiLora/experiments/fused_overlap_provider_trace_20260630.jsonl --output multiLora/experiments/token_path_tpot_gate_20260630.json
```

Expected artifacts:
- `multiLora/experiments/token_path_tpot_gate_20260630.json`
- `multiLora/experiments/token_path_tpot_gate_20260630.md`

Next unblock: If token residual is near 10 ms, run gate 4 full matrix.

### Gate 4: same-matrix measured rerun

当前矩阵设计已通过 dry-run validation：commands=288，scenarios=96；但最终必须用 gates 1-3 的 measured residual 替换 96.66 ms projection。

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py --base-url http://localhost:8016 --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json --prompts multiLora/experiments/gsm8k_math_prompts.jsonl --date 20260630_fused_overlap_measured --adapter-counts 10 50 100 --workloads zipf hot_cold --request-rates 2 4 8 16 --cloud-cache-slot-list 2 8 --edge-cache-slot-list 2 8 --requests 80 --max-tokens 16 --base-cloud-memory-gib 6.45 --alias-adapters --simulate-edge-cache --edge-prefetch-all --edge-residual-ttft-ms 57.71158255 --edge-overlap-scale 0.6534491151291432 --edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json
```

Expected artifacts:
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_fused_overlap_measured.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_fused_overlap_measured_validation.json`
- `multiLora/experiments/paper_ready_request_rate_sweep_fused_overlap_20260630.md`
- `multiLora/experiments/final_goal_coverage_validator_fused_overlap_20260630.md`

Next unblock: If final validator has blocked=0, the active goal can be completion-audited.

## Final Matrix Dry Run Command

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py --base-url http://localhost:8016 --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json --prompts multiLora/experiments/gsm8k_math_prompts.jsonl --date 20260630_fused_overlap_measured --adapter-counts 10 50 100 --workloads zipf hot_cold --request-rates 2 4 8 16 --cloud-cache-slot-list 2 8 --edge-cache-slot-list 2 8 --requests 80 --max-tokens 16 --base-cloud-memory-gib 6.45 --alias-adapters --simulate-edge-cache --edge-prefetch-all --edge-residual-ttft-ms 57.71158255 --edge-overlap-scale 0.6534491151291432 --edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json --dry-run
```

## Sources

- `multiLora/experiments/final_goal_coverage_validator_20260630.json`
- `multiLora/experiments/residual_optimization_closure_20260630.json`
- `multiLora/experiments/residual_gate_sensitivity_20260630.json`
- `multiLora/experiments/coalesced_overlap_target_20260630.json`
- `multiLora/experiments/gate2_overlap_scheduler_target_20260630.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_full_cache_matrix_dryrun_validation.json`
