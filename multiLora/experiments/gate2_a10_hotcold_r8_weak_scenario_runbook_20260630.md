# Gate 2 A10 Hot-Cold R8 Weak-Scenario Runbook（2026-06-30）

## Purpose

目标是把已经跑通的 Gate 2 三模式链路推进到第一个更接近 all-cloud 弱点的场景：
10 adapters、hot-cold switching、8 req/s、cloud cache slots=2、edge slots=2。

## Current Blocker

5090 GPU 3 当前被另一个 DefensiveKV 任务占用：

```text
CUDA_VISIBLE_DEVICES=3 python run_key_quant_iso_bit_study.py --num_samples 75 --device cuda:0
```

因此本轮没有重启 8016 为 `--max-loras 16`，避免抢占其他任务。当前已完成 dry-run：

- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun.json`
- `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun_validation.json`
- `multiLora/experiments/gate2_a10_hotcold_r8_weak_readiness_20260630.json`
- `multiLora/experiments/gate2_a10_hotcold_r8_weak_readiness_20260630.md`

validation 结果：`valid=true`，3 commands / 1 scenario。

当前 readiness：`blocked`。记录到的 blocker 是 GPU 3 memory used 18648 MiB、
utilization 38%，并且有 DefensiveKV process 占用 `CUDA_VISIBLE_DEVICES=3`。

## Refresh Readiness

更新远端状态后，用下面命令重新生成 readiness artifact：

```bash
.venv/bin/python multiLora/experiments/build_gate2_a10_weak_readiness_20260630.py \
  --gpu3-memory-used-mib <GPU3_USED_MIB> \
  --gpu3-utilization-pct <GPU3_UTIL_PCT> \
  --port-8016-http-code <HTTP_CODE> \
  --blocking-process "<BLOCKING_PROCESS_OR_EMPTY>"
```

当 readiness 输出 `ready_to_run_measured=true` 后，再启动 runtime LoRA server。

## Start Runtime LoRA Server

GPU 3 空出来后，在 5090 上启动：

```bash
cd /home/hucc/vllm
CUDA_VISIBLE_DEVICES=3 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
nohup .venv/bin/python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 8016 \
  --model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --served-model-name /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --enable-lora \
  --max-loras 16 \
  --max-lora-rank 64 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.35 \
  > multiLora/experiments/openai_8016_gate2_overlap_runtime_lora_max16_server_20260630.log 2>&1 < /dev/null &
```

Readiness check:

```bash
for i in $(seq 1 24); do
  code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://localhost:8016/v1/models || true)
  echo READY_$i:$code
  [ "$code" = 200 ] && break
  sleep 5
done
```

## Run A10 Hot-Cold R8 Three-Mode Comparison

```bash
cd /home/hucc/vllm
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py \
  --base-url http://localhost:8016 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json \
  --prompts multiLora/experiments/gsm8k_math_prompts.jsonl \
  --output-dir multiLora/experiments \
  --date 20260630_gate2_overlap_a10_hotcold_r8_weak_measured \
  --adapter-counts 10 \
  --workloads hot_cold \
  --request-rates 8 \
  --requests 24 \
  --cloud-cache-slot-list 2 \
  --edge-cache-slot-list 2 \
  --max-tokens 8 \
  --base-cloud-memory-gib 6.45 \
  --alias-adapters \
  --simulate-edge-cache \
  --edge-prefetch-all \
  --edge-residual-ttft-ms 57.71158255 \
  --edge-overlap-scale 0.6534491151291432 \
  --edge-overlap-source multiLora/experiments/gate2_overlap_scheduler_target_20260630.json
```

## Validate

```bash
.venv/bin/python multiLora/experiments/validate_real_serving_cloud_weakness_suite.py \
  multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json \
  --output multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured_validation.json
```

## Reading Rule

这个 A10 hot-cold r8 run 是第一个正式 weak-scenario measured comparison 起点。它仍然只是 1 个 scenario；只有继续扩展到 10/50/100 adapters、Zipf/hot-cold、r2/r4/r8/r16 后，才能支撑最终 claim。

## Measured Result（2026-06-30）

GPU 3 空出后，本 runbook 中的 measured run 已执行完成，并通过 validator：

- suite: `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json`
- validation: `real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured_validation.json`
- closure summary: `current_goal_phase_closure_20260630.md/json`

关键结果：

| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 114.39 ms | 9.17 ms | 178.53 ms | 10.43 req/s | 1.00 | 11.45 GiB | 1.00 |
| all_cloud_cache_limited | 237.09 ms | 5.29 ms | 266.51 ms | 10.49 req/s | 0.83 | 7.45 GiB | 1.00 |
| ours_edge_owned | 58.19 ms | 25.17 ms | 233.29 ms | 9.82 req/s | 1.00 | 6.45 GiB | 0.00 |

读法：ours 在这个 weak scenario 中 p95 TTFT 同时赢 cache-limited cloud 和 hot-cache cloud；p95 e2e 赢 cache-limited cloud，但仍慢于 hot-cache cloud；TPOT 和 throughput 仍是下一阶段短板。
