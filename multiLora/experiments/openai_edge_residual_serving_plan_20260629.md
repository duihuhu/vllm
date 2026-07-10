# OpenAI Edge-Residual Serving Proof Plan

## 目的

这份计划补 production real-residual request-rate proof 的入口缺口。现有
`vllm_edge_residual_request_rate_benchmark.py` 是 in-process `LLM.generate`
micro-batch bridge，不是 OpenAI-compatible production serving。现在已经补上
OpenAI request -> `SamplingParams.extra_args` -> V1 scheduler 的 edge policy
plumbing，可以开始做真正 `/v1/completions` request-rate smoke。

## 已完成入口证据

| item | status | evidence |
|---|---|---|
| OpenAI request 携带 edge policy | pass | `openai_edge_lora_xargs_plumbing_verify_20260629.json` |
| 嵌套 policy 传输方式 | JSON string in `vllm_xargs.edge_lora_scheduler_policy` | `openai_edge_lora_extra_body_layer0_mixed_20260629.json` |
| benchmark 支持 extra body 文件 | pass | `multi_adapter_request_rate_benchmark.py --extra-body-json-file` |
| Jetson real-weight workers | running on 9210-9213 | qkv/o/gate_up/down multiaccept workers |
| OpenAI production smoke | pass | `openai_edge_residual_serving_smoke_summary_20260629.json` |

## 关键边界

- 当前 OpenAI serving smoke 仍需要用一个 LoRA model name 触发 vLLM 的 active
  LoRA mapping，否则 LoRA wrapper 不会执行，Jetson provider 也不会被调用。
- 本轮使用静态 `--lora-modules qwen3_0p6b_meow=...`，并让 benchmark 使用
  `--model-field adapter_name`。这能验证 production serving path 和 provider
  trace，但 privacy 还不能按最终 edge-private claim 写。
- 最终 edge-private production 还需要让请求在 cloud 侧不加载真实 adapter 权重，
  同时仍能激活 LoRA wrapper/provider hook。

## 已执行的 8011 OpenAI smoke

现有 8010 server 是补丁前启动的进程，并且 `--max-lora-rank 8` 不适合
Qwen3 Meow layer0 qkv rank=24。因此本轮另开 8011，不影响既有 baseline server。

已做过一次旧 8010 probe：`openai_edge_policy_8010_old_server_probe_20260629.json`。
1 request、1 token、`vllm_xargs` edge policy 在约 90 秒内没有返回，已手动
kill probe 进程。这个结果不作为性能数据，只说明 8010 不应作为 production
edge-residual smoke 的 proof server。

8011 执行过程中遇到两个环境/入口细节：

- 默认启动在 RTX 5090 sm_120 上触发 FlashInfer sampler JIT 兼容问题，报
  `FlashInfer requires GPUs with sm75 or higher`。正式 smoke 使用
  `VLLM_USE_FLASHINFER_SAMPLER=0` 和 `--enforce-eager` 避开该采样器问题。
- 动态 `/v1/load_lora_adapter` 返回 404，因为没有开启
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING`。正式 smoke 改用静态 `--lora-modules`
  预加载 Meow LoRA。

```bash
cd /home/hucc/vllm
CUDA_VISIBLE_DEVICES=1 \
VLLM_USE_FLASHINFER_SAMPLER=0 \
VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL=/home/hucc/vllm/multiLora/experiments/openai_edge_residual_serving_smoke_qwen3_0p6b_meow_r1_t1_20260629.provider_trace.jsonl \
.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 8011 \
  --model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --served-model-name /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --enable-lora \
  --max-loras 16 \
  --max-lora-rank 64 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.35 \
  --enforce-eager \
  --lora-modules qwen3_0p6b_meow=/root/.cache/huggingface/hub/models--Jackmin108--Qwen3-0.6B-Meow-LoRA/snapshots/59211b2429f98839b7f46972e050d94bf98c5ec7
```

## 最小 OpenAI edge-residual smoke 结果

正式 smoke 用 `vllm_xargs` 传 edge policy：

```bash
.venv/bin/python multiLora/experiments/multi_adapter_request_rate_benchmark.py \
  --base-url http://localhost:8011 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --mode ours_edge_owned \
  --adapter-count 1 \
  --adapter-manifest multiLora/experiments/qwen3_0p6b_single_meow_manifest_20260629.json \
  --requests 4 \
  --request-rate 2 \
  --workload zipf \
  --max-tokens 1 \
  --model-field adapter_name \
  --extra-body-json-file multiLora/experiments/openai_edge_lora_extra_body_layer0_mixed_20260629.json \
  --output multiLora/experiments/openai_edge_residual_serving_smoke_qwen3_0p6b_meow_r1_t1_trace_20260629.json
```

结果：

- response success=1/1，TTFT=2481.62 ms。
- provider trace rows=4。
- Jetson 9210/9211/9212/9213 均被调用，分别对应 qkv/o/gate_up/down。
- wire dtype 为 INT8/INT4/INT8/FP16。
- total provider roundtrip=1924.18 ms，total Jetson compute=2.52 ms。

证据文件：

- `openai_edge_residual_serving_smoke_summary_20260629.json`
- `openai_edge_residual_serving_smoke_qwen3_0p6b_meow_r1_t1_trace_20260629.json`
- `openai_edge_residual_serving_smoke_qwen3_0p6b_meow_r1_t1_20260629.provider_trace.jsonl`
- `openai_edge_8011_server_static_meow_trace_no_flashinfer_sampler_20260629.log`

结论：production OpenAI `/v1/completions` 入口已经能携带 edge scheduler
policy，并触发真实 Jetson CUDA provider。这个结果只能标为 OpenAI serving
edge-residual smoke，不可替代 10/50/100 adapter production proof。

## 最小 request-rate 扩展

在同一个 8011 server 上继续跑 4 requests、2 req/s、4 decode tokens：

```bash
.venv/bin/python multiLora/experiments/multi_adapter_request_rate_benchmark.py \
  --base-url http://localhost:8011 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --mode ours_edge_owned \
  --adapter-count 1 \
  --adapter-manifest multiLora/experiments/qwen3_0p6b_single_meow_manifest_20260629.json \
  --requests 4 \
  --request-rate 2 \
  --workload zipf \
  --max-tokens 4 \
  --model-field adapter_name \
  --extra-body-json-file multiLora/experiments/openai_edge_lora_extra_body_layer0_mixed_20260629.json \
  --output multiLora/experiments/openai_edge_residual_serving_request_rate_qwen3_0p6b_meow_r4_rate2_t4_20260629.json
```

结果见 `openai_edge_residual_serving_request_rate_summary_20260629.md/json`：

- response success=4/4。
- p95 TTFT=7054.18 ms，p95 TPOT=1570.98 ms，SLO=0。
- provider trace rows=24，覆盖 Jetson 9210/9211/9212/9213。
- provider roundtrip sum=7989.08 ms，Jetson compute sum=13.14 ms。

结论：production OpenAI path 已经能跑多请求 request-rate 口径，但当前性能远未
达标；瓶颈再次定位在 provider roundtrip / serialization / synchronization，
而不是 Jetson LoRA GEMM compute。因此扩到 10/50/100 前，需要先做
grouped/fused provider 或 serving-level overlap，否则真实 production rows 会
只证明“能跑但很慢”。

## 之后升级成目标实验

1. 把 `adapter-count` 扩到 10/50/100。
2. workload 跑 Zipf 和 hot/cold。
3. request-rate 跑 2/4/8/16 req/s。
4. cloud baseline 使用 `all_cloud_hot` 和 `all_cloud_cache_limited`。
5. ours 使用 edge cache/prefetch policy，并逐步移除 cloud-side real adapter load。

## 8012 non-eager boundary check

为了避免用过弱的 cloud baseline，本轮另启 8012 non-eager server，并保留
`VLLM_USE_FLASHINFER_SAMPLER=0`。CUDA graph capture 成功完成，log 中
`cudagraph_specialize_lora=True`。同样 4 requests、2 req/s、4 decode
tokens 下，all-cloud hot-cache LoRA 的 p95 TTFT 从 8011 eager reference 的
266.47 ms 降到 72.33 ms，p95 TPOT 从 96.50 ms 降到 6.71 ms。

但 8012 qkv-only edge policy run 的 provider trace rows 为 0，因此不能把
41.15 ms p95 TTFT 当成 edge residual 性能结果。它只说明 non-eager 下存在
base-like fast path；当前 Python-side edge residual hook 在 eager 8011 能触发
provider trace，在 non-eager/cudagraph LoRA path 下可能被绕过。

证据见 `openai_8012_non_eager_cloud_qkv_boundary_20260629.md/json`。
结论是：最终 cloud hot-cache baseline 应使用更强的 non-eager/CUDA graph
配置；our 若要公平逼近或超过它，不能只靠 scheduler policy，还需要
graph-safe/fused residual path，或者一个明确保留 provider 调用的 no-compile
boundary。

## 8013 strong-cloud weak-scenario baseline

8012 不能做 cloud cache-limited，因为 `/v1/load_lora_adapter` 是 404。为此
本轮另启 8013：non-eager/CUDA graph、`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`、
`VLLM_USE_FLASHINFER_SAMPLER=0`。动态 LoRA load/unload probe 返回 200，因此
它可以作为更强的 all-cloud weak-scenario baseline。

关键结果见 `strong_cloud_8013_weak_scenario_summary_20260629.md/json`：

| row | p95 TTFT | SLO | load events | privacy |
|---|---:|---:|---:|---:|
| A10 Zipf hot-cache | 56.57 ms | 1.000 | 0 | 1.0 |
| A10 Zipf cloud slots=2 | 308.89 ms | 0.775 | 25 | 1.0 |
| A100 hot/cold cloud slots=8 | 386.15 ms | 0.700 | 43 | 1.0 |
| A100 hot/cold ours edge prefetch, cost-anchored | 117.58 ms | 1.000 | 0 | 0.0 |
| A100 hot/cold ours edge slots=8, cost-anchored | 144.57 ms | 1.000 | 43 edge loads | 0.0 |

这说明强 cloud hot-cache 的确很快，但 cloud cache-limited/hot-cold weak
scenario 仍然有明显 tail。当前 cost-anchored ours 已能超过 cache-limited
cloud；下一步要把 71.45 ms cost injection 替换成 graph-safe/fused online
Jetson residual。

## 8013 strong-cloud sweep matrix

在 8013 上继续补了完整 weak-scenario sweep：

- adapter counts：10/50/100。
- workload：Zipf 和 hot/cold。
- request rate：2 和 10 req/s。
- cloud cache：A10 slots=2，A50/A100 slots=8。
- our edge cache：与 cloud slots 对齐，使用 71.45 ms grouped residual cost 和
  32.27 ms edge adapter load cost。

结果见 `strong_cloud_8013_sweep_matrix_20260629.md/json`：

| aggregate | value |
|---|---:|
| scenarios | 12 |
| p95 wins | 12/12 |
| p99 wins | 12/12 |
| SLO wins | 12/12 |
| mean p95 delta | -228.11 ms |
| worst p95 delta | -91.90 ms |
| cloud adapter load events | 318 |
| privacy delta | -1.0 |

这组结果补齐了最终目标里的多 adapter、请求分布、request-rate sweep、cloud
cache limit、edge cache、TTFT/TPOT/throughput/SLO/p95/p99/load/memory/privacy
指标。当前 claim 可以写成：在 strong non-eager/CUDA graph serving 下，our
cost-anchored design 已经能稳定超过 cache-limited all-cloud。剩余边界仍是：
它还不是 full online Jetson residual；A50/A100 all-cloud unlimited hot-cache
需要另启高 `max_loras` server 才能作为 upper bound。

## 8014 A50 hot-cache upper bound

为校准 unlimited hot-cache upper bound，本轮另启 8014：

- non-eager/CUDA graph。
- `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`。
- `max_loras=50`。
- `gpu_memory_utilization=0.5`。

A50 hot-cache 结果见
`strong_cloud_8014_a50_hot_cache_upper_bound_20260630.md/json`：

| scenario | hot p95 | cache-limited p95 | ours p95 |
|---|---:|---:|---:|
| A50 Zipf r2 | 55.24 ms | 249.54 ms | 135.98 ms |
| A50 Zipf r10 | 49.30 ms | 594.20 ms | 144.60 ms |
| A50 hot/cold r10 | 48.42 ms | 530.45 ms | 143.57 ms |

这说明 unlimited hot-cache 是很强的 raw-latency upper bound，ours 当前不能
claim 超过它；正确表述是：ours 超过 cache-limited all-cloud，并向
hot-cache upper bound 靠近。

## 8015 A100 hot-cache upper bound

释放 GPU3 上的 8013/8014 后，另启 8015：

- non-eager/CUDA graph。
- `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`。
- `max_loras=100`。
- `gpu_memory_utilization=0.85`。

A100 hot-cache 结果见
`strong_cloud_8015_a100_hot_cache_upper_bound_20260630.md/json`：

| scenario | hot p95 | cache-limited p95 | ours p95 |
|---|---:|---:|---:|
| A100 Zipf r10 | 56.12 ms | 415.57 ms | 147.14 ms |
| A100 hot/cold r10 | 41.81 ms | 444.67 ms | 143.07 ms |

这进一步确认：unlimited hot-cache 是 40-60 ms 级强上界；cost-anchored ours
仍比它慢约 91-101 ms，但比 cache-limited all-cloud 快 268-302 ms，并把
cloud LoRA exposure 从 1.0 降到 0.0。
