# Claim-Evidence Matrix for Edge-owned Multi-LoRA Serving

日期：2026-06-26

## 目标

本文 topic 的实验目标不是证明某一个单点优化，而是证明：

> edge-owned LoRA serving 需要同时考虑 communication granularity、precision transport、quality placement、adapter cache、multi-LoRA batching 和 unified scheduling。

下面的矩阵把每个设计点对应的 claim、已有证据、证据强度、限制和下一步实验放在一起，方便后续写 evaluation 和补实验。

## 总览

| design point | main claim | current strength | strongest evidence | remaining gap |
|---|---|---|---|---|
| Block-wise remote execution | per-layer remote LoRA 不可行，必须合并 block | 强 | 28/32 层逐层约 1.5-1.8s/token，block 后约 57-68ms/token | 需要接入真实 vLLM decode loop |
| Precision-aware transport | precision 是 payload/resource/latency-quality knob，不应固定 | 强 | INT8/INT4 task quality、trace replay、cost model、CUDA fused codec、mixed wire proxy | 需要真正 per-layer mixed wire 与 grouped execution |
| Quality-aware placement | LoRA 层选择影响质量，不能只用固定规则 | 中+ | Meow/Woof/Oink、3B GSM8K-50、generated GSM8K-style-200 precision manifest、random-k seed stability、1.5B/7B CSC ablation | 需要官方/更难样本、更难 CSC、更多 adapters 和 per-layer sensitivity |
| Cache-aware scheduling | 大 adapter cold load 会破坏 TTFT tail | 强 | 512MB adapter p95 cold load 126.64ms，cache/preload SLO 提升明显 | 需要真实 cache admission/prefetch worker |
| Multi-LoRA batching | 小 GEMM 单请求利用率低，合批能提高效率 | 强 | cuBLAS multi-LoRA per-request us 显著下降 | 需要接入 remote worker 的 dynamic batching |
| Unified scheduler | 单点策略会被其他瓶颈支配，需要联合优化 | 中强 | workload Pareto、trace-level dynamic precision、CUDA-cost-aware scheduler proxy、runtime hook、all-cloud weakness proxy | 需要真实 request-rate/concurrency scheduler benchmark |
| CUDA fused codec/compute | low-bit transport 必须融合 codec 和 compute 才能稳定转化为 latency gain | 强 | persistent CUDA worker 将 batch=8 INT4 compute 7.93ms -> 0.60ms，RTT 72.19ms -> 64.44ms | mixed wire 需要 grouped/fused segment execution |

## Design Point 1：Block-wise Remote Execution

### Claim

Naive per-layer remote LoRA is infeasible; remote LoRA must execute multiple LoRA layers as coarse blocks.

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| overlay per-layer remote | estimated token latency | hidden=5120/block=1 约 1802.53ms/token | `design_point_motivation_suite_20260626.json` |
| overlay block remote | estimated token latency | hidden=5120/block=32 约 68.22ms/token | `design_point_motivation_suite_20260626.json` |
| persistent NumPy worker replay | estimated token latency | Qwen3 proxy 28 layers block=1 约 1571.52ms，block=28 约 58.41ms | `remote_lora_block_persistent_numpy_qwen3_20260626.json` |
| persistent CUDA worker replay | batch=8 block28 | fixed INT8 RTT 66.74ms，fixed INT4 RTT 64.44ms，dynamic RTT 65.29ms | `remote_lora_trace_replay_cuda_backend_summary_20260626.json` |
| localhost lower bound | local RPC overhead | 亚毫秒级，说明 overlay RTT 是主要来源 | `comm_bench_localhost_qwen3_blockwise_20260625.json` |

### Current Conclusion

证据强度：强。

当前可以 claim：通信粒度是 remote LoRA 的首要系统瓶颈，block-wise execution 是必要设计。

### Remaining Gap

- persistent CUDA worker 已能加载真实 q/o-style LoRA 权重，但 block-wise path 还未覆盖完整真实 adapter 与 vLLM decode loop。
- 还需要把 block-wise remote LoRA 接入真实 serving pipeline。

## Design Point 2：Precision-aware Activation Transport

### Claim

FP16/INT8/INT4 不是简单的全局选择；precision 应该根据 payload、quality sensitivity、network profile 和 codec implementation 动态选择。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| Qwen3 Meow activation compression | bytes/error | INT8 bytes -50%，mean error 2.09%；INT4 mean error 31.11% | `real_activation_compression_qwen3_meow_20260625.json` |
| Qwen2.5-3B GSM8K activation profile | delta error | INT8 mean 0.0119，INT4 mean 0.2776 | `real_activation_compression_qwen2p5_3b_gsm8k_50_20260626.json` |
| 3B GSM8K-50 task precision | task hit rate | FP16/INT8 18/50，INT4 16/50，balanced 19/50 | `qwen2p5_3b_gsm8k_50_quality_summary_20260626.json` |
| 3B GSM8K precision manifest rerun | policy sweep | 8 个 policy 一次性跑通；none 16/50，fp16/int8/strict 18/50，balanced 19/50，int4/aggressive 16/50 | `quality_expansion_qwen2p5_3b_gsm8k_summary_20260628.json` |
| 3B generated GSM8K-style-200 precision | policy sweep | fp16 58/200，int8 57/200，int4 51/200，strict 58/200，balanced 59/200，aggressive 60/200，random 61/200；INT8 接近 FP16，全局 INT4 损失明显 | `quality_expansion_qwen2p5_3b_gsm8k_200_compact_20260628.json` |
| trace replay dynamic precision | payload | dynamic mean activation bytes 比 fixed INT8 少约 14.0% | `remote_lora_trace_replay_batch_sweep_20260626.json` |
| CUDA mixed wire bugfix | correctness | 修复 `mixed_balanced` 请求头误返回 INT4 dtype id 的问题，旧 mixed-wire sweep 不再作为正式证据 | `remote_lora_trace_replay_client.py` |
| grouped mixed CUDA backend | runtime | batch=8 mean RTT 185.03ms -> 71.45ms，batch=16 143.50ms -> 101.01ms | `remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json` |
| direct-body mixed encode | server-side encode | batch=8 encode 0.181ms -> 0.140ms，batch=16 0.259ms -> 0.187ms | `remote_lora_trace_replay_cuda_mixed_direct_encode_summary_20260626.json` |
| stable-window grouped/direct replay | end-to-end RTT | ping avg 56.15ms/mdev 0.50ms；batch=8 direct RTT 112.20ms -> 71.02ms；batch=16 direct server-side 更快但 p95 RTT 176.65ms -> 231.95ms | `p0_stable_grouped_direct_encode_summary_20260626.json` |
| per-block mixed wire plan smoke | wire layout | block4 plan 9 segments，fp16=4/int8=5，bytes factor 0.722；Jetson CUDA worker 成功消费 `mixed_plan` payload | `mixed_wire_plan_block4_balanced_qwen2p5_3b_gsm8k_20260626.json`, `p1_smoke_mixed_plan_block4_b8_5_20260626.json` |
| per-block mixed wire replay | layer/block wire | block4 mean RTT 151.03ms/p95 187.22ms；block8 mean RTT 163.66ms/p95 229.95ms；block4 payload 更小且 tail 更好 | `p1_per_block_mixed_wire_plan_summary_20260626.json` |
| overlay vs localhost | path sensitivity | LAN/localhost 下 INT8 更优，overlay/低带宽下 INT4 更优 | `remote_lora_cost_model_20260626.json` |

### Current Conclusion

证据强度：强。

当前可以 claim：precision 是一个 multi-dimensional knob，不是固定 INT8 或固定 INT4 能解决。scheduler 需要同时考虑 quality、bytes、network profile 和 codec cost。

### Remaining Gap

- 当前已有修复后的 mixed wire runtime A/B，但还不是真正 per-layer sensitivity placement。
- grouped mixed backend 已证明减少逐 segment B/GEMM overhead；旧 mixed-wire batch sweep 因 dtype id bug 仅保留为历史记录。
- direct-body encode 已降低 server-side encode；稳定窗口复测显示 batch=8 端到端也受益，但 batch=16 tail 仍可能恶化。
- 已完成 per-block mixed-wire plan 生成、smoke 和 block4/block8 200-request replay；还需要 layer granularity 与 fixed INT8/INT4 同窗口对照。
- 仍需要更少 segment 的 wire layout、dynamic batching 和真实 adapter weights。
- 已补 persistent CUDA worker batch=8 trace replay。
- 仍需要 per-layer/per-block mixed encoding。

## Design Point 3：CUDA Fused Codec and Compute

### Claim

Low-bit activation/delta transport 如果走 NumPy unpack/dequant，会被 codec overhead 限制；必须使用 fused CUDA codec + LoRA compute。当前证据主要针对 wire precision，不等同于已经把 LoRA A/B 权重量化成 INT4/INT8。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| CUDA decode-only | INT4 decode speedup | batch=8 INT4 decode 3.152ms -> 0.0104ms，302.9x | `cuda_lowbit_lora_fused_summary_20260626.json` |
| CUDA fused xA | xA latency | batch=8 INT4 fused xA 0.0506ms | `cuda_lowbit_lora_fused_summary_20260626.json` |
| naive full residual | bottleneck | naive B projection batch=8 约 3.48ms | `cuda_lowbit_lora_fused_full_summary_20260626.json` |
| fused xA + cuBLAS B | full residual | batch=8 INT4 0.0583ms，103.6x faster than NumPy worker | `cuda_lowbit_lora_fused_cublas_b_summary_20260626.json` |
| system projection | overlay RTT reduction | batch=8 INT4 projected 72.19ms -> 65.77ms | `project_cuda_backend_trace_replay_20260626.json` |
| persistent CUDA worker replay | real 5090->Jetson path | batch=8 INT4 compute 7.93ms -> 0.60ms，RTT 72.19ms -> 64.44ms | `remote_lora_trace_replay_cuda_backend_summary_20260626.json` |
| real q_proj LoRA weight replay | synthetic-vs-real | Jetson worker 加载真实 Qwen2.5-3B GSM8K layer0 q_proj A/B；real mean RTT 57.54ms vs synthetic same-shape 57.60ms，compute +0.002ms | `p2_real_adapter_weight_cuda_replay_summary_20260628.json` |
| real down_proj protocol replay | non-square module remote path | persistent CUDA worker protocol 支持 `out_features`；真实 down_proj 11008->2048 mean RTT 59.81ms，compute 0.846ms | `p2_real_adapter_module_protocol_summary_20260628.json` |
| real layer0 manifest sequencing suite | protocol coverage/cost | 7 个真实 layer0 modules 全部经 manifest orchestrator 跑通；独立 RPC mean RTT 合计约 410.86ms，server compute 合计约 4.30ms | `real_lora_module_protocol_suite_full200_compact_20260628.json` |
| real adapter block cost model | scheduler cost bridge | INT8 layer separate RPC 416.34ms vs aggregated RPC 74.34ms；36-layer full block projection 681.21ms/token，说明还需要 partial/scheduler | `real_adapter_block_cost_model_qwen2p5_3b_layer0_proxy_20260628.json` |
| real block-cost scheduler proxy | scheduler integration | 使用真实 module-shape block cost 后，full INT8 mean TTFT 998.65ms；dynamic 退到 partial INT4，mean TTFT 184.95ms 但质量 0.889 | `trace_level_real_block_cost_scheduler_summary_20260628.json` |
| real layer0 module-shape bench | module-specific in/out dims | 真实 layer0 七个 modules 总 mean compute 0.816ms；down_proj 0.336ms，q/o/k/v/up/gate 约 0.075-0.087ms | `cuda_real_lora_module_layer0_summary_20260628.json` |
| mixed wire dtype bugfix | correctness | 修复 mixed payload 被误标成 INT4 request dtype 的问题 | `remote_lora_trace_replay_client.py` |
| grouped mixed CUDA replay | implementation sensitivity | batch=8 mean RTT 185.03ms -> 71.45ms，p95 288.52ms -> 115.90ms；batch=16 mean RTT 143.50ms -> 101.01ms | `remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json` |
| direct-body encode | encode overhead | server-side encode batch=8 降约 0.041ms，batch=16 降约 0.072ms | `remote_lora_trace_replay_cuda_mixed_direct_encode_summary_20260626.json` |
| stable-window direct encode replay | RTT/encode | batch=8 direct mean RTT 降 41.18ms；batch=16 direct encode 降 0.033ms 但 p95 RTT 增 55.30ms | `p0_stable_grouped_direct_encode_summary_20260626.json` |
| provider-side codec Python vs CUDA | client codec overhead | 5090 rows7_hidden6144：Python INT4 encode mean 17.95ms/p95 50.05ms vs CUDA fixed-scale encode+d2h mean 0.0093ms/p95 0.0100ms；Python INT8 encode mean 0.456ms vs CUDA 0.010ms | `provider_codec_python_vs_cuda_5090_summary_20260628.json`, `python_provider_codec_bench_5090_20260628.jsonl`, `cuda_provider_codec_bench_5090_20260628.jsonl` |
| opt-in torch_cuda provider codec | runtime provider bridge | `EdgeLoRAResidualProvider(codec_backend="torch_cuda")` 已接入；5090 targeted pytest 4 passed；loopback 覆盖 FP16/INT8/INT4；真实 Jetson qkv INT4 provider smoke pass；真实 vLLM forward layer0 qkv INT4 pass；进一步和 scheduler-owned layer0 四模块 mixed wire 组合通过，qkv/gate_up INT8、o_proj INT4、down_proj FP16，provider calls=16，所有 provider meta 均记录 `torch_cuda` activation/delta codec | `edge_lora_provider_torch_cuda_codec_loopback_verify_20260628.json`, `edge_lora_provider_jetson_torch_cuda_codec_int4_smoke_20260628.json`, `vllm_forward_jetson_qkv_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_provider_config_includes_codec_backend or edge_lora_torch_cuda_codec_round_trip"` |

### Current Conclusion

证据强度：强。

当前可以 claim：CUDA fused codec + optimized B projection 可以把 worker 本地 compute/codec 从毫秒级降到亚毫秒级；接入 persistent TCP worker 后，batch=8 INT4 端到端 RTT 实测降低约 7.75ms，使系统瓶颈重新回到 network/payload/cache/scheduler。新增 provider-side codec 对照进一步说明，client/provider 侧如果仍用 Python/Torch 做 INT4 pack，会出现多毫秒甚至几十毫秒长尾；CUDA fixed-scale codec 上限在 0.01ms 量级。现在 provider 已有 opt-in `torch_cuda` fast path，并在 loopback、真实 Jetson qkv provider、真实 vLLM qkv forward，以及 scheduler-owned layer0 四模块 mixed-wire forward 中跑通；但它仍是 Torch/CUDA 原型，不是最终 C++/CUDA extension。这里的关键不是“INT4 天然更快”，而是 packed low-bit activation/delta 必须在 GPU kernel 中被直接消费，避免 CPU/NumPy codec 或完整 dequantized activation 物化。

### Remaining Gap

- 当前 CUDA worker 仍是单连接串行；已支持真实 q/o-style 方阵 LoRA 权重，已把 `down_proj` 非方阵 module 接入 persistent worker protocol，已完成 layer0 七 module 200-request manifest sequencing suite，并已生成 layer/block 聚合 cost model。
- grouped mixed xA + single cuBLAS B 已初步减少 segment execution overhead。
- direct-body encode 已减少 server-side encode；稳定窗口复测支持 batch=8 端到端收益，但 batch=16 tail 说明端到端收益不能只靠 encode 判断。
- 需要更少 segment 的 wire layout、dynamic batching、把真实 module-shape block cost 接入在线 scheduler，以及更深层/全层 vLLM decode-loop integration。
- 如果要 claim 原生硬件 INT4/INT8 GEMM 上限，还需要新增 adapter weight quantization + CUTLASS/cuBLASLt baseline；当前证据先支持 wire low-bit fused backend。

## Design Point 4：Quality-aware Layer Placement

### Claim

不同 LoRA layer/block 对任务质量贡献不同，因此 placement 不能只按固定 early/middle/late 规则。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| Meow/Woof/Oink ablation | target hit | late8 明显优于 early8 | `real_lora_meow_ablation_20260625/real_lora_meow_ablation_table_20260625.json` |
| 1.5B CSC | target hit | base/full 8/10，middle8 10/10 | `medium_large_manifest_results_20260625.json` |
| 3B GSM8K-50 | target hit | full 18/50，random 18/50，middle 15/50 | `qwen2p5_3b_gsm8k_50_quality_summary_20260626.json` |
| 3B GSM8K precision manifest | target hit | sensitivity-balanced 19/50，fp16/int8 18/50，int4 16/50；runner 已 manifest 化但仍是 50 samples | `quality_expansion_qwen2p5_3b_gsm8k_summary_20260628.json`, `quality_expansion_manifest_qwen2p5_3b_gsm8k_20260628.json` |
| 3B generated GSM8K-style-200 precision manifest | target hit | fp16 58/200，int8 57/200，int4 51/200；strict 58/200，balanced 59/200，aggressive 60/200；说明 INT8 接近 FP16，全局 INT4 风险更明显，mixed 需要 sensitivity 校准 | `quality_expansion_qwen2p5_3b_gsm8k_200_compact_20260628.json`, `quality_expansion_manifest_qwen2p5_3b_gsm8k_200_20260628.json` |
| 3B GSM8K-50 random stability | target hit | random-k8 seeds 1-5：16-18/50，mean 17.4/50 | `qwen2p5_3b_gsm8k_50_random_k8_stability_20260626.json` |
| 7B CSC | target hit | base already 10/10，当前数据 ceiling effect | `medium_large_manifest_results_3b7b_20260625.json` |

### Current Conclusion

证据强度：中。

当前可以 claim：层选择确实影响任务行为，且层重要性是 task/adapter dependent。3B GSM8K-50 的 random-k8 多 seed 结果说明 partial random placement 有机会接近 full，但并不稳定；middle8 明显偏弱，支持需要 profiling 而不是固定层段规则。200 条 generated GSM8K-style precision sweep 进一步支持 INT8 接近 FP16、全局 INT4 有稳定质量风险、mixed precision 需要 sensitivity-aware policy，而不能只靠固定 dtype。

### Remaining Gap

- 已完成 200 条 deterministic generated GSM8K-style arithmetic prompts；但它不是官方 GSM8K，仍需要更正式、更难 benchmark。
- 需要 top-k、leave-one-out、per-layer sensitivity profiling。

## Design Point 5：Cache-aware Scheduling

### Claim

Edge-owned adapter repository 可行，但大 adapter cold load 会破坏 TTFT tail；scheduler 必须 cache-aware。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| adapter cold load | p95 load | 512MB adapter p95 126.64ms | `cache_bench_jetson_512mb_20260625.json` |
| Zipf cache proxy | SLO/cache hit | no-cache SLO 0%，hot prefetch 可显著提升 | `workload_cache_scheduler_sim_20260626.json` |
| request-rate sweep | SLO/queue | 512MB/128 slots/8 req/s，batch4 SLO 73.3% vs batch1 46.4% | `workload_cache_scheduler_sweep_512mb_batch4_20260626.json` |

### Current Conclusion

证据强度：强。

当前可以 claim：adapter cache state 必须进入 scheduler，cold load 不能进入 decode critical path。

### Remaining Gap

- 当前是 proxy/simulation。
- 需要真实 cache admission、prefetch、eviction 与 persistent worker 结合。

## Design Point 6：Multi-LoRA / Multi-request Batching

### Claim

LoRA residual compute 单请求太小，边端 worker 需要 multi-request/multi-LoRA batching 才能提高利用率。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| cuBLAS single LoRA | compute latency | hidden/rank 扩展后仍是微秒到亚 0.1ms | `cublas_lora_compute_scaling_jetson_20260625.jsonl` |
| multi-LoRA cuBLAS | per-request latency | hidden=5120/rank=32，16 adapters x 8 reqs 约 2.83us/request | `cublas_multi_lora_batch_jetson_20260625.jsonl` |
| workload queue proxy | worker utilization | batch4 显著降低 queue tail 和 utilization | `workload_cache_scheduler_sweep_512mb_batch4_20260626.json` |

### Current Conclusion

证据强度：强。

当前可以 claim：边端 compute 不是主要瓶颈，但 batching 是把小 GEMM 变成可服务化 worker 的必要手段。

### Remaining Gap

- 需要把 batching 接入 persistent worker，而不是只在 standalone cuBLAS benchmark 中测。

## Design Point 7：Unified Scheduler / Pareto Tradeoff

### Claim

单点优化会被其他瓶颈支配，最终需要 unified scheduler 联合考虑 latency、cache、payload、quality 和 privacy。

### Evidence

| evidence | metric | result | source |
|---|---|---:|---|
| workload-level Pareto | quality/bytes/SLO | `ours_cache_batch_precision` 支配 fixed INT8 proxy | `unified_policy_pareto_512mb_r8_50q_20260626.json` |
| trace-level scheduler | SLO/bytes/quality | dynamic SLO-quality：SLO 77.1%，bytes 0.410，quality 1.013 | `trace_level_unified_scheduler_512mb_r8_20260626.json` |
| CUDA-cost scheduler proxy | bytes/quality/SLO | dynamic INT8-wire vs fixed INT8：bytes -23.6%，quality +0.011，SLO 基本持平 | `trace_level_cuda_cost_scheduler_summary_20260626.json` |
| real block-cost scheduler proxy | TTFT/quality/bytes | full real-adapter blocks 不满足 120ms SLO；dynamic 选择 partial INT4 降低 TTFT，但质量回落 | `trace_level_real_block_cost_scheduler_summary_20260628.json` |
| runtime-style scheduler prototype | per-request state machine | `RuntimeScheduler` 逐请求维护 cache/worker queue 并输出 chosen block/precision/placement；mean TTFT 184.95ms，选择 partial INT4 k8/b12 | `real_block_runtime_scheduler_prototype_summary_20260628.json` |
| vLLM decode-loop integration probe | scheduler/worker/LoRA boundary | 4 个 decode steps、19 个 scheduled request events、4 组 remote block calls；明确 `SchedulerOutput` metadata、`InputBatch.make_lora_inputs()` ordering 和 LoRA layer hook 位置 | `vllm_decode_loop_integration_probe_summary_20260628.json` |
| vLLM metadata plumbing + provider hook | runtime integration boundary | `SchedulerOutput.edge_lora_execution_metadata` 可选字段已加入，metadata 可从 `GPUModelRunner._update_states()` 写入 `InputBatch`，再进入 `LoRAMapping` 和 Punica wrapper；base/column/row LoRA linear residual 路径已有 provider hook，fake provider 可把 residual 加回 output；metadata-driven provider resolver 已接入 Punica base metadata update；layer/module targeting helper 和 runtime metadata materializer 已接入；verifier 全部 pass | `edge_lora_metadata_plumbing_verify_20260628.json` |
| vLLM socket residual provider | runtime backend boundary | `EdgeLoRAResidualProvider` 复用 persistent worker frame protocol；5090 loopback fake worker 返回 FP16 residual，hooked output sum=24.0，证明 socket residual 可加回 output | `edge_lora_provider_loopback_verify_20260628.json` |
| vLLM provider -> Jetson CUDA smoke | runtime backend boundary | provider 指向真实 Jetson CUDA worker：synthetic 3->4/rank2/block2 status pass；真实 Qwen2.5-3B GSM8K layer0 q_proj 2048->2048/rank64 status pass，backend=`cuda_real_weight_fused_xa_cublas_b` | `edge_lora_provider_jetson_smoke_20260628.json`, `edge_lora_provider_jetson_real_qproj_smoke_20260628.json` |
| metadata-driven provider resolver | runtime scheduler bridge | scheduler-style metadata 显式携带 `edge_lora_provider` 或 `edge_worker_host/port/rank` 时可创建/复用 provider；endpoint 切换会关闭旧 provider；同 batch 多 endpoint 会拒绝并要求先分组 | `edge_lora_provider_resolver_verify_20260628.json` |
| layer/module targeting | runtime layer bridge | metadata 支持 `module_names`、完整 `layer_names`、`layer_ids`、`layer_start/layer_end`、`module_suffixes`、`apply_all_layers`；没有 explicit target 的 provider metadata 不会默认触发所有层 RPC | `edge_lora_layer_filter_verify_20260628.json` |
| runtime metadata materializer | runtime scheduler bridge | `partial_int4_k8_b12` 可展开为 28-35 层 x 7 modules，共 56 个 layer names；inactive layer 不匹配；balanced k8 展开为 early4+late4；provider config/precision/block_layers 保留 | `edge_lora_runtime_metadata_materializer_verify_20260628.json` |
| decode-loop materialized metadata probe | runtime integration boundary | decode-loop probe 现在输出 `materialized_edge_lora_execution_metadata`；19 个 request events，每个 materialized 56 个 layer/module targets，policy 均为 `partial_int4_k8_b12` | `vllm_decode_loop_integration_probe_summary_20260628.json` |
| runtime metadata pytest | runtime integration boundary | 5090 CPU platform shim 下，`GPUModelRunner._update_states` 真实方法把 scheduler edge metadata 过滤后写入 `InputBatch`；`LoRAModelRunnerMixin.set_active_loras()` 把 metadata 传给 `LoRAMapping`；`PunicaWrapperBase._update_base_metadata()` 保存 metadata 并调用 provider resolver；`InputBatch` lifecycle、LoRA hook no-op/add residual/unmatched layer skip 均通过 | `tests/v1/worker/test_gpu_model_runner.py::test_update_states_edge_lora_execution_metadata`, `tests/v1/worker/test_gpu_model_runner.py::test_set_active_loras_forwards_edge_lora_execution_metadata`, `tests/v1/worker/test_gpu_input_batch.py::test_edge_lora_execution_metadata_lifecycle`, `tests/lora/test_layers.py -k "edge_lora or punica_base_metadata"` |
| 5090 vLLM runtime import | runtime environment | 清华源重装/补依赖后，`torch 2.11.0+cu128` CUDA 可用，`vllm._C` import pass；需要 `LD_LIBRARY_PATH` 包含 torch libs、`nvidia/cu13/lib` 和 CUDA12 runtime lib；runtime metadata pytest 8 passed | 5090 env check, `nvidia-cuda-runtime` CUDA13 runtime |
| 5090 real vLLM forward smoke | runtime environment | Qwen3-0.6B V1 engine 已真实加载模型、初始化 GPU KV cache 88,240 tokens，并完成一次 generate；为绕开 RTX 5090 SM12/CUDA12.8 下 FlashInfer sampler 兼容问题，设置 `VLLM_USE_FLASHINFER_SAMPLER=0`，elapsed 146.62s | `vllm_forward_smoke_qwen3_0p6b_5090_20260628.json` |
| 5090 real vLLM LoRA forward smoke | runtime LoRA boundary | Qwen3-0.6B + Meow LoRA，`enable_lora=True`，PunicaWrapperGPU 启动，LoRA Triton expand/shrink kernels JIT，generate pass，elapsed 32.81s | `vllm_forward_lora_smoke_qwen3_0p6b_meow_5090_20260628.json` |
| targeted metadata-driven provider -> Jetson real q_proj | runtime backend bridge | metadata 解析出 provider 且指定 `module_names=["q_proj"]` 后连接真实 Jetson q_proj worker，2048->2048/rank64 status pass，backend=`cuda_real_weight_fused_xa_cublas_b` | `edge_lora_metadata_driven_jetson_smoke_20260628.json` |
| runtime bridge materializer -> Jetson real q_proj | runtime scheduler/backend bridge | scheduler-style decision 先 materialize 成 `layer_names=["model.layers.0.self_attn.q_proj"]`、`module_names=["q_proj"]` 和 `edge_lora_provider`，再由 provider resolver 连接 Jetson 真实 q_proj worker；residual shape `[1,2048]`，backend=`cuda_real_weight_fused_xa_cublas_b`，elapsed 119.67ms，status pass | `edge_lora_runtime_bridge_jetson_verify_20260628.json` |
| runtime path InputBatch -> Punica -> Jetson real q_proj | runtime scheduler/backend bridge | 真实 `InputBatch` 保存 materialized metadata，`set_active_loras()` 生成 `LoRAMapping`，Punica base 保存 metadata 并解析 provider，LoRA hook 调 Jetson 真实 q_proj worker；residual shape `[1,2048]`，backend=`cuda_real_weight_fused_xa_cublas_b`，elapsed 117.45ms，status pass | `edge_lora_runtime_path_jetson_verify_20260628.json` |
| real vLLM V2 LoRA forward metadata hook | runtime integration boundary | Qwen3-0.6B + Meow LoRA 真实 V2 forward 中注入 `SchedulerOutput.edge_lora_execution_metadata`，metadata 进入 Punica/LoRA hook 并触发 fake zero residual provider；真实 request metadata key=1，provider calls=112，`qkv_proj` calls=112，首层 shape `[7,1024] -> [7,4096]`。同时暴露 Qwen3 adapter 的 `q_proj/k_proj/v_proj` 在 runtime 中会 fused 为 `qkv_proj` | `vllm_forward_edge_metadata_smoke_qwen3_0p6b_meow_5090_20260628.json` |
| Qwen3 fused-qkv real-weight export | runtime fused-layer bridge | 从 Meow LoRA layer0 的 `q_proj/k_proj/v_proj` 构造 runtime `qkv_proj` block-diagonal LoRA；worker-layout A/B 为 `[1024,24]` 和 `[4096,24]`，scaling=2.0，保留 q/k/v output ranges | `qwen3_meow_layer0_fused_qkv_manifest_20260628.json`, `export_fused_qkv_lora_weights.py` |
| Jetson fused-qkv provider smoke | runtime backend boundary | provider 指向 Jetson CUDA worker 并加载 Qwen3 Meow layer0 fused-qkv 真实权重；rows=7, in=1024, out=4096, rank=24，residual shape `[7,4096]`，backend=`cuda_real_weight_fused_xa_cublas_b`，status pass | `edge_lora_provider_jetson_qwen3_fused_qkv_smoke_20260628.json` |
| real vLLM V2 LoRA forward -> Jetson fused qkv | runtime integration boundary | Qwen3-0.6B + Meow LoRA 真实 V2 forward 中，scheduler metadata 只 target `model.layers.0.self_attn.qkv_proj`，LoRA hook 调 Jetson CUDA worker 的 fused-qkv 真实权重；provider calls=4，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，生成文本 `A. Meow`，status pass | `vllm_forward_jetson_qkv_smoke_qwen3_0p6b_meow_20260628.json` |
| layer-routed edge provider | runtime scheduler/backend bridge | 新增 `LayerRoutedEdgeLoRAResidualProvider` 和 `edge_lora_providers` metadata，可按完整 layer name 选择不同 socket provider；pytest 覆盖按层 dispatch、resolver 创建、相同配置复用 | `tests/lora/test_layers.py -k "edge_lora or punica_base_metadata"` |
| real vLLM V2 LoRA forward -> two Jetson qkv workers | runtime integration boundary | Qwen3-0.6B + Meow LoRA 真实 V2 forward 中，metadata 将 `model.layers.0.self_attn.qkv_proj` 路由到 9160、`model.layers.1.self_attn.qkv_proj` 路由到 9161；两个 Jetson worker 分别加载 layer-specific fused qkv 真实权重；calls_by_layer=4/4，calls_by_port=4/4，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass | `vllm_forward_jetson_qkv_multilayer_smoke_qwen3_0p6b_meow_20260628.json`, `qwen3_meow_layer1_fused_qkv_manifest_20260628.json` |
| worker-layout single module export | runtime module bridge | 新增 `export_worker_lora_module_weights.py`，兼容 `.bin/.safetensors` PEFT adapter，把 A 从 `[rank,in]` 转成 worker layout `[in,rank]`；Qwen3 Meow layer0 `o_proj` 导出为 A `[2048,8]`、B `[1024,8]`、scaling=2.0 | `qwen3_meow_layer0_o_proj_manifest_20260628.json` |
| real vLLM V2 LoRA forward -> Jetson qkv+o_proj | runtime integration boundary | Qwen3-0.6B + Meow LoRA 真实 V2 forward 中，metadata 将 layer0 `qkv_proj` 路由到 9170、`o_proj` 路由到 9171；两个 Jetson worker 分别加载真实 layer0 attention LoRA 权重；calls_by_layer=4/4，calls_by_port=4/4，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass | `vllm_forward_jetson_qkv_o_proj_smoke_qwen3_0p6b_meow_20260628.json`, `qwen3_meow_layer0_o_proj_manifest_20260628.json` |
| real vLLM V2 LoRA forward -> Jetson layer0 full runtime modules | runtime integration boundary | Qwen3-0.6B + Meow LoRA 真实 V2 forward 中，metadata 将 layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 分别路由到 9180/9181/9182/9183；Jetson workers 加载真实 layer0 adapter weights，`gate_up_proj` 由 PEFT `gate_proj/up_proj` fused 导出；四个 module 各 4 calls，总 provider calls=16，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass | `vllm_forward_jetson_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `qwen3_meow_layer0_gate_up_proj_manifest_20260628.json`, `qwen3_meow_layer0_down_proj_manifest_20260628.json` |
| scheduler-materialized real vLLM forward -> Jetson layer0 full runtime modules | runtime scheduler/backend bridge | materializer 新增 per-module/per-layer provider routing；scheduler decision `layer_ids=[0]` + `module_names=[qkv_proj,o_proj,gate_up_proj,down_proj]` 被展开成四个 `layer_names` 和 module-specific `edge_lora_providers`，再注入真实 V2 `SchedulerOutput`；真实 forward 中四个 module 各 4 calls，总 provider calls=16，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass；targeted pytest 2 passed | `vllm_forward_scheduler_materialized_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `edge_lora_runtime_metadata_materializer_verify_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_materializer or edge_lora_resolver_creates_layer_routed_provider"` |
| scheduler-owned metadata hook real vLLM forward -> Jetson layer0 full runtime modules | runtime scheduler/backend bridge | 新增 `edge_lora_scheduler_policy` 从 `SamplingParams.extra_args` -> `EngineCoreRequest` -> `Request` -> `Scheduler.schedule()`；scheduler 自己 materialize 到 `SchedulerOutput.edge_lora_execution_metadata`，真实 forward 不再 monkeypatch `execute_model()` 注入 metadata；四个 module 各 4 calls，总 provider calls=16，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass | `edge_lora_scheduler_hook_verify_20260628.json`, `vllm_forward_scheduler_hook_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json` |
| auto scheduler candidate real vLLM forward -> Jetson layer0 full runtime modules | runtime scheduler policy choice | scheduler policy envelope 携带 `auto_candidates`，chooser 在 latency budget 240ms 和 min quality 0.9 下选中 `layer0_full_runtime_balanced_int8`；真实 forward 中观测到 `auto_policy_selected=["layer0_full_runtime_balanced_int8"]`、`chosen_precision=["int8"]`，layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 四个 module 各 4 calls，总 provider calls=16，backend 全部为 `cuda_real_weight_fused_xa_cublas_b`，status pass | `edge_lora_scheduler_hook_verify_20260628.json`, `vllm_forward_auto_scheduler_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_materializer_selects_auto_candidate or edge_lora_materializer_auto_candidate_falls_back_to_latency or edge_lora_materializer_adds_routed_providers_by_module"` |
| scheduler chosen precision -> real provider wire dtype | runtime wire precision bridge | provider 从 matched scheduler metadata 读取 `chosen_precision`，支持 FP16/INT8/INT4 wire；loopback verifier 记录 dtype_id 0/1/2 和 activation bytes 12/10/7；真实 auto forward 中 selected INT8 触发 `request_wire_dtype=["int8"]`、`request_dtype_id=[1]`，provider calls=16，backend 全部为 Jetson real-weight CUDA worker | `edge_lora_provider_loopback_verify_20260628.json`, `vllm_forward_auto_scheduler_layer0_full_modules_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_provider_uses_metadata_wire_precision or edge_lora_provider_rejects_conflicting_wire_precision"` |
| real vLLM per-layer mixed wire -> Jetson qkv workers | runtime wire precision bridge | 同一个真实 request 携带 `wire_dtypes_by_layer`：layer0 `qkv_proj` 使用 INT8/dtype_id=1，layer1 `qkv_proj` 使用 INT4/dtype_id=2；两个 Jetson worker 加载 layer-specific fused-qkv 真实权重，各 4 calls；INT4 layer 的 activation/delta bytes 约为 INT8 layer 一半 | `vllm_forward_jetson_qkv_multilayer_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_provider_uses_layer_wire_dtype_map or edge_lora_materializer_adds_wire_dtypes_by_layer"` |
| scheduler-owned real vLLM per-layer mixed wire -> Jetson qkv workers | runtime wire precision bridge | 同一个真实 request 的 `wire_dtypes_by_layer` 从 `SamplingParams.extra_args["edge_lora_scheduler_policy"]` 进入 `Request`，由 `Scheduler.schedule()` materialize 到 `SchedulerOutput.edge_lora_execution_metadata`，无 `execute_model()` metadata monkeypatch；layer0 `qkv_proj` 使用 INT8/dtype_id=1，layer1 `qkv_proj` 使用 INT4/dtype_id=2；calls_by_port=9160/9161 各 4 次，provider calls=8，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` | `vllm_forward_scheduler_hook_qkv_multilayer_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_provider_uses_layer_wire_dtype_map or edge_lora_materializer_adds_wire_dtypes_by_layer"` |
| scheduler-owned real vLLM layer0 multi-module mixed wire | runtime wire precision bridge | 同一个真实 request 的 `wire_dtypes_by_module` 由 `Scheduler.schedule()` 展开到 layer0 `qkv/o/gate_up/down` 四个 runtime modules；qkv/gate_up 使用 INT8/dtype_id=1，o_proj 使用 INT4/dtype_id=2，down_proj 使用 FP16/dtype_id=0；四个 Jetson workers 加载真实 layer0 module 权重，各 4 calls，总 provider calls=16，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` | `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`, `tests/lora/test_layers.py -k "edge_lora_materializer_adds_wire_dtypes_by_layer or edge_lora_provider_uses_layer_wire_dtype_map"` |
| scheduler-owned real vLLM layer0 multi-module mixed wire + torch_cuda codec | runtime codec/wire bridge | 同一个真实 request 同时使用 scheduler-owned `wire_dtypes_by_module` 和 provider `codec_backend=torch_cuda`；qkv/gate_up 使用 INT8，o_proj 使用 INT4，down_proj 使用 FP16；四个真实权重 Jetson workers 各 4 calls，总 provider calls=16，provider meta 显示 activation/delta codec 均为 `torch_cuda`，backend 全部为 `cuda_real_weight_fused_xa_cublas_b` | `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json` |
| multi-request real vLLM layer0 multi-module mixed wire + torch_cuda codec | runtime batching bridge | 3 个 prompts 共享同一个 scheduler-owned mixed-wire policy；vLLM 将请求 batch 到每步 hidden-state provider call 中，provider calls=16 而非 48；四个 module 各 4 calls，首步 qkv activation bytes 23556、后续 decode step 3076，说明多请求主要增加 batched rows/payload 而不是 RPC 次数 | `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json` |
| all-cloud weakness vs ours proxy | p95/SLO/privacy/memory | adapter=10/50/100、Zipf alpha=1.2、2/4/8/16 req/s、cloud cache=8、edge cache=128。cloud_workers=4 且 cloud miss=100ms 时，optimized target p95 TTFT 比 cache-limited cloud 低 28.55ms，12/12 场景 p95 更好但 SLO 只赢 3/12；cloud miss=500ms 时 p95 低 428.55ms，p95/SLO 都是 12/12 更好。current measured 在 100ms miss 下仍慢 62.66ms，说明当前原型还不能支撑最终性能 claim | `cloud_weakness_vs_ours_report_20260629.md`, `cloud_weakness_vs_ours_sensitivity_summary_20260629.json`, `cloud_weakness_vs_ours_scheduler_sim.py` |
| real RPC replay | runtime feasibility | dynamic decisions 可真实 5090->Jetson replay | `remote_lora_trace_replay_summary_20260626.json` |
| dtype-aware cost model | policy choice | low RTT 选 INT8，low bandwidth/overlay 选 INT4 | `remote_lora_cost_model_20260626.json` |

### Current Conclusion

证据强度：中强。

当前可以 claim：scheduler 需要逐请求、网络感知、质量感知地选择 precision/cache/batch policy。接入 CUDA backend 实测代价后，dynamic policy 仍能在 SLO 基本持平时减少 activation bytes；修复 mixed dtype id 后，grouped mixed backend 进一步证明 implementation choice 会显著改变 RTT 和 tail。进一步接入真实 module-shape block cost 后，full adapter remote block 显著超出 120ms TTFT SLO，说明 scheduler 必须做更激进的 partial placement、precision/cache/batch 联合选择，而不是只把完整 adapter 合成一个大 block。最新 runtime 证据已经把 policy 入口从手工 metadata 注入前移到 `SamplingParams.extra_args` -> `Request` -> `Scheduler.schedule()`，并能从候选 policy 中自动选择满足约束的 `balanced_int8` 后触发真实 vLLM forward 的 Jetson real-weight path；`chosen_precision` 也已从 metadata 进一步接到 provider wire dtype，真实 auto forward 发送 INT8 wire 到 Jetson worker；`wire_dtypes_by_layer` 证明同一个 request 内可以由 scheduler-owned metadata 按 layer 发送 INT8/INT4 mixed wire，`wire_dtypes_by_module` 进一步证明同一层不同 module 也可以按真实 shape 选择 INT8/INT4/FP16；最新组合实验说明该 mixed-wire policy 可以和 provider-side `torch_cuda` codec fast path 同时工作。多请求 smoke 还说明，vLLM 会把多个 prompt 聚合成 batched hidden-state 调用，提升利用率的关键不是让 RPC 数随请求数线性增加，而是控制 batched rows/payload、worker 并发和 request-rate tail。新增 all-cloud weakness proxy 把最终目标说清楚：hot-cache all-cloud 仍是 raw latency 上界；our 要逼近它，同时在多 adapter、cloud cache 受限、hot/cold switching 的场景下超过 cache-limited all-cloud。optimized target 已在 p95 tail 上支持这个方向，current measured 还需要继续做 fused codec、persistent worker、grouped/fused encode 和真实 request-rate benchmark。

### Remaining Gap

- 已有最小 runtime-style scheduler prototype、vLLM decode-loop integration probe、runtime metadata materializer、optional metadata plumbing、metadata-driven provider resolver、layer/module targeting、provider residual hook、socket loopback provider，以及 provider 指向真实 Jetson CUDA worker 的独立 smoke；metadata 已能到 LoRA mapping/Punica wrapper/layer hook boundary，并可创建真实 Jetson CUDA residual provider。
- 真实 vLLM V2 LoRA forward 已能启用 scheduler-owned metadata，并通过 layer-routed provider 在 layer0/1 runtime `qkv_proj`、layer0 `qkv_proj/o_proj/gate_up_proj/down_proj` 上调用多个 Jetson CUDA workers 的真实 LoRA 权重；`auto_candidates` 也能在 scheduler hook 内根据 latency/quality 约束选出 `balanced_int8`，并在真实 forward 中驱动 provider 发送 INT8 wire；`wire_dtypes_by_layer` 已验证 layer0/1 qkv 的 scheduler-owned per-layer INT8/INT4 mixed wire，`wire_dtypes_by_module` 已验证 layer0 四个 runtime modules 的 INT8/INT4/FP16 mixed wire，且该路径已和 opt-in `torch_cuda` provider codec 组合验证。多请求 batched forward 已通过，但还不是 request-rate/concurrency sweep。provider-side CUDA codec 上限已通过独立 5090 bench 证明；但候选集合仍由离线实验/外部策略提供，codec 还不是 C++/CUDA extension，尚未在真实 forward 中按在线 precision、block、batch、cache、network 和全层/all-module 权重路由执行完整 scheduler policy。
- 5090 已修复到 `vllm._C` 可 import，runtime metadata pytest 仍通过；真实 Qwen3-0.6B base forward、本地 LoRA forward、metadata-driven fake-provider forward、layer0 Jetson fused-qkv forward、layer0/1 routed Jetson fused-qkv forward、layer0 qkv+o_proj routed forward 均已跑通。Jetson `.venv` 当前仍是 Python 3.8 且缺 torch，不能 py_compile 当前 vLLM `gpu_model_runner.py` 的新语法，但 CUDA worker 不依赖 Jetson Python vLLM 环境。
- Qwen/Qwen3 这类模型在 vLLM runtime 中会把 adapter 语义上的 `q_proj/k_proj/v_proj` fused 到 `qkv_proj`；当前已用 layer0/1 block-diagonal fused adapters 证明可行，后续 scheduler/materializer 需要把该映射泛化到更多层和更多 module。
- 需要 request-rate sweep 下真实 persistent multi-connection CUDA worker 端到端数据；当前 worker 原型每轮连接后会关闭，适合 smoke，不适合并发压测。
- all-cloud weakness proxy 还不是 production benchmark；最终必须补真实 vLLM multi-adapter load/eviction、cloud cache-limited baseline、our edge cache/prefetch，以及 TTFT/TPOT/p95/p99/SLO/throughput/memory/privacy metrics。
- real block-cost scheduler 仍是 trace-level proxy；其质量 retention 来自 50-sample GSM8K manifest，需要更大 benchmark 校准。

## 最终 Evaluation 应覆盖的 Baseline

| baseline group | baselines |
|---|---|
| end-to-end placement | no_lora, all_cloud_full_lora, all_edge_full_model, hybrid_edge_owned_lora |
| communication granularity | edge_lora_remote_per_layer, edge_lora_remote_block_fp16 |
| precision | FP16, INT8, INT4, random mixed, sensitivity-balanced, dynamic SLO-quality |
| placement | fixed early/middle/late/random/top-k/leave-one-out |
| cache | no-cache, LRU, static hot prefetch, scheduler-managed cache |
| batching | batch1, batch4/8, multi-LoRA grouped batching |
| runtime backend | NumPy worker, CUDA fused codec/xA, fused xA + cuBLAS B, persistent CUDA worker, grouped mixed fused backend, CUTLASS/cuBLASLt low-bit upper bound |
| system | vLLM/S-LoRA all-cloud, InfiniLoRA-like disaggregation if comparable |

备注：`all_edge_full_model` 表示 base model + LoRA 都在 64GB Jetson 上运行，是隐私上界 baseline；`edge_lora_remote_*` 表示 base 在 5090、LoRA 在 Jetson 的 remote LoRA 路径，二者不能混用。

### 2026-06-29：all-edge full model baseline

使用同一份 `Transformers + PEFT` baseline 脚本，在 Jetson 64GB 与 5090 上跑
Qwen2.5-1.5B-Instruct base-only/base+CSC LoRA，以及 Qwen2.5-3B-Instruct
base-only/base+GSM8K LoRA、Qwen2.5-7B-Instruct base-only/base+CSC LoRA。
下面的 steady 数字去掉每个配置的第一条 warmup request。

| path | setting | steady TTFT | steady TPOT | tokens/s | peak reserved |
|---|---|---:|---:|---:|---:|
| Jetson all-edge | 1.5B base | 68.67 ms | 65.13 ms | 15.30 | 3.06 GiB |
| Jetson all-edge | 1.5B + CSC LoRA | 131.88 ms | 128.56 ms | 7.77 | 3.12 GiB |
| 5090 all-cloud | 1.5B base | 29.39 ms | 25.16 ms | 39.71 | 2.93 GiB |
| 5090 all-cloud | 1.5B + CSC LoRA | 53.92 ms | 50.61 ms | 19.68 | 2.99 GiB |
| Jetson all-edge | 3B base | 86.41 ms | 83.23 ms | 11.99 | 6.00 GiB |
| Jetson all-edge | 3B + GSM8K LoRA* | 170.59 ms | 159.11 ms | 6.26 | 6.59 GiB |
| 5090 all-cloud | 3B base | 39.83 ms | 33.28 ms | 29.79 | 5.82 GiB |
| 5090 all-cloud | 3B + GSM8K LoRA* | 73.56 ms | 65.58 ms | 15.13 | 6.45 GiB |
| Jetson all-edge | 7B base | 98.91 ms | 95.62 ms | 10.44 | 14.35 GiB |
| Jetson all-edge | 7B + CSC LoRA | 133.36 ms | 130.25 ms | 7.67 | 14.51 GiB |
| 5090 all-cloud | 7B base | 40.87 ms | 34.71 ms | 28.50 | 14.21 GiB |
| 5090 all-cloud | 7B + CSC LoRA | 56.20 ms | 52.30 ms | 19.03 | 14.36 GiB |
| Jetson all-edge | 7B base BF16 | 154.12 ms | 174.68 ms | 6.28 | 14.35 GiB |
| Jetson all-edge | 7B + CSC LoRA BF16 | 190.11 ms | 156.44 ms | 6.50 | 14.51 GiB |
| 5090 all-cloud | 7B base BF16 | 26.30 ms | 22.38 ms | 44.20 | 14.21 GiB |
| 5090 all-cloud | 7B + CSC LoRA BF16 | 62.89 ms | 56.35 ms | 18.00 | 14.36 GiB |

source: `all_edge_vs_cloud_qwen2p5_1p5b_csc_summary_20260629.json`,
`all_edge_vs_cloud_qwen2p5_3b_gsm8k_summary_20260629.json`,
`all_edge_vs_cloud_qwen2p5_7b_csc_summary_20260629.json`,
`all_edge_qwen2p5_7b_fp16_vs_bf16_summary_20260629.json`,
`all_edge_transformers_lora_baseline.py`

`*` 3B GSM8K adapter 原始 checkpoint 含有 0-size 的 `embed_tokens/lm_head`
tensor，`Transformers + PEFT` baseline 使用 sanitized copy 去掉这两个 target
modules；原始 adapter 加载失败记录在
`all_edge_jetson_qwen2p5_3b_gsm8k_lora_20260629.json`。

当前可以 claim：对 1.5B/3B/7B 来说，64GB Jetson 的问题不是容量；base+LoRA
能本地运行，1.5B+LoRA 峰值 reserved 约 3.12 GiB，3B+LoRA 约 6.59 GiB，
7B+LoRA 约 14.51 GiB。但同一脚本下 Jetson full LoRA steady TPOT 约为 5090
的 2.4-2.5x，tokens/s 约为 5090 的 39-41%。因此 all-edge 是必要隐私上界
baseline，而 hybrid edge-owned LoRA 的系统动机应表述为
latency/throughput/resource Pareto，而不是简单容量不足。剩余缺口是 vLLM
all-edge、batch/concurrency、KV cache 和功耗。7B 的 Jetson FP16
Transformers 输出异常已通过 BF16 修复，因此 7B 质量可信 all-edge baseline
应使用 BF16 或 vLLM 路径。

## 下一步最高优先级实验

1. **Grouped/fused mixed CUDA backend**
   - 已完成 grouped xA + single cuBLAS B 初版，batch=8/16 mean 与 p95 RTT 均明显下降。
   - direct-body encode 已降低 server-side encode。
   - 已在稳定窗口复测 grouped-current vs direct-body encode：batch=8 端到端受益，batch=16 tail 仍恶化。
   - 下一步做更少 segment 的 per-layer/per-block wire layout 和 dynamic batching。

2. **Persistent CUDA worker replay expansion**
   - 已完成 batch=8 overlay replay。
   - 已新增 `export_real_lora_weights.py`，可从 PEFT safetensors 导出真实 A/B/scaling manifest。
   - 真实 3B GSM8K adapter smoke：rank=64，scaling=0.25，`q_proj/o_proj` 为 2048->2048。
   - Jetson worker 已可加载真实 `q_proj` A/B 权重；real vs synthetic same-shape compute/RTT 基本一致。
   - 已新增真实 layer0 module-shape CUDA bench，覆盖 k/v/up/down/gate 非方阵 module。
   - Persistent worker protocol 已支持可选 `out_features` 和 `--weight-in/--weight-out`，真实 `down_proj` 11008->2048 已完成 200-request replay。
   - 已新增 `run_real_lora_module_protocol_suite.py`，layer0 七个真实 module 的 200-request manifest sequencing suite 全部跑通。
   - 已新增 `build_real_adapter_block_cost_model.py`，把 module-level 结果聚合为 layer/block-level scheduler cost。
   - 已新增 `trace_level_real_block_cost_scheduler_sim.py`，把真实 module-shape block cost 接入 trace-level scheduler。
   - 已新增 `real_block_runtime_scheduler_prototype.py`，把 trace-level policy 推进到逐请求 runtime-style state machine。
   - 已新增 `vllm_decode_loop_integration_probe.py`，把 runtime decision 映射到 `SchedulerOutput`、`InputBatch.make_lora_inputs()` 和 LoRA layer hook 边界。
   - 下一步把可选 metadata 字段接进真实 `SchedulerOutput`，并实现 LoRA layer remote residual hook；同时补 concurrent requests 和 request-rate sweep。

3. **Per-layer mixed wire encoding**
   - 已新增 `build_mixed_wire_plan.py` 和 `mixed_plan` replay client path。
   - 已完成 block4/block8 200-request replay，证明 wire payload 不再是 row-level proxy。
   - 下一步补 fixed INT8/INT4 同窗口对照，并接真实 quality sensitivity。

4. **Quality benchmark expansion**
   - 已新增 `run_precision_quality_manifest.py` 和 Qwen2.5-3B GSM8K manifest。
   - 8 个 precision policy 已在 50 prompts 上跑通：balanced 19/50，fp16/int8/strict 18/50，int4/aggressive 16/50。
   - 已完成 200 条 deterministic generated GSM8K-style arithmetic prompts：fp16 58/200，int8 57/200，int4 51/200，balanced 59/200，aggressive 60/200。
   - 这证明了 benchmark runner/manifest 流程可复用，并完成了一轮样本规模扩展；但该题集不是官方 GSM8K。
   - GSM8K/math 继续换官方/更难样本。
   - CSC 换更难集。
   - 加更多 adapter 和任务。

5. **Real scheduler prototype**
   - 输入 network profile、cache state、quality sensitivity、backend cost。
   - 输出 block size、precision、cache/prefetch、batching plan。
