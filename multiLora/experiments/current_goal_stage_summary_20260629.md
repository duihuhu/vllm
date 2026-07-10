# 当前目标阶段总结（2026-06-29）

这份文档用于收束当前阶段目标：把已经完成的实验、能支持的结论，以及下一阶段还必须补的任务放在一页内。

2026-06-30 新增 `final_goal_requirement_audit_20260630.md/json`，按目标逐项审计了所有 requirement：10/50/100 adapters、Zipf/hot-cold、request-rate sweep、cloud cache limit、edge cache/prefetch、TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy。总体状态是 `partially_proven_for_cache_limited_weak_scenarios_not_complete`：已经能支撑 cache-limited weak scenario 的 p95 优势和 privacy boundary，但还不能标记最终目标完成，因为 production real-residual 10/50/100 request-rate、hot-cache parity 和 SLO claim 仍未完全闭环。

随后补了更保守的 8016 longtrace：`openai_8016_targeted_break_qkv_longtrace_summary_20260630.md/json` 和 `production_targeted_8016_longtrace_anchor_proof_20260630.md/json`。这次使用 24 requests、2 req/s、16 条 provider trace，而不是早期 5 条 trace。longtrace provider RTT 为 mean 334.01 ms、p95 966.58 ms、p99 985.53 ms；serving p95 TTFT 为 2116.78 ms。用 long mean RTT anchor，cloud miss=500 ms 下仍能取得 12/12 p95 wins；但 long p95/p99 RTT anchor 都是 0/12 p95 wins。overlap sensitivity 显示：必须隐藏约 75% remote RTT 才能恢复 12/12 p95 wins，隐藏约 90% 才能达到 12/12 SLO wins。因此后续文档里的保守门槛应以 longtrace 为准，而不是早期 5-call anchor。

又补了一个短 production request-rate sweep：`openai_8016_targeted_break_qkv_rate_sweep_summary_20260630.md/json`。同一个 8016 qkv-only targeted-break path，固定每点 12 requests、2 decode tokens，扫描 1/2/4 req/s。结果是 rate=1/2/4 的 p95 TTFT 分别为 1861.73/1354.90/590.42 ms，provider p95 RTT 分别为 903.33/620.09/274.59 ms，SLO 分别为 0.167/0.167/0.333。这个短 sweep 没显示 tail 随 request rate 单调恶化，反而说明当前 tail 受 provider/socket/serving 抖动与 batching 形状影响；provider compute 仍只有约 0.5-0.6 ms。因此下一步不是“加算力”，而是把 batching/overlap/fused provider 做成可稳定隐藏 tail 的 scheduler。

最后把 longtrace p95 anchor 的优化目标放回完整 cache grid，新增 `longtrace_optimized_scheduler_cache_grid_20260630.md/json`。在 cloud slots=2/8、edge slots=2/8、cloud miss=100/500 ms、10/50/100 adapters、2/4/8/16 req/s 下，隐藏 75% RTT 时，cloud miss=500 ms 的四个 cache 组合合计 48/48 p95 wins，但 SLO wins 为 0/48；隐藏 90% RTT 时，cloud miss=500 ms 仍为 48/48 p95 wins，SLO wins 提升到 36/48。cloud miss=100 ms 即使 90% hidden 也只有 2/48 p95 wins。这个 grid 说明最终系统需要两个组件同时成立：fused/overlap 隐藏 provider RTT，edge cache/prefetch 减少 edge load tail；只做其中一个都不够。

同样的 longtrace optimized target 也接入 hot/cold，新增 `hotcold_longtrace_optimized_20260630.md/json`。在真实 A100 hot/cold 100-adapter artifact 上，隐藏 75% long-p95 RTT 后，prefetch 和 edge-cache-limited 都低于 cache-limited cloud p95，但 p95 仍高于 200 ms；隐藏 90% 后，prefetch p95 TTFT 为 143.21 ms，edge-cache-limited p95 TTFT 为 168.43 ms，二者都通过 p95<=200 的 SLO proxy。这和 Zipf optimized grid 一致：75% hidden 主要支撑 p95 claim，90% hidden 才开始支撑 SLO-oriented claim。

## 零、最终目标判定标准

最终目标是：通过 partial / mixed / cache / batch scheduler 去逼近 all-cloud hot-cache 性能，同时保留 edge-owned adapter 的隐私和部署优势。性能目标不能停留在“hybrid 可运行”或“为了隐私接受明显变慢”，而应该做到两层：第一，和 all-cloud hot-cache 的性能差距足够小，最好接近同级；第二，在 cloud cache-limited、large-catalog、hot/cold switching 等 all-cloud 弱点场景中，our 应该达到和 cloud 差不多，甚至比对应 cloud baseline 更好。

因此后续实验不能只证明“Jetson 能算 LoRA”或“hybrid 比 all-edge 快”，而要围绕三类 baseline 判断：

| baseline | 作用 | 期望结论 |
|---|---|---|
| all-cloud hot-cache | 理想 raw-latency 上界 | our 尽量逼近，最终目标是 gap 足够小 |
| all-cloud cache-limited | 多 adapter/多租户时更真实的 cloud 弱点 baseline | our 在 p95/p99、SLO、cloud memory、adapter privacy 上超过它 |
| all-edge Jetson | 资源受限部署 baseline | 说明为什么 base model 不应全放边端，但不是最终主对比对象 |

最终判定方式应固定为：`our vs all-cloud hot-cache` 用来衡量“接近 cloud raw performance”的程度，`our vs all-cloud cache-limited` 用来衡量“是否在真实多 adapter 场景中比 cloud 更好”。因此后续 partial/mixed/cache/batch scheduler 的每个优化，都应该回答它把 p95/p99 tail、TPOT、throughput、SLO 或 cloud-side adapter exposure 推近了哪一个目标。真正可写成论文主结论的形态应是：our 的性能与 cloud 同级，或在 cloud cache miss/load tail 明显时更好；同时 cloud 侧不拥有 adapter 权重，保留 edge-owned adapter 的 privacy、部署和多租户隔离优势。

2026-06-30 又补了一步 graph-safe serving smoke：8016 使用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，在 non-eager/CUDA graph serving path 中把 edge residual hook 改成 eager break。debug trace 已证明 scheduler metadata、LoRA state、Punica provider 和 layer hook 都在 layer0 `qkv_proj` 触发；这修正了 8012 中 provider trace=0 的主要缺口。第一轮因 Jetson 9210 worker 半开连接导致 provider timeout；重启 9210 后复跑，provider trace rows=2，qkv-only p95 TTFT 为 506.32 ms，provider RTT 为 293.64/464.12 ms。这证明真实 non-eager edge residual 已触发，但距离 strong cloud hot-cache 仍有数百 ms gap。证据见 `openai_8016_breakable_graphsafe_edge_residual_smoke_20260630.md`。

随后新增 targeted-break ablation：通过 `VLLM_EDGE_LORA_BREAK_LAYERS=model.layers.0.self_attn.qkv_proj` 只给目标 qkv layer 记录 eager break。2-request run 的 debug rows 从 full-break 的 240 降到 18，说明无效全层检查被砍掉；但 p95 TTFT 为 578.45 ms。4-request targeted run 的 p95 TTFT 为 345.45 ms、SLO=0.5、provider trace rows=5，provider RTT 仍在 59.56-547.99 ms 间抖动，而 provider compute 只有约 0.6 ms。结论是：targeted break 是必要工程优化，但当前性能瓶颈主要在 provider RTT/payload/socket jitter，而不是 LoRA compute 或全层 hook 检查。证据见 `openai_8016_targeted_break_qkv_ablation_20260630.md`。

进一步把 8016 targeted-break 的真实 provider RTT 接回 weak-scenario proof，得到 `production_targeted_8016_weak_scenario_anchor_20260630.md/json`。这个 anchor 使用当前 non-eager production path 的 provider RTT，而不是乐观 grouped/fused projection：mean provider RTT 为 238.17 ms，p95 provider RTT 为 496.61 ms。结果显示，在 cloud adapter miss=500 ms 的弱点场景下，mean RTT anchor 和 p95 RTT anchor 都能在 10/50/100 adapters、Zipf、2/4/8/16 req/s 的 12/12 场景中取得 p95 wins；但 p95 RTT anchor 的平均 p95 优势只有 3.39 ms，SLO wins 仍为 0/12。cloud miss=100 ms 时两档 anchor 都是 0/12 wins。因此当前更准确的结论是：真实 graph-safe production residual 已经能支撑“cloud load tail 明显时 p95 可超过 cache-limited all-cloud”的部分 claim，但要稳定逼近 hot-cache cloud 或赢 SLO，仍必须降低/隐藏 provider RTT。

同一 8016 production-targeted anchor 也接入了 hot/cold workload，得到 `hotcold_production_targeted_8016_anchor_20260630.md/json`。这是 100 adapters、10 req/s、hot/cold 切换、cloud cache slots=8 的真实 serving artifact 上做 residual shift。mean RTT anchor 下，our prefetch p95 TTFT 为 284.71 ms，比 cache-limited cloud 的 480.75 ms 快 196.03 ms；our edge-cache-limited p95 为 309.94 ms，快 170.81 ms。p95 RTT anchor 下，prefetch p95 为 543.16 ms、edge-limited p95 为 568.38 ms，分别比 cache-limited cloud 慢 62.42/87.64 ms。这个结果说明：hot/cold 切换下 our 的平均路径已经有优势，但 provider tail 会直接决定 claim 是否稳固；下一步必须把 provider p95 RTT 从 496.61 ms 压到接近 mean RTT，或通过 overlap/batch/scheduler 隐藏 tail。

为了补齐 cache-limit/prefetch 维度，又新增 `production_targeted_8016_cache_grid_20260630.md/json`。它在同一 Zipf weak-scenario matrix 上扫描 cloud cache slots=2/8、edge cache slots=2/8、cloud miss=100/500 ms，以及 production-targeted mean/p95 RTT anchor。结果是：mean RTT anchor 在 cloud miss=500 ms 时四个 cache 组合合计 48/48 p95 wins；p95 RTT anchor 在 cloud miss=500 ms 时只有 2/48 p95 wins；cloud miss=100 ms 时全部 0/96 wins。edge slots=8 相比 edge slots=2 能降低 our adapter load events，在 p95 RTT anchor 下保住少量 wins；但所有 production-targeted cache-grid rows 的 SLO wins 仍为 0。这个结果把 scheduler 组件关系说清楚了：edge cache/prefetch 能移除 adapter load tail，cloud cache limit 会暴露 all-cloud 弱点，但 provider p95 tail 决定最终能否稳定超过。

随后新增 `production_targeted_8016_overlap_sensitivity_20260630.md/json`，量化 fused provider / batch scheduler / serving-level overlap 需要隐藏多少 remote RTT。早期 5-call anchor 显示，固定 production p95 RTT、cloud slots=8、edge slots=8、cloud miss=500 ms 后，scale=1.0 只有 1/12 p95 wins、0/12 SLO wins；隐藏 25% RTT（scale=0.75）即可达到 12/12 p95 wins；隐藏 75% RTT（scale=0.25）才能达到 12/12 SLO wins。longtrace 重算后门槛更严格：隐藏 75% RTT 才能达到 12/12 p95 wins，隐藏 90% RTT 才能达到 12/12 SLO wins。这个结果把下一步实现门槛变成了可验收指标：后续应以 longtrace 的 75%/90% hidden RTT 为保守目标。

## 一、原始目标与完成边界

| 原始目标 | 当前完成状态 | 关键证据 | 当前结论 |
|---|---|---|---|
| 稳定网络窗口重跑 grouped/direct encode 端到端 RTT | 已完成稳定窗口复测 | `remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json` 等 replay summary | grouped/fused backend 能显著降低 RTT；direct-body encode 在 batch=8 有端到端收益，但 batch=16 tail 仍会恶化，后续应减少 segment 和做 dynamic batching |
| 真正 per-layer/per-block mixed wire，而不是 row-level proxy | 已从 proxy 推进到真实 vLLM scheduler-owned per-layer/per-module mixed wire | `vllm_forward_scheduler_hook_qkv_multilayer_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json`；`vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_smoke_qwen3_0p6b_meow_20260628.json` | mixed wire 已能按 layer/module 选择 INT8/INT4/FP16，不再只是 row-level proxy；目前覆盖 layer0/1 qkv 和 layer0 四个 runtime modules |
| 真实 adapter weights，而不是 synthetic weights | 已覆盖真实 Qwen/Qwen2.5 adapter 的 q/o/down/gate_up/fused_qkv 等 module，并接入真实 Jetson worker | `p2_real_adapter_weight_cuda_replay_summary_20260628.json`；`real_lora_module_protocol_suite_full200_compact_20260628.json`；`qwen3_meow_layer0_*manifest_20260628.json` | 真实权重没有推翻 CUDA backend 性能结论；真实 module shape 会显著影响 wire cost，scheduler 不能假设所有 module 都是 hidden->hidden |
| 扩大 quality benchmark | 已从 50 prompts 扩到 200 条 deterministic generated GSM8K-style prompts | `quality_expansion_qwen2p5_3b_gsm8k_200_compact_20260628.json` | INT8 接近 FP16，全局 INT4 有明显质量风险；mixed precision 需要 quality sensitivity，而不是固定使用某个 dtype |
| 接真实 runtime scheduler / vLLM decode loop | 已完成 metadata plumbing、scheduler-owned policy、auto candidate、real vLLM V2 forward -> Jetson real-weight workers、mixed wire + torch_cuda、多请求 batched forward | `edge_lora_scheduler_hook_verify_20260628.json`；`vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_smoke_qwen3_0p6b_meow_20260628.json`；`vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json` | 已打通真实 vLLM forward 的 scheduler-owned edge LoRA path；多请求会被 vLLM batch 成每步 hidden-state provider call，提高利用率应关注 batched rows、payload、worker 并发和 tail |

## 一点五、最终目标与 all-cloud 对比口径

当前 topic 的最终目标是：通过 partial placement、mixed precision wire、adapter cache、multi-request batching 和 scheduler 去逼近 all-cloud hot-cache 性能，并在多 adapter/cache-limited/large-catalog/hot-cold switching 这些真实 all-cloud 弱点场景中达到或超过 all-cloud，同时保留 edge-owned adapter 的隐私和部署优势。

更压缩地说：最终要证明的不是“把 LoRA 放在 Jetson 上也能跑”，而是通过 `partial/mixed/cache/batch scheduler` 把 edge-owned adapter 带来的通信和调度开销压低到接近 cloud hot-cache；当 cloud 端因为 adapter catalog 大、显存 cache 有限、hot/cold workload 切换而产生 load/unload tail 时，our 能在 p95/p99、SLO、云端显存占用、adapter 隐私和部署灵活性上比 cache-limited cloud 更好。

更具体地说，最终系统不应该只满足“比 Jetson all-edge 快”，而应该对标 cloud serving：

> 通过 partial / mixed / cache / batch scheduler 去逼近 all-cloud hot-cache 的性能；当 cloud 端不能无限常驻所有 LoRA、需要在多 adapter 间动态 load/unload 时，利用 edge-owned adapter cache 和调度策略把 p95/p99 tail、SLO、云端显存占用和 adapter 隐私做得比 cache-limited all-cloud 更好。

因此“性能跟 cloud 差不多，甚至更好”的含义需要分清：

- 对 `all-cloud unlimited hot cache`：它是理想 raw latency 上界，our 的目标是尽量逼近，而不是把它作为必须全面超过的对象。
- 对 `all-cloud cache-limited LRU`：这是多租户、多 adapter、云侧显存有限时更真实的 baseline，our 的目标是超过它，尤其是在 p95/p99 tail、SLO、cloud LoRA memory 和 privacy exposure 上。

因此 baseline 需要分成两类：

| baseline | 含义 | 结论口径 |
|---|---|---|
| all-cloud unlimited hot cache | 所有 adapter 都常驻云端显存 | raw latency upper bound，our 需要尽量逼近 |
| all-cloud cache-limited LRU | 云端只能缓存部分 adapter，miss 时要 load/transfer | 真实多租户、多 adapter 弱点场景，our 应争取超过 |

新增 trace-level proxy 见 `cloud_weakness_vs_ours_report_20260629.md`、`cloud_weakness_vs_ours_scheduler_sim.py` 和 `run_cloud_weakness_vs_ours_suite.py`。另新增真实 serving benchmark client `multi_adapter_request_rate_benchmark.py`，用于对 OpenAI-compatible vLLM 服务发 Zipf 多 adapter streaming 请求，并可通过 vLLM 动态 LoRA load/unload 端点模拟 cloud cache-limited baseline。保守看 `cloud_workers=4` 时：

| 场景 | p95 TTFT vs cache-limited cloud | p95 wins | SLO wins | 结论 |
|---|---:|---:|---:|---|
| current measured，cloud miss 100 ms | +62.66 ms | 0/12 | 0/12 | 当前原型还不够 |
| current measured，cloud miss 500 ms | -337.34 ms | 12/12 | 7/12 | cloud miss 较重时已有 tail 优势 |
| optimized target，cloud miss 100 ms | -28.55 ms | 12/12 | 3/12 | 目标优化能改善 p95，但不能 claim SLO 全胜 |
| optimized target，cloud miss 500 ms | -428.55 ms | 12/12 | 12/12 | 多 adapter/cache-limited 场景下优势明确 |

当前正确 claim 是：hot-cache cloud 是理想 raw-latency 上界，our optimized target 需要尽量逼近它；在 adapter 多、cloud cache 受限、hot/cold switching 的场景里，our 可以通过 edge-owned cache/prefetch、partial/mixed placement 和 batch scheduler 避开 cloud adapter load tail，从而在 p95/SLO/cloud memory/privacy 上形成 Pareto 优势，甚至超过 cache-limited cloud。current measured 还不能支撑最终 production 性能 claim，必须继续做 fused codec、persistent worker、grouped/fused encode 和真实 request-rate serving benchmark。

### 真实 vLLM serving smoke 初证

在 5090 上已启动真实 OpenAI-compatible vLLM server：

- base model：`Qwen3-0.6B`
- dynamic LoRA：enabled
- `max_loras=16`、`max_model_len=2048`
- benchmark client：`multi_adapter_request_rate_benchmark.py`
- workload：3 个 Qwen3 animal LoRA adapter，12 requests，Zipf adapter sampling，request rate=2 req/s，streaming completions

结果如下：

| mode | completed | p95 TTFT | p99 TTFT | p95 TPOT | adapter load events | cloud resident LoRAs | cloud memory est. | privacy exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache warm | 12/12 | 38.58 ms | 38.60 ms | 6.39 ms | 0 | 3 | 2.047 GiB | 1.0 |
| all-cloud cache-limited, slots=1 | 12/12 | 215.25 ms | 217.57 ms | 6.41 ms | 5 | 1 | 2.016 GiB | 1.0 |
| ours edge-owned placeholder | 12/12 | 39.55 ms | 41.97 ms | 5.95 ms | 0 | 0 | 2.000 GiB | 0.0 |

source: `real_serving_smoke_hot_a3_r2_warm_20260629.json`,
`real_serving_smoke_cache_limited_a3_r2_20260629.json`,
`real_serving_smoke_ours_edge_owned_a3_r2_20260629.json`.

这组真实 serving smoke 支持两个判断：

1. all-cloud hot-cache 的确很强，warm 后 p95 TTFT 约 38.6 ms，是当前 raw latency 上界。
2. 一旦 cloud cache 受限，动态 adapter load/unload 会显著拉高 tail：slots=1 时 p95 TTFT 从 38.6 ms 增到 215.3 ms，其中 p95 adapter load path 约 183.6 ms。

`ours_edge_owned_placeholder` 目前还不是完整 hybrid compute，它只是用 base-model serving 方式确认“云侧不常驻 adapter”的指标口径：cloud resident LoRAs=0、privacy exposure=0、p95 TTFT 接近 hot-cache cloud。下一步必须把它替换为真实 edge-owned LoRA residual path，并跑 10/50/100 adapter、request-rate sweep 和 Jetson cache/prefetch 策略。

### 10-adapter request-rate sweep

为了进一步从 3-adapter smoke 推进到真实 all-cloud 弱点场景，本轮补了 10 个逻辑 adapter、Zipf alpha=1.1、request rate=2/6/10 req/s、每组 60 请求的真实 vLLM serving sweep。

| mode | req/s | p95 TTFT | p99 TTFT | p95 TPOT | SLO | load events | cache hit | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 2 | 37.79 ms | 44.60 ms | 4.94 ms | 100.0% | 0 | 100.0% | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 2 | 371.29 ms | 383.85 ms | 5.52 ms | 48.3% | 42 | 30.0% | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 2 | 33.95 ms | 41.21 ms | 4.30 ms | 100.0% | 0 | 100.0% | 0 | 2.000 GiB | 0.0 |
| all-cloud hot-cache | 6 | 46.91 ms | 50.74 ms | 5.64 ms | 100.0% | 0 | 100.0% | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 6 | 376.37 ms | 379.17 ms | 5.99 ms | 28.3% | 44 | 26.7% | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 6 | 43.14 ms | 44.57 ms | 4.58 ms | 100.0% | 0 | 100.0% | 0 | 2.000 GiB | 0.0 |
| all-cloud hot-cache | 10 | 46.34 ms | 50.03 ms | 6.28 ms | 100.0% | 0 | 100.0% | 10 | 2.156 GiB | 1.0 |
| all-cloud cache-limited | 10 | 375.30 ms | 378.29 ms | 5.08 ms | 48.3% | 42 | 30.0% | 2 | 2.031 GiB | 1.0 |
| ours edge-owned placeholder | 10 | 44.58 ms | 49.01 ms | 5.78 ms | 100.0% | 0 | 100.0% | 0 | 2.000 GiB | 0.0 |

source: `real_serving_a10_request_rate_sweep_summary_20260629.md` and `real_serving_a10_request_rate_sweep_summary_20260629.json`.

这组结果把最终目标推进了一步：在 10-adapter 场景中，hot-cache cloud 的 p95 TTFT 仍保持 38-47 ms；cache-limited cloud 因为 42-44 次 adapter load 和 26.7%-30.0% cache hit，把 p95 TTFT 拉到 371-376 ms，SLO 降到 28.3%-48.3%；而 cloud-side edge-owned placeholder 保持 p95 TTFT 34-45 ms、cloud resident LoRAs=0、privacy exposure=0。它支持“our 可以逼近 hot-cache cloud，并在 cache-limited all-cloud 弱点场景中超过它”的实验方向，但还必须接入真实 hybrid LoRA residual 后才能作为最终系统结论。

### 50/100-adapter request-rate sweep

进一步把 adapter catalog 扩大到 50/100，并保持 Zipf alpha=1.1、request rate=6/10 req/s、每组 80 请求。当前 50/100 adapters 是逻辑 alias，底层复用三个已下载 Qwen3 animal LoRA 路径；它适合压测 vLLM dynamic LoRA serving/cache/catalog 行为，但还不是 distinct-adapter 质量 benchmark。

| adapters | mode | req/s | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cache hit | load events | cloud LoRAs | cloud memory | privacy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | all-cloud hot-cache | 6 | 235.67 ms | 252.34 ms | 4.81 ms | 88.8% | 100.0% | 0 | 50 | 2.781 GiB | 1.0 |
| 50 | all-cloud cache-limited | 6 | 384.37 ms | 547.84 ms | 23.01 ms | 61.3% | 55.0% | 36 | 8 | 2.125 GiB | 1.0 |
| 50 | ours edge-owned placeholder | 6 | 43.12 ms | 46.71 ms | 4.52 ms | 100.0% | 100.0% | 0 | 0 | 2.000 GiB | 0.0 |
| 50 | all-cloud hot-cache | 10 | 233.44 ms | 308.68 ms | 11.84 ms | 93.8% | 100.0% | 0 | 50 | 2.781 GiB | 1.0 |
| 50 | all-cloud cache-limited | 10 | 358.23 ms | 397.77 ms | 29.40 ms | 63.7% | 56.2% | 35 | 8 | 2.125 GiB | 1.0 |
| 50 | ours edge-owned placeholder | 10 | 43.82 ms | 47.68 ms | 5.18 ms | 100.0% | 100.0% | 0 | 0 | 2.000 GiB | 0.0 |
| 100 | all-cloud hot-cache | 6 | 523.06 ms | 532.28 ms | 19.44 ms | 50.0% | 100.0% | 0 | 100 | 3.562 GiB | 1.0 |
| 100 | all-cloud cache-limited | 6 | 275.13 ms | 417.65 ms | 16.06 ms | 71.2% | 52.5% | 38 | 8 | 2.125 GiB | 1.0 |
| 100 | ours edge-owned placeholder | 6 | 40.00 ms | 45.54 ms | 4.30 ms | 100.0% | 100.0% | 0 | 0 | 2.000 GiB | 0.0 |
| 100 | all-cloud hot-cache | 10 | 541.51 ms | 665.12 ms | 52.10 ms | 38.8% | 100.0% | 0 | 100 | 3.562 GiB | 1.0 |
| 100 | all-cloud cache-limited | 10 | 366.52 ms | 393.68 ms | 33.31 ms | 60.0% | 52.5% | 38 | 8 | 2.125 GiB | 1.0 |
| 100 | ours edge-owned placeholder | 10 | 45.15 ms | 46.94 ms | 5.17 ms | 100.0% | 100.0% | 0 | 0 | 2.000 GiB | 0.0 |

source: `real_serving_a50_a100_request_rate_sweep_summary_20260629.md` and `real_serving_a50_a100_request_rate_sweep_summary_20260629.json`.

这组结果新增了一个重要观察：adapter catalog 变大后，all-cloud hot-cache 本身也不再保持 10-adapter 下的 40 ms 级 p95。50 adapters 下 hot-cache p95 TTFT 约 233-236 ms，100 adapters 下约 523-542 ms；cache-limited all-cloud 继续暴露 adapter miss 和 tail；而 cloud-side edge-owned placeholder 仍保持约 40-45 ms p95、SLO 100%、cloud resident LoRAs=0、privacy exposure=0。当前证据支持“large-catalog all-cloud 不是免费上界，our 的 edge-owned adapter 设计可以绕开云侧 adapter catalog/cache tail”，但最终仍需把 placeholder 换成真实 Jetson edge LoRA residual path，并用 distinct adapters 复核。

### Hot/cold switching workload

为了覆盖目标中的 hot/cold adapter 请求分布，本轮给 `multi_adapter_request_rate_benchmark.py` 增加了 `--workload hot_cold`，并跑了 100 adapters、request rate=10 req/s、80 请求的热点迁移实验：10% adapters 作为当前 hot set，85% 请求打到 hot set，每 20 个请求切换一次 hot set。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | throughput | SLO | cache hit | load events | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 8.87 req/s | 51.2% | 100.0% | 0 | 100 | 3.562 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 8.78 req/s | 46.2% | 47.5% | 42 | 8 | 2.125 GiB | 1.0 |
| ours edge-owned placeholder | 42.56 ms | 45.05 ms | 4.43 ms | 5.13 ms | 8.96 req/s | 100.0% | 100.0% | 0 | 0 | 2.000 GiB | 0.0 |

source: `real_serving_hotcold_a100_r10_summary_20260629.md` and `real_serving_hotcold_a100_r10_summary_20260629.json`.

这组结果补上了非 Zipf workload：hot/cold 切换下，large-catalog all-cloud 的 tail 更明显。hot-cache cloud 虽然没有显式 load miss，但 p95 TTFT 达到 749.92 ms；cache-limited cloud p95 TTFT 为 480.75 ms，cache hit 47.5%；edge-owned placeholder 仍保持约 42.56 ms p95、100% SLO、cloud LoRAs=0、privacy exposure=0。当前只应 claim “hot/cold switching 是 all-cloud 的明显弱点场景，edge-owned 设计方向在 cloud-side 指标上有优势”；完整结论仍需真实 Jetson residual path。

### Ours with edge residual cost injection

为了减少 `ours edge-owned placeholder` 的乐观性，本轮进一步给同一 hot/cold 100-adapter workload 注入 edge LoRA residual 成本：

- current measured：`162.66 ms` TTFT cost，来自 `cloud_weakness_vs_ours_suite_summary_20260629.json` 中 current measured 相对 hot cloud 的 remote overhead。
- optimized target：`71.45 ms` TTFT cost，来自 `remote_lora_trace_replay_cuda_mixed_grouped_fixed_summary_20260626.json` 中 grouped CUDA mixed replay 的 mean RTT。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | p99 TPOT | throughput | SLO | edge TTFT cost | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 42.72 ms | 8.87 req/s | 51.2% | 0.00 ms | 100 | 3.562 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 51.01 ms | 8.78 req/s | 46.2% | 0.00 ms | 8 | 2.125 GiB | 1.0 |
| ours edge-cost current | 207.30 ms | 217.16 ms | 4.56 ms | 5.24 ms | 8.82 req/s | 75.0% | 162.66 ms | 0 | 2.000 GiB | 0.0 |
| ours edge-cost optimized | 118.64 ms | 124.82 ms | 5.14 ms | 5.95 ms | 8.88 req/s | 100.0% | 71.45 ms | 0 | 2.000 GiB | 0.0 |

source: `real_serving_hotcold_a100_r10_ours_edgecost_summary_20260629.md` and `real_serving_hotcold_a100_r10_ours_edgecost_summary_20260629.json`.

这一步比零成本 placeholder 更接近最终系统证据：即使注入 current measured edge residual cost，ours p95 TTFT 仍比 all-cloud hot-cache 低 542.62 ms，比 cache-limited cloud 低 273.44 ms；optimized target 下 p95 TTFT 为 118.64 ms，SLO 100%。不过它仍然是 cost-injection benchmark，不是完整在线 Jetson residual serving；最终还需要把成本注入替换为真实 online edge residual path。

### Edge cache / prefetch simulation

为了覆盖目标中的 `our edge cache/prefetch` 维度，本轮继续扩展 `multi_adapter_request_rate_benchmark.py`，新增：

- `--simulate-edge-cache`
- `--edge-prefetch-all`
- `--edge-adapter-load-ms`

并在同一 hot/cold 100-adapter workload 上比较 edge prefetch-all 和 edge cache-limited。edge residual 使用 optimized target `71.45 ms`；edge cache miss 使用 Jetson 128MB adapter cache bench 的 p95 load `32.27 ms`。

| mode | p95 TTFT | p99 TTFT | p95 TPOT | SLO | cache hit | cloud loads | edge loads | cloud LoRAs | edge LoRAs | cloud memory | edge memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 19.38 ms | 51.2% | 100.0% | 0 | 0 | 100 | 0 | 3.562 GiB | 0.000 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 40.25 ms | 46.2% | 47.5% | 42 | 0 | 8 | 0 | 2.125 GiB | 0.000 GiB | 1.0 |
| ours edge prefetch-all | 118.00 ms | 125.41 ms | 4.55 ms | 100.0% | 100.0% | 0 | 0 | 0 | 100 | 2.000 GiB | 1.562 GiB | 0.0 |
| ours edge cache-limited | 143.22 ms | 145.46 ms | 4.32 ms | 100.0% | 46.2% | 0 | 43 | 0 | 8 | 2.000 GiB | 0.125 GiB | 0.0 |

source: `real_serving_hotcold_a100_r10_edge_cache_summary_20260629.md` and `real_serving_hotcold_a100_r10_edge_cache_summary_20260629.json`.

这一步说明：当 adapter 由 edge 持有时，prefetch-all 可以把 100 个 adapters 常驻 Jetson，cloud LoRAs=0，p95 TTFT 为 118.00 ms；即使 edge cache 也限制为 8 个、hot/cold 下只有 46.2% hit rate，计入 edge load penalty 后 p95 TTFT 仍为 143.22 ms，SLO 100%。这已经覆盖了最终目标里的 edge cache/prefetch 指标口径，但仍然是 measured-cost simulation，最终要用真实 online Jetson residual path 复核。

### 真实 online Jetson residual path 复跑

为了避免最终目标只建立在 placeholder 或 cost-injection 上，本轮重新复跑真实 vLLM forward -> Jetson CUDA worker 的 online residual smoke，并修正了一个观测问题：vLLM 的 EngineCore 在子进程里执行 forward，主进程 monkey patch 的 `provider_meta` 列表无法稳定收到 provider 调用记录。因此给 `EdgeLoRAResidualProvider` 增加了 opt-in JSONL trace：`VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL`。现在结果文件会以 provider-side trace 作为验证依据。

复跑配置：

- cloud side：5090 GPU1，真实 vLLM V2 forward。
- base model：`Qwen3-0.6B`。
- adapter：`Qwen3-0.6B-Meow-LoRA`。
- edge side：Jetson 64GB，4 个 CUDA real-weight workers。
- module：layer0 的 `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj`。
- mixed wire：`qkv_proj=INT8`、`o_proj=INT4`、`gate_up_proj=INT8`、`down_proj=FP16`。
- provider codec：`torch_cuda`。
- prompts：3 个 prompts，`max_tokens=4`。

结果：

| 指标 | 数值 |
|---|---:|
| status | pass |
| provider trace rows | 20 |
| expected provider calls | 20 |
| calls per module | 5 |
| unique backend | `cuda_real_weight_fused_xa_cublas_b` |
| validation errors | 0 |

source: `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.json` and `vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_codec_multi_request_smoke_qwen3_0p6b_meow_20260629.provider_trace.jsonl`.

这里的 20 次 provider call 不是错误，而是 vLLM 对 3 个 prompts 做了 batched prefill + 4 个 decode steps：每一步覆盖 4 个 LoRA runtime modules，因此是 `(1 prefill + 4 decode) * 4 modules = 20`。这说明真实路径已经不只是“能连到 Jetson”，而是完整经过 scheduler-owned policy、mixed wire dtype、torch_cuda codec、真实 Meow LoRA weights 和 Jetson CUDA fused backend。

这条证据能支持：真实 online residual path 已经最小闭环跑通，并且 vLLM 会把多请求合并成 batched hidden-state provider call。它还不能支持：100-adapter request-rate 下的真实 hybrid serving 已经完成；当前 10/50/100 adapter 对比里 ours 仍主要来自 placeholder/cost-injection/edge-cache simulation，下一步要把这个 online residual path 扩展成 persistent multi-connection request-rate benchmark。

新增桥接摘要见 `real_serving_hotcold_a100_r10_online_residual_evidence_20260629.md/json`。它把 100-adapter hot/cold serving baseline、ours edge cache/cost simulation、以及真实 online residual smoke 放在同一个证据表里：

| 证据项 | 当前状态 |
|---|---|
| 10/50/100 adapter all-cloud 弱点场景 | 已覆盖 serving baseline |
| cloud LoRA cache limit | 已覆盖，cache-limited rows 使用 cloud cache slots=8 |
| our edge cache/prefetch | 已覆盖 measured-cost simulation |
| 真实 online Jetson residual path | 已覆盖 smoke，不是 request-rate |
| full our request-rate benchmark with real residual | remaining |

该桥接文件还提取了真实 online trace 的 server-side 成本：20 条 provider trace，总 server compute 16.85 ms；prefill 四模块 compute 8.28 ms；decode 四模块 compute 均值 2.14 ms、p95 2.33 ms。这个数字支持“Jetson LoRA residual compute 本身不是主要瓶颈”，但不替代完整 request-rate serving。

### Jetson CUDA worker multi-connection 改造

为了把 online residual smoke 推向 request-rate serving，本轮对 `remote_lora_block_persistent_cuda_server.cu` 做了一个最小工程改造：新增 `--max-connections` 参数，默认仍为 1，保持旧 smoke 兼容；设置为 0 时可以持续接受连接。本轮在 Jetson 上编译了新 binary：

`/mnt/ssd/vllm/multiLora/experiments/remote_lora_block_persistent_cuda_server_multiaccept`

验证结果见 `remote_lora_cuda_worker_multiaccept_summary_20260629.md/json`：

| 验证项 | 结果 |
|---|---|
| synthetic protocol smoke | 2 个连接、每连接 3 个请求，6/6 成功 |
| protocol mean RTT | 76.74 ms |
| protocol p95 RTT | 177.19 ms |
| real-weight vLLM second connection | pass |
| provider trace rows | 20 |
| qkv/o/gate_up/down worker accepted | 每个 worker 2 次 accepted、2 次 closed |

这一步的意义是：之前真实 residual path 每跑一轮都要重启 Jetson worker，现在同一组真实权重 CUDA worker 可以跨多个客户端连接继续服务。它仍然不是完整 10/50/100-adapter request-rate benchmark，但已经移除了 persistent worker 生命周期上的一个阻塞。

### 单 engine repeated generate benchmark

在 multi-connection worker 之后，本轮进一步补了一个更接近 serving 的 in-process repeated benchmark：只初始化一次 vLLM engine，然后连续 6 轮调用 `generate`，每轮 3 个 prompts、4 个 decode tokens，通过同一组 Jetson real-weight CUDA workers 执行 layer0 四个 LoRA runtime modules。

结果见 `vllm_edge_residual_repeated_generate_summary_20260629.md/json`：

| 指标 | 数值 |
|---|---:|
| status | pass |
| rounds | 6 |
| request interval | 0.2 s |
| provider trace rows | 120 |
| expected calls per round | 20 |
| mean generate | 5732.50 ms |
| p95 generate | 6123.29 ms |
| total server compute | 68.49 ms |
| steady mean server compute, excluding first | 10.40 ms |

这组结果的边界很重要：它证明真实 residual path 可以在同一个 vLLM engine 中重复运行，provider trace 完整，worker 长连接可复用；但它也说明当前真实 in-process path 的 generate 总时延仍在秒级，不能把 cost-injection/placeholder 的 100-adapter serving 表直接当作真实 hybrid serving 结论。当前更稳的解释是：Jetson server compute 仍然很小，瓶颈在 vLLM eager path、remote synchronization、provider/client codec、以及缺少真正 serving-level batching；下一步必须做 OpenAI serving 或 vLLM engine-level request-rate harness。

### Local vs Edge repeated diagnosis

为了确认秒级时延到底是不是 vLLM repeated generate 本身造成的，本轮又补了一个同口径 local-LoRA repeated baseline：同样的 Qwen3-0.6B、Meow LoRA、3 prompts、4 decode tokens、6 rounds、eager mode，但不传 `edge_lora_scheduler_policy`，让 LoRA 在 5090/vLLM 本地执行。

诊断结果见 `vllm_local_vs_edge_repeated_diagnosis_20260629.md/json`：

| 指标 | local LoRA | edge residual |
|---|---:|---:|
| mean generate | 370.51 ms | 6276.36 ms |
| p95 generate | 523.79 ms | 8715.88 ms |
| throughput rounds/s | 2.699 | 0.159 |

edge trace 中新增了 provider client-side roundtrip 字段，定位结果如下：

| 指标 | 数值 |
|---|---:|
| provider calls | 120 |
| provider roundtrip total | 29646.73 ms |
| provider roundtrip mean | 247.06 ms |
| provider roundtrip p95 | 960.58 ms |
| provider roundtrip p99 | 1328.27 ms |
| provider roundtrip max | 1425.64 ms |
| edge total server compute | 67.94 ms |

结论很清楚：local repeated generate 是亚秒级，而 edge residual repeated generate 是多秒级；edge provider RPC roundtrip sum 基本解释了大部分 edge generate latency，Jetson server compute 只占很小一部分。因此真实 path 的下一步优化重点不是再证明 Jetson GEMM，而是减少串行细粒度 RPC：把 qkv/o/gate_up/down module 调用做 grouped/coalesced RPC，或把请求推进到 serving-level batched scheduler。

### Module RPC parallelism probe

为了确认“直接把四个 module provider call 并行发出去”是否足以解决 RTT 问题，本轮新增了 `remote_lora_module_parallelism_probe.py`，从 5090 直接打 Jetson 的 9210-9213 四个 CUDA worker。probe 使用 synthetic CUDA weights，但 module shape 和 mixed wire dtype 与 Qwen3-0.6B Meow layer0 路径一致：`qkv_proj=INT8`、`o_proj=INT4`、`gate_up_proj=INT8`、`down_proj=FP16`。它刻意绕开 vLLM decode 依赖链，只测 worker/socket/overlay 对顺序 vs 并行 RPC 的承载能力。

结果见 `remote_lora_module_parallelism_probe_summary_20260629.md/json`：

| rows | sequential mean wall | parallel mean wall | speedup | sequential p95 wall | parallel p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 438.85 ms | 555.62 ms | 0.790x | 563.91 ms | 836.30 ms |
| 23 | 4051.10 ms | 4203.50 ms | 0.964x | 4478.19 ms | 4477.96 ms |

这个结果是一个负向但关键的证据：在当前 socket/overlay/worker 模型下，naive module-level parallel dispatch 并没有降低 wall time；decode-like rows=3 甚至明显更差，prefill-like rows=23 也只是接近持平。因此下一步不应该把“parallel provider call”作为主优化，而应该做真正的 grouped/coalesced RPC：一次 scheduler/provider 操作打包多个 module segment，复用一次请求/响应头、一次 socket 往返和一次 decode/encode 管线，从源头减少 repeated-generate trace 中的 provider roundtrip 次数。

### Coalesced RPC projection and proxy probe

为了把 grouped/coalesced 的目标量化，本轮新增 `build_coalesced_rpc_projection.py`，用真实 repeated-generate provider trace 做投影。当前 layer0 四 module mixed-wire path 每轮有 20 次 provider call，也就是 5 个 step × 4 个 module；coalesced protocol 的目标是每个 step 只打一帧，把调用数从 20 降到 5，roundtrip count 下降 4.0x。

投影结果见 `coalesced_rpc_projection_20260629.md/json`：

| path | mean generate | p95 generate |
|---|---:|---:|
| local LoRA | 370.51 ms | 523.79 ms |
| current edge residual | 6276.36 ms | 8715.88 ms |
| projected coalesced, step max | 2510.78 ms | 2853.10 ms |
| projected coalesced, b8 grouped mean anchor | 727.76 ms | 881.05 ms |
| projected coalesced, b8 grouped p95 anchor | 949.99 ms | 1103.28 ms |

这里的 b8 grouped anchor 来自已有 CUDA grouped replay：batch=8 mean RTT 71.45 ms、p95 RTT 115.90 ms。这个投影说明，如果真正把每 step 的四个 module segment 合成一次 provider operation，真实 edge residual path 有机会从多秒级降到接近 local LoRA + 约 357 ms communication 的区间；但这仍是设计目标，不是已经实现的端到端结果。

随后又新增 `remote_lora_coalesced_proxy_probe.py`，做了一个协议层最小验证：5090 只发一帧给 Jetson Python proxy，proxy 在 Jetson 本地把 qkv/o/gate_up/down 四个子请求转发给 9210-9213 CUDA workers，再合并成一个 response 返回。结果见 `remote_lora_coalesced_proxy_probe_summary_20260629.md/json`：

| rows | direct mean wall | proxy mean wall | speedup | direct p95 wall | proxy p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 463.88 ms | 538.57 ms | 0.861x | 688.04 ms | 747.38 ms |
| 23 | 4106.76 ms | 4148.58 ms | 0.990x | 4520.26 ms | 4354.60 ms |

这个结果证明“一帧多 module segment”的协议形态可以跑通，但 Python proxy 本身不能作为性能方案：它仍然在 Jetson 内部做四次本地 socket 转发，所以 mean wall 没有改善。下一步必须把 coalescing 下沉到 C++/CUDA worker 内部：一次外部 frame 解析多个 module segment，在同一个 worker 进程内完成各 module 的 decode + xA + B + encode，并只返回一次 grouped response。

本轮进一步把 `dtype_id=6` 加进 `remote_lora_block_persistent_cuda_server.cu`，实现了一个 C++/CUDA worker 内部的 multi-module coalesced path：一个外部 request 可以携带 qkv/o/gate_up/down 四个不同 shape segment，worker 在同一个进程内顺序执行并返回 grouped response。第一次实现复用一个 generic `Buffers`，第二次又补了 per-segment buffer pool，避免不同 module shape 反复 realloc。结果见 `remote_lora_cxx_coalesced_worker_probe_summary_20260629.md/json`：

| rows | direct mean wall | C++ coalesced mean wall | speedup | direct p95 wall | C++ p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 486.02 ms | 556.72 ms | 0.873x | 692.74 ms | 718.95 ms |
| 23 | 4086.02 ms | 4223.28 ms | 0.967x | 4584.71 ms | 4760.44 ms |

buffer-pool variant 仍然没有赢：

| rows | direct mean wall | buffer-pool mean wall | speedup | direct p95 wall | buffer-pool p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 473.03 ms | 575.19 ms | 0.822x | 672.52 ms | 771.53 ms |
| 23 | 4094.68 ms | 4167.50 ms | 0.983x | 4469.51 ms | 4510.70 ms |

这说明“减少外部 frame 数”本身还不够：qkv/o/gate_up/down 多 shape module 仍然要分别付 compute、encode 和完整 delta payload，单 worker 顺序 coalescing 没有变成真正的 fused/co-scheduled execution。下一步如果继续做 worker，就必须让真实 module weights/state 常驻在同一 worker 里，并减少 per-module delta/payload handling；另一条更直接服务最终目标的路径，是回到 serving-level cache/batch scheduler，用已有 b8 grouped anchor 作为 edge residual cost model 去完成 10/50/100 adapter 弱点场景的 end-to-end 对比。

### Objective-level evidence audit

为了避免实验越来越多后主线变散，本轮新增 `objective_evidence_audit_20260629.md/json`，把最终目标逐项拆成 evidence/status/boundary：

| requirement | status |
|---|---|
| 多 adapter 数量 10/50/100 | covered by real serving and trace suite |
| Zipf / hot-cold 分布 | covered |
| request-rate sweep | covered by real serving and trace suite |
| cloud LoRA cache 限制 | covered |
| our edge cache/prefetch | covered as cost-injection simulation |
| TTFT/TPOT/throughput/SLO/p95/p99/memory/load/privacy | covered in summaries |
| our 接近或超过 all-cloud | partially proven for weak scenarios |

headline 数字仍然是 A100 hot/cold：all-cloud hot-cache p95 TTFT 749.92 ms，all-cloud cache-limited p95 TTFT 480.75 ms；ours edge prefetch p95 TTFT 118.00 ms，edge cache-limited p95 TTFT 143.22 ms；privacy exposure 从 cloud 的 1.0 降到 ours 的 0.0。trace-level suite 中 optimized target 在 cloud load=100 ms 和 500 ms 下都取得 12/12 p95 wins against cache-limited cloud。边界也必须一起写清楚：这些已经能支持“面向 all-cloud 弱点场景的设计和成本锚定结果”，但还不是最终 production real-residual request-rate serving proof；真实 Jetson residual 已通过 smoke/repeated-generate，但 full 10/50/100 request-rate 仍主要是 placeholder/cost-injection/edge-cache simulation。

### Weak-scenario main proof table

为了把上面的 audit 变成论文/汇报可直接引用的主结果表，本轮新增 `weak_scenario_main_proof_table_20260629.md/json`。这张表把证据分成三类，避免把 projection 误写成 production proof：

- real serving, ours placeholder：用于证明 cloud LoRA residency/cache/catalog 压力和 privacy boundary，但不是最终 real residual serving。
- real serving + cost-anchored edge simulation：用于 A100 hot/cold 中的 edge cache/prefetch 结论，edge residual/load 来自已测 cost anchor。
- trace-level proxy suite：用于 10/50/100 × request-rate matrix 的可复现实验形状和 wins/losses。

主表中最强的 A100 hot/cold rows：

| scenario | cloud hot p95 | cloud limited p95 | ours p95 | delta vs limited | SLO hot/limited/ours | privacy cloud/ours |
|---|---:|---:|---:|---:|---|---|
| edge prefetch | 749.92 ms | 480.75 ms | 118.00 ms | -362.75 ms | 0.512/0.463/1.000 | 1.0/0.0 |
| edge limited | 749.92 ms | 480.75 ms | 143.22 ms | -337.53 ms | 0.512/0.463/1.000 | 1.0/0.0 |

trace-level suite 的 optimized target 行在 cloud load=100 ms、500 ms、measured PEFT load 三种设定下，p95 wins against cache-limited cloud 都是 12/12；其中 cloud load=100 ms 下 mean p95 delta vs cache-limited cloud 为 -28.55 ms。为了避免这个 target 过于乐观，本轮又把真实 edge request-rate bridge 的 provider gap 分析接入 suite，新增 `provider_gap_weak_scenario_proof_20260629.md/json`：provider-gap grouped mean/p95 两档在 cloud miss=100 ms 下都是 0/12 p95 wins，但在 cloud miss=500 ms 下都是 12/12 p95 wins；mean p95 delta 分别为 -285.65 ms 和 -152.31 ms，privacy delta 仍为 -1.0，cloud adapter memory saved 仍为 4.00 GiB。当前可写成：在 all-cloud adapter load tail 足够重的弱点场景下，edge-owned adapter + grouped scheduler 能超过 cache-limited all-cloud；但在轻量 miss cost 和严格 200 ms SLO 下，仍需要 serving-level overlap/batching/fused resident worker。不能写成：production real-residual request-rate serving 已完成。

随后新增 `hotcold_provider_gap_proof_20260629.md/json`，把同一个 provider-gap grouped residual anchor 接入真实 A100 hot/cold 100-adapter run。原先 optimistic residual 为 71.45 ms；provider-gap mean/p95 residual 分别为 214.35 ms 和 347.69 ms。即便用更保守的 residual，四个 hot/cold provider-gap rows 仍低于 cache-limited cloud 的 p95 TTFT 480.75 ms：

| row | residual | p95 TTFT | delta vs cache-limited | delta vs hot-cache |
|---|---:|---:|---:|---:|
| prefetch mean | 214.35 ms | 260.90 ms | -219.84 ms | -489.02 ms |
| prefetch p95 | 347.69 ms | 394.24 ms | -86.50 ms | -355.68 ms |
| edge-limited mean | 214.35 ms | 286.12 ms | -194.62 ms | -463.80 ms |
| edge-limited p95 | 347.69 ms | 419.46 ms | -61.28 ms | -330.46 ms |

这条 hot/cold proof 的作用是补齐 workload 维度：Zipf/request-rate suite 的 provider-gap anchor 说明在 cloud miss tail 足够重时 ours 可赢 12/12 p95；hot/cold proof 则说明在真实 hot/cold 切换 run 中，即便使用更保守 residual，ours 仍然低于 cache-limited cloud p95，并保持 cloud adapter privacy exposure=0.0。边界仍是 measured-cost projection，不是 production real-residual request-rate。

为了直接对应目标中列出的指标，本轮新增 `all_cloud_weakness_metric_matrix_20260629.md/json`。这张表把 Zipf provider-gap suite 和 hot/cold provider-gap proof 统一成 TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、adapter load path、privacy boundary：

| scope | p95 TTFT delta | p99 TTFT delta | p95 TPOT | throughput | SLO | memory saved | load events | privacy delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zipf mean anchor | -285.65 ms | -286.38 ms | 137.03 ms | 7.44 | 0.00 | 4.00 GiB | 0 | -1.0 |
| zipf p95 anchor | -152.31 ms | -153.04 ms | 181.47 ms | 7.44 | 0.00 | 4.00 GiB | 0 | -1.0 |
| hot/cold prefetch mean | -219.84 ms | -270.49 ms | 4.55 ms | 8.89 | n/a | 0.12 GiB | 0 | -1.0 |
| hot/cold edge-limited p95 | -61.28 ms | -117.10 ms | 4.32 ms | 8.86 | n/a | 0.12 GiB | 43 | -1.0 |

这个 matrix 的意义是把结论和短板同时放出来：provider-gap anchored rows 在 p95/p99 TTFT、cloud memory、adapter load path 和 privacy 上支持 “our 接近或超过 cache-limited all-cloud”；但 Zipf provider-gap rows 的 TPOT/SLO 仍弱，说明最终还需要 serving-level overlap/batching，而不是只靠 edge cache 或 grouped provider。

为了把 TPOT/SLO 短板变成可执行的系统目标，本轮新增 `serving_overlap_sensitivity_20260629.md/json`。它在已有 provider-gap Zipf rows 上扫描 serving-level overlap 比例，也就是假设 batch scheduler / overlap / fused resident worker 可以隐藏一部分 remote TTFT/TPOT：

| case | overlap | p95 delta vs limited | p95 delta vs hot | p95 TPOT | SLO wins |
|---|---:|---:|---:|---:|---:|
| mean anchor | 0% | -285.65 ms | +214.35 ms | 137.03 ms | 0/12 |
| mean anchor | 50% | -392.82 ms | +107.18 ms | 101.30 ms | 12/12 |
| mean anchor | 90% | -478.56 ms | +21.44 ms | 72.72 ms | 12/12 |
| p95 anchor | 0% | -152.31 ms | +347.69 ms | 181.47 ms | 0/12 |
| p95 anchor | 75% | -413.08 ms | +86.92 ms | 94.55 ms | 12/12 |
| p95 anchor | 90% | -465.23 ms | +34.77 ms | 77.16 ms | 12/12 |

这给下一步实现定了量化门槛：如果只追求 cache-limited cloud p95，0% overlap 已经能在 cloud miss=500 ms 场景下赢；如果要补上 SLO/TPOT，mean anchor 需要约 50% overlap，保守 p95 anchor 需要约 75% overlap；如果要逼近 hot-cache cloud，90% overlap 时 p95 gap 缩到 21-35 ms。

### Approach/exceed all-cloud proof

为了把“接近或超过 all-cloud”这个最终目标单独拎出来，本轮新增 `approach_or_exceed_all_cloud_proof_20260629.md/json` 和生成脚本 `build_approach_or_exceed_all_cloud_proof.py`。这份 proof 把结论分成两层：

| 目标层次 | 当前证据 | 结论 |
|---|---|---|
| 超过 cache-limited cloud | 10/50/100 adapter、2/4/8/16 req/s、Zipf alpha=1.2、cloud cache slots=8、cloud miss=500 ms | provider-gap mean/p95 两档均为 12/12 p95 wins；cloud adapter load events 20447 -> 0；privacy delta=-1.0 |
| 接近 hot-cache cloud | overlap sensitivity over provider-gap rows | 50%-75% overlap 可把 SLO wins 推到 12/12；90% overlap 时 p95 gap 缩到 21-35 ms，但 ratio 仍约 1.29x-1.47x |
| hot/cold cross-check | A100 hot/cold measured-cost projection | 四个 provider-gap rows 均比 cache-limited cloud 快 61-220 ms，privacy exposure=0.0 |

这份文档的边界也很明确：当前已经能支持“在 cloud adapter miss tail 明显的弱点场景中超过 cache-limited all-cloud，并给出接近 hot-cache 的 overlap 门槛”；但还不能宣称 production real-residual request-rate serving 已完成。

随后继续推进 production OpenAI serving 入口。本轮确认 OpenAI completion protocol 会把 `vllm_xargs` 放进 `SamplingParams.extra_args`，V1 input processor 会从 `extra_args` 读取 `edge_lora_scheduler_policy`。但原始 `vllm_xargs` 类型只允许标量值，不能直接携带嵌套 dict。因此在 `vllm/v1/engine/input_processor.py` 增加了 JSON string decoding：如果 `edge_lora_scheduler_policy` 是字符串，则解析成 dict 后进入 scheduler。

验证见 `openai_edge_lora_xargs_plumbing_verify_20260629.json`：OpenAI `CompletionRequest` 中的 `vllm_xargs.edge_lora_scheduler_policy` 可以作为 JSON 字符串穿过 protocol，并在 input processor 前解析成 dict，status=pass。为后续真实 serving smoke 还新增了：

- `openai_edge_lora_xargs_plumbing_verify.py`
- `write_openai_edge_lora_extra_body.py`
- `openai_edge_lora_extra_body_layer0_mixed_20260629.json`
- `qwen3_0p6b_single_meow_manifest_20260629.json`
- `openai_edge_residual_serving_plan_20260629.md`

重要边界：OpenAI serving smoke 仍需要用 LoRA model name 触发 vLLM active LoRA mapping，否则 LoRA wrapper 不执行，Jetson provider 不会被调用。因此下一步 smoke 可以验证 production `/v1/completions` 到 Jetson provider 的真实路径，但还不能直接 claim 最终 privacy；最终还要实现 cloud 侧不加载真实 adapter 也能激活 provider hook 的 edge-private path。

随后尝试复用现有 8010 OpenAI server 做 1 request / 1 token 的最小 edge-policy probe，记录在 `openai_edge_policy_8010_old_server_probe_20260629.json`。该 server 是补丁前启动的旧进程，且 `--max-lora-rank 8` 低于 Qwen3 Meow layer0 qkv rank=24；probe 约 90 秒未返回，已 kill benchmark 进程以避免留下 stale request。这个结果不是性能数据，只证明 8010 不适合作为 production edge-residual proof server；下一步应按 `openai_edge_residual_serving_plan_20260629.md` 新启 patched 8011 server。

随后新启 patched 8011 OpenAI server 验证 production `/v1/completions` 入口，结果记录在 `openai_edge_residual_serving_smoke_summary_20260629.json`。为了不影响已有 8010 baseline，8011 绑定 5090 的 GPU1；第一次默认启动在 RTX 5090 sm_120 上触发 FlashInfer sampler JIT 兼容问题，因此正式 smoke 使用 `VLLM_USE_FLASHINFER_SAMPLER=0` 和 `--enforce-eager`。另外，动态 `/v1/load_lora_adapter` 由于未开启 `VLLM_ALLOW_RUNTIME_LORA_UPDATING` 返回 404，所以本轮使用 `--lora-modules qwen3_0p6b_meow=...` 静态加载 Meow LoRA 来激活 vLLM LoRA wrapper。

最小 production OpenAI smoke 结果为 pass：1 个 `/v1/completions` 请求成功，TTFT 为 2481.62 ms；provider-side trace 有 4 行，分别命中 Jetson 9210/9211/9212/9213，对应 layer0 的 `qkv_proj/o_proj/gate_up_proj/down_proj`。wire dtype 分别为 INT8/INT4/INT8/FP16，说明 OpenAI `vllm_xargs` 中的 scheduler policy 已经真实穿过 OpenAI protocol、V1 input processor、scheduler metadata、Punica wrapper 和 LoRA hook，最终触发 Jetson CUDA provider。

| item | value |
|---|---:|
| OpenAI requests | 1 |
| completed / failed | 1 / 0 |
| TTFT | 2481.62 ms |
| provider trace rows | 4 |
| provider ports | 9210, 9211, 9212, 9213 |
| total provider roundtrip | 1924.18 ms |
| total Jetson compute | 2.52 ms |

这个结果补上了 production serving 入口闭环：真实 OpenAI-compatible server 的 `/v1/completions` 请求可以携带 edge scheduler policy，并触发真实 Jetson residual worker。边界同样要写清楚：本轮仍是单 adapter、单请求、静态 LoRA 激活 smoke；cloud 侧仍加载了 Meow adapter 以激活 LoRA wrapper，因此还不能作为最终 edge-private claim。最终目标仍需要把它扩展到 10/50/100 adapters、Zipf/hot-cold、2/4/8/16 req/s，并实现 cloud 侧不加载真实 adapter 权重的 LoRA-wrapper activation/stub path。

随后把 OpenAI production smoke 扩成一个最小 request-rate run，见 `openai_edge_residual_serving_request_rate_summary_20260629.md/json`。配置为 4 requests、2 req/s、4 decode tokens、同一个静态 Meow LoRA、同一个 `vllm_xargs` edge policy。结果是 4/4 请求成功，provider trace 有 24 行，仍然覆盖 Jetson 9210/9211/9212/9213 四个 runtime module。

| item | value |
|---|---:|
| requests | 4/4 |
| request rate | 2 req/s |
| p95 TTFT | 7054.18 ms |
| p99 TTFT | 7057.71 ms |
| p95 TPOT | 1570.98 ms |
| throughput | 0.450 req/s |
| SLO attainment | 0.000 |
| provider trace rows | 24 |
| provider roundtrip sum | 7989.08 ms |
| Jetson compute sum | 13.14 ms |

这一步进一步校准了最终目标的 production 缺口：OpenAI production path 已经不是只能跑单请求，而是能跑多请求 request-rate 口径；但当前性能远未接近 all-cloud，p95 TTFT 仍是秒级。原因再次不是 Jetson 算力，24 次 provider call 的 Jetson compute 总和只有 13.14 ms，而 provider roundtrip 总和达到 7989.08 ms。也就是说，接下来要把 cost-anchored/provider-gap proof 替换成真实 production proof，必须先做 grouped/fused provider、减少每 step 的串行 module RPC，并让 serving scheduler overlap/hide remote provider latency。

为了给这个 production edge-residual run 找到同口径 cloud baseline，本轮又在同一个 8011 OpenAI server 上补了 base-only 和 all-cloud hot-cache LoRA 对照，见 `openai_production_base_cloud_edge_contrast_20260629.md/json`。三组都是 4 requests、2 req/s、4 decode tokens：

| mode | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | cloud LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_only | 150.09 ms | 151.07 ms | 60.19 ms | 3.433 req/s | 1.000 | 1 | 1.0 |
| all_cloud_hot_lora | 266.47 ms | 271.00 ms | 96.50 ms | 2.847 req/s | 0.000 | 1 | 1.0 |
| our_edge_residual | 7054.18 ms | 7057.71 ms | 1570.98 ms | 0.450 req/s | 0.000 | 0 | 0.0 |

这个对照把当前 production path 的差距定量化：our edge-residual 比 all-cloud hot-cache LoRA 的 p95 TTFT 慢 6787.70 ms，约为 26.47x；p95 TPOT 也慢 1474.48 ms。它不能支持“当前 production 已接近 cloud”，但能支持一个更准确的工程结论：OpenAI production edge path 已经功能打通，privacy boundary 已能表达为 cloud LoRAs=0，但性能要接近/超过 all-cloud，必须先把 provider roundtrip 从当前秒级降到 grouped/fused/provider-overlap 的百毫秒级目标。

随后为了验证 partial placement 在 production OpenAI 路径上是否真实有效，本轮生成了 qkv-only policy：`openai_edge_lora_extra_body_layer0_qkv_only_int8_20260629.json`，只把 layer0 `qkv_proj` 远程到 Jetson 9210，其余 module 不走 edge provider。结果见 `openai_partial_placement_qkv_only_contrast_20260629.md/json`：

| mode | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | provider rows | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot_lora | 266.47 ms | 271.00 ms | 96.50 ms | 2.847 req/s | 0.000 | 0 | 1.0 |
| our_qkv_only | 570.86 ms | 574.62 ms | 201.36 ms | 2.256 req/s | 0.000 | 10 | 0.0 |
| our_full_four_module | 7054.18 ms | 7057.71 ms | 1570.98 ms | 0.450 req/s | 0.000 | 24 | 0.0 |

这条 production-path 对照证明 partial placement 不只是 trace/projection 上有效：qkv-only 比四模块 remote 的 p95 TTFT 降低 6483.31 ms，降幅 91.9%；provider trace rows 从 24 降到 10，provider roundtrip 总和减少 7245.84 ms。它仍比 all-cloud hot-cache LoRA 慢 304.39 ms，p95 TTFT ratio 为 2.14x，因此不能单靠 partial 就 claim 接近 cloud；但它把下一步目标压缩到更现实的范围：在 qkv-only partial 的基础上继续做 grouped/fused provider、overlap 和更好的 layer/module 选择，而不是继续尝试 full four-module remote。

为了覆盖目标里的 request-rate 维度，本轮又把 qkv-only partial placement 和 all-cloud hot-cache LoRA 做了同口径 2/4/8 req/s sweep，见 `openai_qkv_only_request_rate_sweep_20260629.md/json`。每个点都是 4 requests、4 decode tokens、同一个 8011 OpenAI server。

| rate | cloud p95 TTFT | qkv-only p95 TTFT | gap | ratio | cloud p95 TPOT | qkv-only p95 TPOT | qkv provider rows | qkv provider RTT sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 266.47 ms | 570.86 ms | 304.39 ms | 2.14x | 96.50 ms | 201.36 ms | 10 | 743.23 ms |
| 4 | 187.50 ms | 641.37 ms | 453.86 ms | 3.42x | 64.24 ms | 339.45 ms | 7 | 1279.89 ms |
| 8 | 285.86 ms | 1251.36 ms | 965.50 ms | 4.38x | 100.83 ms | 198.88 ms | 5 | 2205.34 ms |

这组 sweep 的结论是：partial placement 在 production path 上是必要组件，但随 request rate 增加仍不能稳定接近 all-cloud hot-cache；p95 ratio 从 2.14x 恶化到 4.38x。provider compute 仍远小于 roundtrip，因此下一步应该把 qkv-only partial 与 grouped/fused provider 或 serving-level overlap 结合后复跑同一 sweep，再考虑扩展到 10/50/100 adapter 矩阵。

### Evaluation section draft

为了把最终目标收束成论文 evaluation 的写法，本轮新增 `evaluation_section_weak_scenario_claims_20260629.md` 和生成脚本 `build_evaluation_section_claims.py`。这份短文档不再继续堆所有实验日志，而是只回答五个问题：

| 问题 | 当前回答 |
|---|---|
| 最终目标是什么 | 用 partial/mixed/cache/batch scheduler 让 edge-owned adapter 系统逼近 all-cloud hot-cache，并在 cache-limited、large-catalog、hot/cold switching 场景中达到或超过 all-cloud |
| baseline 怎么分 | all-cloud hot-cache 是理想 raw-latency 上界；all-cloud cache-limited 是真实多 adapter 弱点 baseline；our 是 edge-owned adapter + scheduler |
| 当前最强结果是什么 | A100 hot/cold 下，cost-anchored edge prefetch p95 TTFT 118.00 ms，edge limited 143.22 ms，均优于 cache-limited cloud 的 480.75 ms |
| 可以怎么写 claim | p95 TTFT 相比 cache-limited cloud 降低 337-363 ms，cloud-side adapter privacy exposure 从 1.0 降到 0.0；trace-level optimized target 在 10/50/100 adapters sweep 中取得 12/12 p95 wins |
| 不能怎么写 | 不能说 production real-residual request-rate serving 已完成；不能把 placeholder/proxy 写成最终系统结果 |

这份文档还给出了 LaTeX 主表草稿，后续写论文或汇报时优先引用它，而不是直接从长 summary 中摘句子。

新增 provider-gap anchored proof 后，evaluation draft 也会额外区分“乐观 optimized target”和“真实 gap 锚定 grouped target”：前者在 cloud miss=100 ms 下 12/12 p95 wins，后者在 100 ms 下 0/12、在 500 ms 下 12/12；hot/cold provider-gap proof 中，保守 p95 residual rows 仍比 cache-limited cloud 快 61-220 ms。新增 metric matrix 后，指标口径也更完整：p95/p99 TTFT 和 privacy 支持目标，TPOT/SLO 暴露下一步优化方向。新增 overlap sensitivity 则把下一步系统目标量化为“隐藏 50%-75% remote provider latency 才能赢 SLO，隐藏 90% 时 p95 gap 缩到 21-35 ms”。新增 approach/exceed proof 进一步把这些证据合成最终目标口径：our 不是无条件超过 all-cloud，而是在 large-catalog/cache-limited/hot-cold 且 cloud adapter miss tail 足够明显时超过 cache-limited all-cloud；若要在更轻 miss cost 下也赢，需要继续降低/隐藏 remote provider RTT。

### Scheduler component ablation

为了支撑“为什么最终目标必须是 partial/mixed/cache/batch scheduler，而不只是 edge-owned adapter”这一设计论点，本轮新增 `scheduler_component_ablation_20260629.md/json` 和生成脚本 `build_scheduler_component_ablation.py`。这份 ablation 把每个机制的证据拆开：

| component | 关键效果 | 证据边界 |
|---|---|---|
| partial placement | full INT8 remote p95 1659.70 ms -> partial INT8 k8 p95 348.49 ms，wire 降低 77.8% | real-block trace proxy |
| mixed precision policy | dynamic mixed-wire 比 dynamic INT8-wire bytes 再降 5.0%，但 naive segment execution mean TTFT 增加 1.43 ms | 说明 mixed 需要 grouped/fused backend 才能转成性能收益 |
| edge adapter cache | no cache p95 463.30 ms -> hot prefetch p95 317.84 ms，SLO 0.000 -> 0.441 | workload cache proxy |
| batch scheduler | batch1 hot prefetch p95 317.84 ms -> batch4 p95 251.66 ms | workload queue/batch proxy |
| grouped/fused mixed execution | b8 naive mixed RTT 185.03 ms -> grouped RTT 71.45 ms，p95 RTT 降低 172.63 ms | Jetson CUDA replay |
| edge prefetch vs edge limited | A100 hot/cold 中 edge limited p95 143.22 ms，prefetch p95 118.00 ms | real serving + measured-cost edge simulation |

这份表的结论是：没有单个 knob 能单独证明最终目标。partial 解决 full remote 太重，mixed 提供 quality/bytes 选择，cache/prefetch 移除 adapter load tail，batch/grouped execution 降低 queue/RPC/segment overhead；组合后才支撑 cost-anchored ours 在 A100 hot/cold 场景中超过 cache-limited all-cloud。

### Real residual request-rate bridge

为了把真实 online residual path 往 request-rate proof 推进，本轮新增 `vllm_edge_residual_request_rate_benchmark.py`，并跑通一个最小 bridge smoke：5090 上真实 vLLM forward，Jetson 上 9210-9213 四个 real-weight CUDA worker，2 requests、request rate=2 req/s、micro-batch size=2、max_tokens=2。结果见 `vllm_edge_residual_request_rate_bridge_summary_20260629.md/json`。

| metric | value |
|---|---:|
| status | pass |
| requests | 2 |
| provider trace rows | 12 |
| calls per module | 3 |
| p95 TTFT | 3007.22 ms |
| p95 TPOT | 1503.61 ms |
| throughput | 0.62 req/s |
| SLO attainment | 0.000 |
| provider server compute | 12.31 ms |
| validation errors | 0 |

这一步的意义是：第一次把真实 vLLM forward -> Jetson real-weight residual provider 放进了 request-rate/SLO 指标口径，而不是只做单次 smoke 或 cost-injection simulation。它也清楚暴露了当前真实路径还不能 claim 性能达标：p95 TTFT 约 3.0 s，SLO 为 0。由于 provider compute 总和只有 12.31 ms，瓶颈仍然主要在当前 in-process eager path、RPC/同步、未做 serving-level grouped batching，而不是 Jetson GEMM。复现实验需要 5090 选择空闲 GPU，例如 `CUDA_VISIBLE_DEVICES=1`，并设置 `VLLM_USE_FLASHINFER_SAMPLER=0` 绕开当前 5090/CUDA stack 的 FlashInfer sampler 问题。

随后补了 warmup 对比，见 `vllm_edge_residual_request_rate_warm_compare_20260629.md/json`：加入 1 个 warmup batch 后，正式 4 requests 的 p95 TTFT 仍为 3654.42 ms，p95 TPOT 为 1827.21 ms，SLO 仍为 0；provider compute 总和 19.21 ms，mean provider call 只有 0.53 ms。这说明 3 秒级延迟不是单纯首次 LoRA/Triton JIT 导致，下一步不应继续只盯 Jetson GEMM，而应做 serving-level grouped batching、减少 provider 同步点，或实现更深的 fused resident worker。

为了确认 3 秒级延迟不是 request-rate harness 自身造成的，本轮又把同一个 harness 扩展为 `base_only`、`local_lora`、`edge_residual` 三种模式，并跑了同口径对照，见 `vllm_edge_request_rate_mode_compare_20260629.md/json`：

| mode | p95 TTFT | p95 TPOT | throughput | SLO |
|---|---:|---:|---:|---:|
| base_only | 162.52 ms | 81.26 ms | 2.71 req/s | 1.000 |
| local_lora | 290.74 ms | 145.37 ms | 2.49 req/s | 0.500 |
| edge_residual | 3654.42 ms | 1827.21 ms | 0.81 req/s | 0.000 |

这个对照说明：同一个 in-process micro-batch harness 本身不是 3 秒级；edge residual 比 local LoRA 多 3363.68 ms，而 provider compute 总量只有 19.21 ms。因此当前 production proof 的主要缺口更准确地定位为 edge provider/RPC 同步路径、未 grouped provider 调用和缺少 serving-level batching。

随后新增 `vllm_edge_provider_gap_analysis_20260629.md/json`，进一步把 warm request-rate trace 拆成 warmup 与正式请求阶段。正式阶段一共有 24 次 provider call，分成 2 个 formal micro-batch；每个 batch 有 3 个 step，每 step 依次调用 qkv/o/gate_up/down 四个 module。p95 TTFT 对应的最慢 formal batch 中，provider RTT 总和为 3313.47 ms，而 edge residual 相比 local LoRA 的 p95 TTFT gap 为 3363.68 ms，二者比例为 0.985x；同一个 batch 的 Jetson compute 只有 6.42 ms，占 provider RTT 的 0.19%。这说明当前真实 edge path 的性能缺口几乎完全由串行 provider/RPC roundtrip 解释，而不是 Jetson LoRA compute。

| gap item | value |
|---|---:|
| edge residual p95 TTFT | 3654.42 ms |
| local LoRA p95 TTFT | 290.74 ms |
| edge - local p95 gap | 3363.68 ms |
| max formal batch provider RTT | 3313.47 ms |
| max formal batch compute | 6.42 ms |
| provider RTT / edge-local gap | 0.985x |

用已有 Jetson CUDA grouped replay 的 b8 anchor 做粗投影：如果把每个 step 的四个 module call 合成一次 grouped provider operation，则 p95 对应慢 batch 的 provider time 可从 3313.47 ms 投影到 214.35 ms（mean anchor）或 347.69 ms（p95 anchor）；对应 edge p95 TTFT 粗略变成 505.09 ms 或 638.43 ms。这个结果说明 grouped/fused provider 是必要优化，但还不足以达到最终 100-200 ms 级目标；最终还需要 serving-level overlap、batch scheduler、adapter cache/prefetch 和更深的 fused resident worker。

## 二、当前最重要的实验结论

1. Jetson 的 LoRA residual compute 不是第一瓶颈；瓶颈主要在网络 RTT、payload、codec、cache、batching 和 scheduler。
2. naive per-layer remote LoRA 不可行，必须做 block/module 聚合。
3. 完整 adapter 全 remote 在当前 overlay 下仍然太重，必须做 partial placement 和 quality-aware scheduler。
4. FP16/INT8/INT4 是 quality、payload、network、codec cost 的联合权衡，不能固定选择某一种精度。
5. INT4 慢主要来自 naive CPU/NumPy unpack/decode；低比特必须走 CUDA/C++ fused codec，或者在 GPU kernel 中直接消费 packed activation/delta。
6. 真实 adapter module shape 很关键：qkv、o、gate_up、down 的输入输出维度和 payload 差异会改变调度决策。
7. vLLM runtime 接入边界已经明确：`SamplingParams.extra_args` -> `Request` -> `Scheduler.schedule()` -> `SchedulerOutput.edge_lora_execution_metadata` -> `InputBatch` -> `LoRAMapping` -> Punica wrapper -> LoRA linear hook -> Jetson provider。
8. 多请求真实 forward 已证明 vLLM 会 batch prompts；provider call 数不会随请求数线性放大，下一步应做 request-rate/concurrency sweep，而不是只数 RPC。
9. 直接 module-level parallel RPC 不是当前最优路径；rows=3/23 probe 都没有带来 wall-time 收益，下一步应优先做 grouped/coalesced RPC protocol。
10. Coalesced projection 显示调用数从 20 降到 5 后，edge repeated mean 有机会从 6276.36 ms 降到约 727.76 ms；Python proxy 和 C++ dtype_id=6 worker 都证明一帧多 segment 协议可行，但 naive proxy/单 worker 顺序 coalescing 都没有提速，下一步必须做更深的 fused/co-scheduled worker，或转向 serving-level cache/batch scheduler 证明最终目标。
11. Objective-level audit 显示 10/50/100、Zipf/hot-cold、request-rate、cloud cache limit、edge cache/prefetch、核心指标都已有证据覆盖；但最终“production real residual request-rate serving”仍未完成。
12. Weak-scenario main proof table 已把证据层级拆开：placeholder/cost-anchored/proxy 都可用于论文主线，但必须分别标注边界。
13. Scheduler component ablation 已说明 partial/mixed/cache/batch/grouped 各自解决的瓶颈不同；最终系统需要联合调度，而不是单点优化。
14. 真实 residual request-rate bridge 已经最小跑通并有 provider trace 验证；warmup 后 p95 TTFT 仍约 3.65 s、SLO 为 0；同口径 base/local LoRA 对照分别为 162.52/290.74 ms，说明问题主要在 edge provider/RPC 同步路径，而不是 harness 本身。
15. Provider gap analysis 进一步证明：p95 对应慢 batch 的 provider RTT 为 3313.47 ms，几乎完全解释 edge-local p95 gap 3363.68 ms；Jetson compute 只有 6.42 ms。下一步要靠 grouped/fused provider 和 serving-level scheduler，而不是继续单独优化 LoRA GEMM。
16. 8012 non-eager/CUDA graph check 显示 cloud hot-cache baseline 可以从 8011 eager 的 266.47 ms p95 TTFT 降到 72.33 ms；但 qkv-only edge policy 在 8012 provider trace rows=0，不能算 edge residual 性能。这说明最终比较必须使用强 cloud baseline，同时把 edge residual 从 Python-side hook 推进到 graph-safe/fused execution path。
17. 8013 strong-cloud weak-scenario run 进一步开启 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`，在 non-eager/CUDA graph cloud baseline 下真实测 cloud LoRA load/unload。A10 Zipf hot-cache p95 TTFT 为 56.57 ms，slots=2 cache-limited 后 p95 为 308.89 ms；A100 hot/cold slots=8 cache-limited p95 为 386.15 ms。用同一 8013 服务做 cost-anchored ours，edge prefetch p95 为 117.58 ms，edge slots=8 p95 为 144.57 ms，SLO 都为 1.0，privacy exposure 为 0.0。也就是说：即使用更强的 cloud serving 配置，all-cloud cache-limited/hot-cold 弱点仍然存在，cost-anchored ours 仍超过 cache-limited cloud；但它仍不是完整 online Jetson residual request-rate proof。
18. 8013 strong-cloud sweep matrix 已覆盖 10/50/100 adapters、Zipf/hot-cold、request rate=2/10、cloud cache slots=2/8、our edge cache slots=2/8，以及 TTFT/TPOT/throughput/SLO/p95/p99/load/memory/privacy 指标。结果：cost-anchored ours 在 12/12 场景中 p95 wins、12/12 p99 wins、12/12 SLO wins；mean p95 delta=-228.11 ms，worst p95 delta=-91.90 ms；cloud adapter load events 总数 318，ours cloud LoRAs=0，privacy exposure 从 1.0 降到 0.0。证据见 `strong_cloud_8013_sweep_matrix_20260629.md/json`。
19. 8014/8015 hot-cache upper-bound 已补：A50 unlimited hot-cache p95 TTFT 为 48-55 ms；释放 GPU3 后，8015 `max_loras=100` 成功测得 A100 unlimited hot-cache p95 为 41.81-56.12 ms。它们明显强于 cost-anchored ours 的 135-147 ms；因此正确表述是“our 超过 cache-limited all-cloud，并朝 hot-cache upper bound 靠近”，不是无条件超过 unlimited all-cloud hot-cache。A100 cost-anchored ours 距 hot-cache upper bound 约 91-101 ms，但比 cache-limited all-cloud 快 268-302 ms。

## 三、当前可以 claim 的范围

可以较稳地 claim：

- edge-owned LoRA residual 可以通过真实 vLLM scheduler-owned metadata 路由到 Jetson CUDA worker。
- scheduler 可以在真实 forward 中控制 placement、provider endpoint、wire dtype 和 provider codec backend。
- per-layer/per-module mixed wire 已在真实 Qwen3-0.6B + Meow LoRA 上跑通。
- opt-in `torch_cuda` provider codec 已能与 scheduler-owned mixed wire 同时工作。
- 真实 online residual smoke 已覆盖 batched prefill + decode：3 prompts、4 decode tokens、layer0 四个 runtime modules，共 20 条 provider-side trace。
- all-edge baseline 在 64GB Jetson 上不是容量放不下的问题；1.5B/3B/7B base+LoRA 都已跑通，但 Jetson full LoRA 吞吐明显低于 5090。

暂时不能 claim：

- 不能说已经完成 production vLLM decode-loop integration。
- 不能说已经完成全层 remote LoRA 或多 adapter serving。
- 不能说 INT4 一定优于 INT8。
- 不能说 quality-aware placement 已完全证明。
- 不能说当前 worker 已支持真实 10/50/100-adapter request-rate/concurrency serving；目前 Jetson CUDA worker 仍是 smoke 友好的单连接原型。

## 四、下一阶段剩余任务

| 优先级 | 任务 | 目的 | 当前缺口 |
|---|---|---|---|
| P0 | 把 provider-side low-bit codec 从 Torch/Python 原型升级为 C++/CUDA extension 或 fused kernel | 消除 INT4/INT8 pack/decode 长尾 | 当前 `torch_cuda` 已证明可行，但还不是 production fused path |
| P1 | 降低 graph-safe edge residual 的 provider RTT/payload，并推进到 fused path | 公平对比 non-eager/CUDA graph all-cloud hot-cache baseline | 8016 breakable cudagraph smoke 已证明 edge metadata/provider/layer hook 能在 non-eager path 触发；targeted break 已把无效全层 hook 检查从 240 行降到 18 行，但 qkv-only p95 仍为 345-578 ms，provider RTT 抖动 59-548 ms，仍不能作为接近 cloud 的性能结果 |
| P2 | 实现 fused/co-scheduled C++/CUDA multi-module worker，或把 grouped anchor 接入 serving scheduler | 验证多请求、多 adapter serving 下的 tail、吞吐和利用率 | Python proxy、C++ dtype_id=6、buffer-pool variant 都证明协议可行但不提速；provider gap analysis 显示最慢 batch RTT 3313.47 ms 几乎解释全部 edge-local gap，需更深的 module-state resident/fused worker 或 serving-level cache/batch proof |
| P3 | 扩展真实 vLLM mixed wire 到更多层/更多 modules/更多 adapter | 从 layer0/1 smoke 推进到更接近完整系统 | 当前主要覆盖 Qwen3-0.6B Meow 的 layer0 四 module 和 layer0/1 qkv |
| P4 | 做官方/更难 quality benchmark 和 per-layer top-k/leave-one-out sensitivity | 支撑 quality-aware partial placement | 当前 200 条 generated GSM8K-style 能说明趋势；新增 component ablation 已说明 mixed precision 需要 quality/bytes signal，但还不是最终 benchmark |
| P5 | 补 vLLM all-edge baseline、batch/concurrency、KV cache、功耗 | 完善 all-edge vs all-cloud vs hybrid baseline | 当前 all-edge 是 Transformers+PEFT baseline，vLLM/serving 维度还缺 |
| P6 | 将离线 cost/quality candidate 生成接入在线 scheduler | 形成统一 scheduler，而不是手工 policy envelope | 当前 auto candidates 来自离线实验/外部策略 |
| P7 | 做 all-cloud cache-limited vs our 的真实 request-rate benchmark | 验证最终目标：接近 hot-cache cloud，并超过 cache-limited cloud | 已完成 10/50/100 adapter Zipf sweep、100-adapter hot/cold sweep，以及真实 residual request-rate bridge cold/warm smoke；下一步把 bridge 从 in-process micro-batch 扩展到 production streaming serving，并补 distinct adapters |
| P8 | 把 online residual smoke 扩展成 persistent multi-connection serving | 用真实 Jetson residual 替换 cost-injection rows | 已有 `real_serving_hotcold_a100_r10_online_residual_evidence_20260629.md`、`remote_lora_cuda_worker_multiaccept_summary_20260629.md`、`vllm_edge_residual_repeated_generate_summary_20260629.md`、`vllm_local_vs_edge_repeated_diagnosis_20260629.md`、`remote_lora_module_parallelism_probe_summary_20260629.md`、`coalesced_rpc_projection_20260629.md`、`remote_lora_coalesced_proxy_probe_summary_20260629.md`、`remote_lora_cxx_coalesced_worker_probe_summary_20260629.md`、`vllm_edge_residual_request_rate_bridge_summary_20260629.md`、`vllm_edge_residual_request_rate_warm_compare_20260629.md`、`vllm_edge_request_rate_mode_compare_20260629.md`、`vllm_edge_provider_gap_analysis_20260629.md`、`provider_gap_weak_scenario_proof_20260629.md`、`hotcold_provider_gap_proof_20260629.md`、`all_cloud_weakness_metric_matrix_20260629.md`、`serving_overlap_sensitivity_20260629.md`、`approach_or_exceed_all_cloud_proof_20260629.md`、`openai_edge_lora_xargs_plumbing_verify_20260629.json`；parallel/proxy/simple C++ coalescing 均已排除，bridge 证明 request-rate 口径可跑但性能未达标，OpenAI xargs plumbing 已证明 production serving 请求可以携带 edge policy，下一步应新启 patched 8011 server 跑 `/v1/completions` edge-residual smoke，再扩展到 10/50/100 request-rate |
| P9 | 基于 objective audit 产出最终 weak-scenario proof 表 | 把分散实验转成论文主表/claim 表 | 新增 `objective_evidence_audit_20260629.md`；下一步要把 partially_proven 的 rows 替换为 real residual serving 或明确作为 cost-anchored simulation claim |
| P10 | 将 weak-scenario main proof table 转成论文图表和 claim wording | 形成最终 evaluation section 的主表 | 已新增 `evaluation_section_weak_scenario_claims_20260629.md`、`scheduler_component_ablation_20260629.md` 和 LaTeX 主表草稿；下一步应把 cost-anchored rows 替换为 production real-residual request-rate，或在论文中明确标为 cost-anchored claim |

## 五、一句话阶段结论

当前阶段已经证明：edge-owned LoRA 的最终目标应该是通过 partial/mixed/cache/batch scheduler 逼近 cloud 性能，并在 cloud cache/memory/adapter-loading 受限时达到或超过 cloud，同时保留 adapter 在 edge 侧的隐私和部署优势；它不是“性能换隐私”的折中设计。核心挑战也不是“Jetson 算不算得动 LoRA”，而是如何在真实 vLLM runtime 中联合优化 remote granularity、low-bit wire codec、quality-sensitive placement、adapter cache、batching 和 scheduler。最新 8013 强 baseline sweep 说明，non-eager/CUDA graph 的 all-cloud hot-cache 很强，但 cloud cache-limited/hot-cold 场景仍有明显 tail；cost-anchored ours 已在 10/50/100、Zipf/hot-cold、rate=2/10 的 12/12 场景中超过 cache-limited cloud。8014/8015 hot-cache upper-bound 进一步校准了 claim：our 不是无条件超过 unlimited hot-cache，而是超过 cache-limited all-cloud，并在保留 adapter privacy 的同时向 hot-cache upper bound 靠近。8016 breakable smoke 又把真实 online residual 往强 baseline 推进了一步：non-eager/CUDA graph 下 edge hook 已真实触发，provider trace 已非零；targeted break 证明无效全层检查可降。把 8016 真实 RTT 接入 Zipf weak-scenario proxy 后，mean RTT anchor 在 cloud miss=500 ms 下 cache grid 达到 48/48 p95 wins；但更长的 8016 longtrace 显示 provider p95/p99 RTT 接近 1s，long p95/p99 anchor 都是 0/12 p95 wins。production rate sweep 进一步说明 tail 不随 rate 单调变化，而是强烈受 batching/serving 抖动影响。接入 hot/cold proxy 后，mean RTT anchor 仍优于 cache-limited cloud，但 p95 RTT anchor 已经输给 cache-limited cloud。longtrace optimized Zipf/hot-cold grids 进一步显示：隐藏 75% remote RTT 可稳定支撑 p95 wins；隐藏 90% remote RTT 并配合 edge cache/prefetch 后，hot/cold 可通过 p95<=200 proxy，Zipf grid 的 SLO 可到 36/48。也就是说，当前证据已经能支持“weak scenario 中 mean-path 可以赢”，并量化了 optimized scheduler 的目标；但还不能支持“当前 production tail 下稳定接近 hot-cache cloud 并赢 SLO”。下一步需要压 provider RTT/payload、做 grouped/fused provider 和 serving-level overlap，尤其要降低或隐藏 p95/p99 tail。
