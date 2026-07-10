# Evaluation Draft: Cloud-Weakness Goal

最新总索引见 `final_goal_requirement_audit_20260630.md/json`。all-cloud 对比的 claim ladder 见 `all_cloud_performance_proof_ladder_20260630.md`。该 audit 按最终目标逐项映射了 evidence 与 boundary：当前状态是 partially proven，而不是 complete。可以写进论文主线的是 cache-limited weak scenario 下的 p95 优势、adapter privacy boundary 和 overlap/fusion 门槛；不能写成当前 production 系统已经无条件超过 all-cloud hot-cache 或满足 SLO。

论文/汇报主表入口见 `paper_ready_weak_scenario_evaluation_table_20260630.md/json`。这张表只保留 current longtrace mean path、optimized 75% hidden、optimized 90% hidden、hot/cold optimized 几个关键 rows，用于直接支撑 safe claim 和 avoid claim。

完整指标版主表见 `paper_ready_full_metrics_table_20260630.md/json`，补齐 TTFT、TPOT、throughput、SLO、p95/p99、cloud/edge memory、adapter load events、wire bytes 和 privacy。写 evaluation 时优先用 full metrics table 做数值表，用 paper-ready weak-scenario table 做 claim wording。

`hot_cache_gap_audit_20260630.md/json` 专门把 hot-cache gap 拆出来：Zipf optimized 90% hidden 虽然能在 cloud miss=500 ms 下取得 12/12 p95 wins 和 12/12 SLO wins，但相对 hot-cache cloud 仍有约 212.76 ms p95 gap。因此主 claim 应该写成超过 cache-limited all-cloud weak scenario，而不是无条件达到 hot-cache parity。

注意：2026-06-30 后续补的 8016 longtrace 把门槛进一步收紧。早期 5-call provider trace 可作为 smoke，但保守 claim 应使用 `production_targeted_8016_longtrace_anchor_proof_20260630.md/json`：long mean RTT anchor 仍能在 cloud miss=500 ms 下取得 12/12 p95 wins；long p95/p99 RTT anchor 为 0/12 p95 wins；需要隐藏约 75% remote RTT 才能稳定 p95 win，隐藏约 90% 才能稳定 SLO win。

短 production request-rate sweep 见 `openai_8016_targeted_break_qkv_rate_sweep_summary_20260630.md/json`：1/2/4 req/s 下 p95 TTFT 为 1861.73/1354.90/590.42 ms，provider p95 RTT 为 903.33/620.09/274.59 ms，SLO 为 0.167/0.167/0.333。它没有显示 tail 随 request rate 单调恶化，说明瓶颈更像 provider/socket/serving tail 与 batching 形状，而不是 Jetson compute 饱和；因此 batch scheduler/overlap 是必须论证的机制。

把 longtrace p95 anchor 的 optimized target 放回完整 cache grid 后，`longtrace_optimized_scheduler_cache_grid_20260630.md/json` 给出更接近最终系统目标的读法：隐藏 75% RTT 时，cloud miss=500 ms 的 cloud/edge cache 组合合计 48/48 p95 wins，但 SLO 仍为 0/48；隐藏 90% RTT 时，p95 仍为 48/48 wins，SLO 提升到 36/48。cloud miss=100 ms 即使 90% hidden 也只有 2/48 p95 wins。因此最终 claim 应限定为：在 cloud adapter load tail 明显时，partial/mixed/cache/batch scheduler 能把 our 推到超过 cache-limited cloud；若要 claim SLO，还需要 90% 级别的 tail hiding 和足够 edge cache/prefetch。

hot/cold optimized target 见 `hotcold_longtrace_optimized_20260630.md/json`：在真实 A100 hot/cold 100-adapter artifact 上，75% hidden long-p95 RTT 已让 prefetch 和 edge-cache-limited 都低于 cache-limited cloud p95；90% hidden 后，prefetch p95 TTFT 为 143.21 ms，edge-cache-limited p95 TTFT 为 168.43 ms，二者都通过 p95<=200 的 SLO proxy。这个结果补齐了 Zipf 以外的 hot/cold 证据：optimized scheduler 的最终目标在 hot/cold 弱点场景中也是可行的，但仍是 measured-cost projection，不是 fresh production hot/cold serving run。

## 最终目标

最终目标不是简单把 LoRA 从 cloud 搬到 Jetson，也不是只证明 edge 比 Jetson all-edge 更快；真正目标是通过 partial placement、mixed-precision wire、edge adapter cache/prefetch、multi-request batching 和 scheduler，让 edge-owned adapter 的系统在性能上逼近 all-cloud hot-cache，并在 cloud cache-limited、large-catalog、hot/cold switching 等 all-cloud 弱点场景中达到和 cloud 差不多，甚至超过对应 cloud baseline，同时保留 adapter 不出边缘侧的隐私和部署优势。

换成实验验收语言：our 不应该被描述成“隐私更好但性能差很多”的折中系统，而应该被设计和评估成 cloud-like or better performance with edge-owned adapters。也就是，hot-cache cloud 是 raw-performance 上界，our 要把 gap 压到足够小；cache-limited cloud 是现实多 adapter baseline，our 要在 p95/p99、SLO、throughput、cloud memory 和 adapter exposure 上达到同级或更优。

一句话版本：通过 `partial/mixed/cache/batch scheduler` 逼近 cloud 性能，并在 cloud adapter cache 受限、多 adapter 切换或 hot/cold workload 下比 cloud 更好；同时 adapter ownership 留在 edge，获得 privacy、部署和多租户隔离优势。

换句话说，论文主 claim 应该是：partial/mixed/cache/batch scheduler 把 edge-owned adapter 的额外通信与调度开销压到接近 cloud hot-cache；当 cloud 无法无限常驻所有 LoRA、需要频繁加载/切换 adapter 时，our 可以比 cache-limited cloud 获得更好的 p95/p99、SLO、吞吐、云端显存占用和 adapter 隐私。

因此评价时要固定两条判定线：`our vs all-cloud hot-cache` 回答是否接近 cloud raw performance；`our vs all-cloud cache-limited` 回答是否在现实多 adapter 弱点场景中超过 cloud。后续所有 partial、mixed、cache、batch scheduler 实验都应该落到这两条线上；如果某个优化只降低了 edge overhead，但没有缩小 hot-cache gap 或反超 cache-limited baseline，它只能算工程子步骤，不能单独支撑最终 claim。

更严格地说，最终系统要证明的不是“adapter 放在 edge 也能跑”，而是三件事同时成立：第一，性能上尽量贴近 all-cloud hot-cache；第二，在 cloud cache/memory/adaptor-loading 成为瓶颈时，性能可以超过 all-cloud cache-limited；第三，adapter 权属、更新和多租户隔离仍然保留在 edge 侧。partial/mixed/cache/batch scheduler 是为了同时满足这三点，而不是几个孤立的优化 knob。

## Baseline 口径

| baseline | 含义 | 论文中怎么使用 |
|---|---|---|
| all-cloud hot-cache | 所有 adapter 已经在 cloud GPU 侧常驻 | 理想 raw-latency 上界；our 的目标是逼近它，并量化 gap |
| all-cloud cache-limited | cloud 只能缓存部分 adapter，miss 时触发 load/unload | 真实多租户/多 adapter 弱点 baseline；our 的目标是在 p95/p99、SLO、throughput、cloud memory 和 privacy 上达到同级或超过它 |
| all-edge Jetson | base 和 adapter 都在 Jetson | 资源受限部署 baseline；用于说明为什么不能简单 all-edge，但不是最终主性能目标 |
| our edge-owned adapter | base 在 cloud，adapter/cache/policy 在 edge，通过 scheduler 决定 partial/mixed/batch/cache | 最终系统目标；当前结果分为 placeholder、cost-anchored simulation 和 trace proxy 三层证据 |

## 当前最强结论

在 A100 hot/cold workload 中，all-cloud hot-cache 的 p95 TTFT 为 749.92 ms，cache-limited cloud 为 480.75 ms。cost-anchored edge prefetch 的 p95 TTFT 为 118.00 ms，edge cache-limited 为 143.22 ms，分别比 cache-limited cloud 低 362.75 ms 和 337.53 ms。SLO 从 cloud 的 0.512/0.463 提升到 ours 的 1.000，cloud adapter privacy exposure 从 1.0 降到 0.0。

这支持的核心 claim 是：在 all-cloud 的 cache/catalog/hot-cold 弱点场景下，partial/mixed/cache/batch scheduler 可以把 adapter load tail 从 cloud path 移走，并把 edge-owned adapter 的通信开销控制在可接受范围内，使 p95/SLO/cloud memory/privacy 形成优势。

## 主表

| 场景 | 证据类型 | cloud hot p95 | cloud limited p95 | ours p95 | vs limited | SLO hot/limited/ours | cloud adapters hot/limited/ours | privacy cloud/ours |
|---|---|---:|---:|---:|---:|---|---|---|
| Zipf A10 R10 | serving-placeholder | 46.34 | 375.30 | 44.58 | -330.72 | 1.000/0.483/1.000 | 10/2/0 | 1.0/0.0 |
| Zipf A50 R10 | serving-placeholder | 233.44 | 358.23 | 43.82 | -314.41 | 0.938/0.637/1.000 | 50/8/0 | 1.0/0.0 |
| Zipf A100 R10 | serving-placeholder | 541.51 | 366.52 | 45.15 | -321.37 | 0.388/0.600/1.000 | 100/8/0 | 1.0/0.0 |
| A100 hot/cold edge prefetch | cost-anchored | 749.92 | 480.75 | 118.00 | -362.75 | 0.512/0.463/1.000 | 100/8/0 | 1.0/0.0 |
| A100 hot/cold edge limited | cost-anchored | 749.92 | 480.75 | 143.22 | -337.53 | 0.512/0.463/1.000 | 100/8/0 | 1.0/0.0 |

## Trace-level generalization

Trace suite 覆盖 10/50/100 adapters 与 2/4/8/16 req/s。optimized target 在 cloud load=100 ms、500 ms 和 measured-load 三种设定下，对 cache-limited cloud 的 p95 wins 都是 12/12。它说明目标 scheduler 形状在更大矩阵上成立，但仍是 trace-level proxy，不是 production vLLM request-rate 证明。

| trace case | p95 wins | SLO wins | mean p95 delta | worst p95 delta | privacy delta |
|---|---:|---:|---:|---:|---:|
| optimized_target_cloudw4_cloudload100 | 12/12 | 3/12 | -28.55 | -28.55 | -1.0 |
| optimized_target_cloudw4_cloudload500 | 12/12 | 12/12 | -428.55 | -428.55 | -1.0 |
| optimized_target_cloudw4_measured_load | 12/12 | 12/12 | -5844.91 | -5844.91 | -1.0 |

## Provider-gap anchored target

为了避免 optimized target 过于乐观，新增 provider-gap anchored target：先用真实 edge request-rate bridge 定位 gap，再用 grouped/fused provider 投影替换当前串行 RPC。真实 trace 中 edge-local p95 gap 为 3363.68 ms，p95 对应最慢 batch provider RTT 为 3313.47 ms，Jetson compute 只有 6.42 ms。

| provider-gap case | p95 wins | SLO wins | mean p95 delta | delta vs hot cloud | privacy delta |
|---|---:|---:|---:|---:|---:|
| provider_gap_grouped_mean_cloudw4_cloudload100 | 0/12 | 0/12 | 114.35 | 214.35 | -1.0 |
| provider_gap_grouped_mean_cloudw4_cloudload500 | 12/12 | 0/12 | -285.65 | 214.35 | -1.0 |
| provider_gap_grouped_p95_cloudw4_cloudload100 | 0/12 | 0/12 | 247.69 | 347.69 | -1.0 |
| provider_gap_grouped_p95_cloudw4_cloudload500 | 12/12 | 0/12 | -152.31 | 347.69 | -1.0 |

这个更保守的 target 显示：cloud miss=100 ms 时 ours 还不能赢；cloud miss=500 ms 时 mean/p95 两档 provider-gap grouped target 都取得 12/12 p95 wins，但 SLO 仍为 0/12。结论是 grouped/fused provider 能支撑 all-cloud 弱点场景下的 p95 优势，但最终 SLO 还需要 serving-level overlap、batching、prefetch 和更深的 fused resident worker。

## Overlap sensitivity

`serving_overlap_sensitivity_20260629.md/json` 进一步回答 TPOT/SLO 短板：如果 serving-level batching/overlap 能隐藏一部分 remote provider cost，需要多少 overlap 才能从 p95 优势推进到 SLO 优势。

| case | required overlap for 12/12 p95 wins | required overlap for 12/12 SLO wins | p95 delta at 90% overlap | p95 TPOT at 90% overlap |
|---|---:|---:|---:|---:|
| provider_gap_mean_cloudload500 | 0% | 50% | 21.44 ms vs hot / -478.56 ms vs limited | 72.72 ms |
| provider_gap_p95_cloudload500 | 0% | 75% | 34.77 ms vs hot / -465.23 ms vs limited | 77.16 ms |

这说明 p95 win 本身不需要 overlap，但 SLO 需要隐藏约 50%-75% remote provider latency；90% overlap 时，provider-gap target 已接近 hot-cache cloud，只剩约 21-35 ms p95 TTFT gap。

## Hot/cold provider-gap check

同样的 provider-gap anchor 也接入了真实 A100 hot/cold 100-adapter run。在这个 run 中，all-cloud hot-cache p95 TTFT 为 749.92 ms，cache-limited cloud 为 480.75 ms。把原 71.45 ms residual 换成更保守的 214.35/347.69 ms residual 后，ours 四个 prefetch/cache-limited rows 仍然都低于 cache-limited cloud p95。

| hot/cold provider-gap row | residual | p95 TTFT | delta vs cache-limited | delta vs hot | privacy |
|---|---:|---:|---:|---:|---:|
| provider_gap_prefetch_mean | 214.35 | 260.90 | -219.84 | -489.02 | 0.0 |
| provider_gap_prefetch_p95 | 347.69 | 394.24 | -86.50 | -355.68 | 0.0 |
| provider_gap_limited_mean | 214.35 | 286.12 | -194.62 | -463.80 | 0.0 |
| provider_gap_limited_p95 | 347.69 | 419.46 | -61.28 | -330.46 | 0.0 |

这说明在 hot/cold 切换这个 all-cloud 弱点场景中，provider-gap anchored ours 仍能保住 p95 优势和 adapter privacy；但由于 p95 TTFT 已高于 200 ms，SLO 仍不能 claim。

## Metric coverage

`all_cloud_weakness_metric_matrix_20260629.md/json` 把目标指标统一到一张表：TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、adapter load path 和 privacy boundary。provider-gap anchored rows 的结论是：p95/p99 TTFT 和 privacy 有优势，但 TPOT/SLO 仍是短板。

| scope | p95 TTFT delta | p99 TTFT delta | p95 TPOT | throughput | SLO | memory saved | load events | privacy delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zipf mean anchor | -285.65 | -286.38 | 137.03 | 7.44 | 0.00 | 4.00 GiB | 0 | -1.0 |
| zipf p95 anchor | -152.31 | -153.04 | 181.47 | 7.44 | 0.00 | 4.00 GiB | 0 | -1.0 |
| hot/cold prefetch mean | -219.84 | -270.49 | 4.55 | 8.89 | n/a | 0.12 GiB | 0 | -1.0 |
| hot/cold edge-limited p95 | -61.28 | -117.10 | 4.32 | 8.86 | n/a | 0.12 GiB | 43 | -1.0 |

## Approach/Exceed proof

`approach_or_exceed_all_cloud_proof_20260629.md/json` 把最终目标拆成两层：第一层是超过 cache-limited cloud，第二层是接近 all-cloud hot-cache。它的读法是：

- cloud miss=500 ms 时，provider-gap mean/p95 两档在 10/50/100 adapters、2/4/8/16 req/s 的 12 个 Zipf 场景中都取得 12/12 p95 wins，cloud adapter load events 从 20447 降到 0，privacy exposure delta=-1.0。
- cloud miss=100 ms 时，保守 provider-gap target 仍是 0/12 p95 wins，说明不能 claim 无条件超过 all-cloud。
- 若 serving-level overlap 隐藏 50%-75% remote provider latency，SLO 可从 0/12 推进到 12/12；90% overlap 时，相比 hot-cache cloud 的平均 p95 gap 缩小到 21-35 ms。

## 可以写进论文的 wording

Under cloud-weakness scenarios with a large LoRA catalog and hot/cold adapter shifts, edge-owned adapter caching with a cost-anchored grouped residual model reduces p95 TTFT by 337-363 ms over cache-limited all-cloud while reducing cloud-side adapter exposure from 1.0 to 0.0. Across a 10/50/100-adapter trace-level sweep, the optimized scheduler target wins p95 latency in 12/12 scenarios under a conservative 100 ms cloud adapter-load penalty. A provider-gap-anchored grouped target is more conservative: it wins p95 in 12/12 scenarios when cloud adapter miss cost is 500 ms, but not when the miss cost is only 100 ms. On the measured A100 hot/cold run, provider-gap anchored rows remain 61-220 ms faster in p95 TTFT than cache-limited all-cloud while keeping cloud adapter exposure at 0.0.

中文表述：最终目标是通过 partial/mixed/cache/batch scheduler 逼近 all-cloud hot-cache，并在多 adapter、cloud cache 受限和 hot/cold 切换场景中超过 cache-limited all-cloud；当前 cost-anchored 证据显示它已经能在 p95/SLO/privacy 上超过 cache-limited cloud，同时保持 adapter 不进入云侧。

## 不能这样 claim

- 不能说 production real-residual request-rate serving 已经完成。
- 不能把 Zipf 10/50/100 的 ours placeholder 行写成最终 hybrid compute 结果。
- 不能把 trace-level proxy 写成真实 vLLM online serving 结果。
- 不能说 INT4/INT8 某一种精度全局最优；precision 需要由 scheduler 按 layer/module/quality/cost 动态选择。

最新 production OpenAI 对照也要一起保留：同一个 8011 server、4 requests、2 req/s、4 decode tokens 下，base-only p95 TTFT 为 150.09 ms，all-cloud hot-cache LoRA 为 266.47 ms，而当前 OpenAI edge-residual path 为 7054.18 ms。也就是说 production path 已功能打通并触发 Jetson provider，但尚未接近 all-cloud hot-cache；接近/超过 all-cloud 的主张仍应写成 cost-anchored/provider-gap/grouped target，而不是当前 production residual 实测性能。

不过 partial placement 已在 production OpenAI 路径上显示出必要性：只远程 layer0 `qkv_proj` 后，p95 TTFT 从四模块 remote 的 7054.18 ms 降到 570.86 ms，provider rows 从 24 降到 10。它仍比 all-cloud hot-cache LoRA 的 266.47 ms 慢 304.39 ms，因此 partial 是必要但不充分的组件；下一步应该在 qkv-only partial 基础上叠加 grouped/fused provider 与 serving-level overlap。

request-rate sweep 进一步确认了这个边界：qkv-only partial 在 2/4/8 req/s 下的 p95 TTFT ratio 分别是 2.14x、3.42x、4.38x vs all-cloud hot-cache LoRA。它证明 partial placement 能大幅减小 full remote 的 tail，但不能单独支撑“production 已接近 cloud”；rate 增大后更需要 overlap/grouped/fused execution。

另一个重要边界来自 8012 non-eager check：同样 4 requests、2 req/s、4 decode tokens 下，non-eager/CUDA graph 的 all-cloud hot-cache LoRA p95 TTFT 为 72.33 ms，明显强于 8011 eager reference 的 266.47 ms。因此最终 baseline 不应停留在 eager cloud。8012 qkv-only edge policy 虽然表面 p95 TTFT 为 41.15 ms，但 provider trace rows=0，不能作为 edge residual 性能结果；它说明当前 Python-side edge hook 可能被 non-eager/cudagraph LoRA path 绕过。下一步若要真正“接近或超过 cloud”，需要把 edge residual 做成 graph-safe/fused execution path，再与强 cloud baseline 比。

新增 8013 strong-cloud weak-scenario run 进一步把这个强 baseline 接入 cloud cache-limited 测试。8013 使用 non-eager/CUDA graph，并开启 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`，因此 cloud cache-limited rows 会真实调用 `/v1/load_lora_adapter` 和 `/v1/unload_lora_adapter`。结果显示：A10 Zipf hot-cache p95 TTFT 为 56.57 ms；A10 slots=2 cache-limited p95 为 308.89 ms；A100 hot/cold slots=8 cache-limited p95 为 386.15 ms、SLO=0.700、adapter load events=43。同一 8013 上的 cost-anchored ours 使用 base-model cloud serving、71.45 ms grouped residual cost 和 edge cache cost：edge prefetch p95 为 117.58 ms，edge slots=8 p95 为 144.57 ms，二者均 SLO=1.000、privacy exposure=0.0。证据见 `strong_cloud_8013_weak_scenario_summary_20260629.md/json`。

因此当前最准确的 claim 是：即使把 cloud baseline 升级为 non-eager/CUDA graph，all-cloud 在 cache-limited 和 hot/cold 切换下仍会暴露 LoRA load/cache tail；cost-anchored ours 仍能在 p95/SLO/privacy 上超过 cache-limited cloud。还不能 claim：完整 online Jetson residual request-rate 已经达到这个结果。

进一步的 `strong_cloud_8013_sweep_matrix_20260629.md/json` 把覆盖面扩到 10/50/100 adapters、Zipf/hot-cold、request rate=2/10、cloud cache slots=2/8、our edge cache slots=2/8，并统一记录 TTFT、TPOT、throughput、SLO、p95/p99、adapter load path、cloud/edge memory 和 privacy。聚合结果是：cost-anchored ours 在 12/12 场景中取得 p95 wins、12/12 p99 wins、12/12 SLO wins；mean p95 delta=-228.11 ms，worst p95 delta=-91.90 ms；cloud adapter load events 总数为 318，ours cloud LoRAs=0，privacy exposure 从 1.0 降到 0.0。

这已经是目前“our 接近或超过 all-cloud”主线里最完整的一张强 baseline 证据表。它证明的是超过 cache-limited all-cloud，不是无条件超过 unlimited hot-cache all-cloud。8013 的 `max_loras=16` 也意味着 A50/A100 unlimited hot-cache upper bound 还需要另启高 `max_loras` server 才能补齐。

已补 A50/A100 hot-cache upper-bound：8014 使用 `max_loras=50` 测得 A50 Zipf/hot-cold hot-cache p95 TTFT 为 48-55 ms；释放 GPU3 后，8015 使用 `max_loras=100` 测得 A100 Zipf/hot-cold hot-cache p95 TTFT 为 41.81-56.12 ms。它们是 very strong upper bounds，cost-anchored ours 当前不能 claim 超过 unlimited hot-cache。它可以 claim 超过 cache-limited cloud：A50 cache-limited p95 为 226-594 ms，ours 比它低 92-450 ms；A100 cache-limited p95 为 415-445 ms，ours 比它低 268-302 ms，同时 cloud LoRAs=0、privacy exposure=0.0。

新增 8016 breakable cudagraph smoke 进一步缩小 production real-residual 缺口：在 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 的 non-eager path 中，edge residual hook 改成 eager break 后，debug trace 已证明 `scheduler_metadata -> lora_state -> punica_metadata -> lora_hook_metadata` 全链路触发，目标层为 `model.layers.0.self_attn.qkv_proj`。这说明 8012 的 trace=0 问题可以通过 graph-safe eager break 解决。第一轮因 Jetson 9210 worker 半开连接导致 provider timeout；重启 9210 后复跑，provider trace rows=2，不再 timeout，qkv-only p95 TTFT 为 506.32 ms，provider RTT 为 293.64/464.12 ms。因此该 run 证明了 production non-eager residual 可触发，但还不能作为接近 cloud 的性能结果。下一步必须降低全层 eager-break 检查和 provider RTT，才能把它纳入最终 production serving 对比。

进一步的 production-targeted weak-scenario anchor 使用 8016 targeted-break 的真实 provider RTT 接入同一个 10/50/100 adapter、Zipf、2/4/8/16 req/s proxy。这个 anchor 的 mean provider RTT 为 238.17 ms、p95 provider RTT 为 496.61 ms，明显比旧 grouped/fused target 更保守。结果是：cloud miss=500 ms 时，mean RTT anchor 和 p95 RTT anchor 都取得 12/12 p95 wins；其中 p95 RTT anchor 只比 cache-limited cloud 平均快 3.39 ms。cloud miss=100 ms 时两档 anchor 都是 0/12 wins，SLO wins 也始终为 0/12。这个结果把 claim 边界说清楚：当前真实 graph-safe production path 已能支撑“adapter load tail 明显时 p95 有机会超过 cache-limited cloud”，但还不能支撑“无条件超过 cloud”或“已接近 hot-cache cloud/SLO 达标”。证据见 `production_targeted_8016_weak_scenario_anchor_20260630.md/json`。

同样的 production-targeted anchor 也补到了 hot/cold workload。100 adapters、10 req/s、cloud cache slots=8 下，mean RTT anchor 的 our prefetch p95 TTFT 为 284.71 ms，比 cache-limited cloud 的 480.75 ms 快 196.03 ms；edge-cache-limited p95 为 309.94 ms，快 170.81 ms。但 p95 RTT anchor 下，prefetch 和 edge-cache-limited 分别为 543.16/568.38 ms，已经慢于 cache-limited cloud。这个 hot/cold 结果说明：当前 production path 的 mean behavior 能支撑 weak-scenario 优势，但 provider tail 会吃掉优势；最终 claim 必须用 p95/p99 RTT、SLO 和 overlap 后的结果来收口。证据见 `hotcold_production_targeted_8016_anchor_20260630.md/json`。

最后补齐 cache-limit/prefetch grid：`production_targeted_8016_cache_grid_20260630.md/json` 扫描 cloud cache slots=2/8、edge cache slots=2/8、cloud miss=100/500 ms 和 mean/p95 RTT anchor。mean RTT anchor 在 cloud miss=500 ms 下合计 48/48 p95 wins；p95 RTT anchor 只有 2/48 wins；cloud miss=100 ms 下所有组合合计 0/96 wins。这个 grid 说明 edge cache/prefetch 是必要组件：edge slots=8 能减少 our adapter load events，并在 p95 RTT anchor 下保住少量 wins；但它不能单独解决 provider tail，所有 production-targeted rows 的 SLO wins 仍为 0。最终 evaluation 应把这个写成：our 在 cloud cache miss/load tail 明显时有 p95 优势，但稳定接近 hot-cache cloud 需要 fused provider 和 serving overlap。

`production_targeted_8016_overlap_sensitivity_20260630.md/json` 把下一步优化门槛量化出来：在最保守的 p95 RTT anchor 下，cloud slots=8、edge slots=8、cloud miss=500 ms 时，当前 scale=1.0 只有 1/12 p95 wins 和 0/12 SLO wins；隐藏 25% remote RTT 后 p95 wins 变为 12/12；隐藏 75% remote RTT 后 SLO wins 才变为 12/12。因此最终系统 claim 的实现目标可以写成两级：25% overlap/fusion 是稳定 p95 win 的最低门槛，75% overlap/fusion 是支撑 SLO claim 的门槛。

更保守的 longtrace anchor 会把这个门槛提高：long p95 RTT 为 966.58 ms，long p99 RTT 为 985.53 ms；在 cloud slots=8、edge slots=8、cloud miss=500 ms 的 Zipf matrix 中，long mean anchor 仍是 12/12 p95 wins，但 long p95/p99 anchor 是 0/12。用 long p95 anchor 做 sensitivity 时，75% hidden RTT 才能恢复 12/12 p95 wins，90% hidden RTT 才能达到 12/12 SLO wins。因此最终 evaluation 应优先使用 longtrace 门槛作为保守目标。

## 下一步实验

| 优先级 | 实验 | 目的 |
|---|---|---|
| P0 | graph-safe/fused edge residual path | 让 provider residual 在 non-eager/CUDA graph cloud-serving 路径下真实触发，避免只能和 weak eager cloud baseline 比 |
| P1 | serving-level cache/batch scheduler proof | 用真实或 cost-anchored grouped residual 替换 placeholder，直接对比 cloud hot-cache、cloud cache-limited、our 三种部署 |
| P2 | fused/co-scheduled resident worker | 减少 per-module RPC/encode/decode/payload tail，验证 production real-residual request-rate path |
| P3 | distinct adapter catalog | 把逻辑 alias catalog 换成真实 distinct adapters，同时复核 quality 与 latency |
| P4 | policy ablation: partial/mixed/cache/batch | 分别关闭 partial、mixed、edge cache、batch scheduler，证明每个组件对 p95/SLO/memory/privacy 的贡献 |

## LaTeX 主表草稿

```latex
\begin{table*}[t]
\centering
\small
\caption{Cloud-weakness scenarios. Lower p95 TTFT is better. Evidence tags separate measured serving placeholders from cost-anchored edge-cache results.}
\label{tab:cloud-weakness-main}
\begin{tabular}{llrrrrll}
\toprule
Scenario & Evidence & Cloud hot & Cloud limited & Ours & $\Delta$ limited & SLO H/L/O & Privacy C/O \\
\midrule
Zipf A10 R10 & serving-placeholder & 46.34 & 375.30 & 44.58 & -330.72 & 1.000/0.483/1.000 & 1.0/0.0 \\
Zipf A50 R10 & serving-placeholder & 233.44 & 358.23 & 43.82 & -314.41 & 0.938/0.637/1.000 & 1.0/0.0 \\
Zipf A100 R10 & serving-placeholder & 541.51 & 366.52 & 45.15 & -321.37 & 0.388/0.600/1.000 & 1.0/0.0 \\
A100 hot/cold edge prefetch & cost-anchored & 749.92 & 480.75 & 118.00 & -362.75 & 0.512/0.463/1.000 & 1.0/0.0 \\
A100 hot/cold edge limited & cost-anchored & 749.92 & 480.75 & 143.22 & -337.53 & 0.512/0.463/1.000 & 1.0/0.0 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Evidence coverage

- 10/50/100 adapters: covered_by_real_serving_and_trace_suite
- Zipf/hot-cold: covered
- request-rate sweep: covered_by_real_serving_and_trace_suite
- cloud cache limit: covered
- edge cache/prefetch: covered_as_cost_injection_simulation
- approach/exceed all-cloud: partially_proven_for_weak_scenarios
