# Step-by-step 实验过程与代码审查（2026-06-30）

## 0. 最初目标

最初的问题不是“能不能把 LoRA 放到 Jetson 上跑”，而是：

> 能否让 `cloud base model + edge-owned LoRA adapter` 在性能上接近甚至超过
> all-cloud，同时保留 adapter 在 edge 侧的隐私、部署和多租户隔离优势。

因此后续实验逐步收敛成三条线：

1. **质量线**：partial LoRA、layer placement、mixed precision 是否还能保留任务效果。
2. **系统线**：Jetson 远程执行 LoRA residual 的 compute / communication / codec / cache 是否可行。
3. **baseline 线**：最终必须对比 `all-cloud hot-cache`、`all-cloud cache-limited`、`all-edge-full-model` 和 `ours`。

其中 `all-cloud hot-cache` 是性能上界，不能轻易说超过；`all-cloud cache-limited`
是多 adapter 现实弱点 baseline，是当前主要 exceed claim。

## 1. Topic 设计与贡献梳理

一开始先阅读 PDF / DOCX 背景，整理出 topic：

- edge-owned adapter repository/cache；
- cloud 继续跑共享 base model；
- edge 侧保存私有 LoRA，并按请求选择 partial placement、precision、cache、batch；
- 目标是在 privacy 与 latency/throughput 之间做系统级调度。

主要 contribution 被整理成：

1. edge-owned multi-LoRA serving 架构；
2. partial LoRA placement；
3. FP16 / INT8 / INT4 mixed precision transport；
4. edge adapter cache / prefetch；
5. multi-request batching；
6. latency / quality / cache aware scheduler；
7. all-cloud / all-edge / hybrid 的系统化 baseline。

主要 challenge 是：

- 每层远程调用会被 RTT 放大；
- LoRA 层段对质量影响不一致；
- INT4/INT8 不只是字节问题，还涉及 decode / dequant / kernel；
- Jetson compute、SSD/CPU/GPU cache、network jitter 和 cloud queueing 交织；
- 最终 claim 必须同时看 TTFT、TPOT、e2e、throughput、SLO、memory 和 privacy。

## 2. 环境与模型准备

实验环境逐步形成：

| machine | role | path |
|---|---|---|
| Jetson 64GB | edge-owned LoRA / cache / worker | `/mnt/ssd/vllm` |
| 5090 server | cloud base / vLLM server / all-cloud baseline | `/home/hucc/vllm` |

模型与 adapter 逐步补齐：

- Qwen3-0.6B base；
- Qwen3-0.6B Meow/Oink/Woof LoRA；
- Qwen2.5-1.5B Instruct + 中文纠错 LoRA；
- Qwen2.5-3B + GSM8K LoRA；
- Qwen2.5-7B Instruct + 中文纠错 LoRA。

这里的一个关键修正是：Jetson 是 64GB 版本，因此不能简单说
“base + LoRA 放不下”。必须补 `all-edge-full-model` baseline。
后续 baseline 三角关系改成：

| baseline | 含义 | 用途 |
|---|---|---|
| all-cloud | base + LoRA 都在 5090 | 性能/吞吐上界，但 privacy 最弱 |
| all-edge-full-model | base + LoRA 都在 Jetson | privacy 上界，检验 Jetson decode/throughput 是否够 |
| ours | base 在 5090，LoRA/cache/policy 在 Jetson | 目标系统，争取兼顾 cloud compute 和 edge ownership |

## 3. 质量实验：partial LoRA 是否可行

目标：先确认 partial LoRA / layer placement 不是空想。

做法：

- 对 1.5B 中文纠错、3B GSM8K、7B 中文纠错分别测：
  `base`、`full LoRA`、`early/middle/late/random partial LoRA`。
- 使用小样本先找方向。

结果：

| task | result | 解释 |
|---|---|---|
| 1.5B 中文纠错 | base 和 full LoRA 都是 8/10，middle 8 层到 10/10 | partial placement 可能比 full 更适合某些样本，但样本太小 |
| 3B GSM8K | base 4/10，full 5/10；early/late/random 8 层 5/10，middle 3/10 | layer 重要性不均匀，不能随便选 middle |
| 7B 中文纠错 | base/full/多数 partial 都 10/10 | 当前中文纠错样本对 7B 太简单，有 ceiling effect |

随后扩展 GSM8K-50 / random-k8 stability：

- random-k8 多 seed 大约 16-18/50，mean 17.4/50；
- middle8 只有 15/50；
- 说明 partial 不能靠随机，必须 quality-aware。

好的结果：证明 layer placement 是真实变量。

坏的结果：小样本和 easy task 容易给出假象，中文纠错需要更难数据。

## 4. Precision 实验：FP16 / INT8 / INT4 是否能动态选择

目标：判断动态精度是否能放进 topic。

做法：

- 比较 FP16、INT8、INT4 的 LoRA delta error、bytes 和任务效果。
- 在 3B GSM8K-50 上比较 fixed FP16、fixed INT8、fixed INT4、random mixed、balanced mixed。

结果：

- FP16 / INT8 质量接近，GSM8K-50 约 18/50；
- INT4 约 16/50，有质量退化；
- balanced mixed 约 19/50；
- INT4 在 naive NumPy unpack/decode 下比 INT8 慢，不是网络问题，而是 decode/dequant 实现问题。

修正：

- 不能说“INT4 一定更快”；
- 低 bit 必须用 CUDA/C++ fused unpack + dequant + GEMM，或者 kernel 直接消费 packed INT4；
- dynamic precision 可以作为 topic 设计点，但必须用 quality/latency/bytes tradeoff 论证。

好的结果：precision 是有效 knob。

坏的结果：当前 naive INT4 原型不代表硬件上限，不能用它否定 INT4。

## 5. Naive Remote LoRA 负结果

目标：验证直接每层远程调用 Jetson 是否可行。

做法：

- 5090 发送 hidden state 到 Jetson；
- Jetson 执行 LoRA residual；
- 逐层 / 多层 / block-wise replay；
- 测 RTT、payload、compute。

结果：

- 单次 overlay RTT 约 56-57 ms；
- 如果 32 层逐层 RPC，约 1.8 s/token；
- Jetson LoRA compute 本身只有 0.02-0.06 ms 量级；
- 真正的问题是通信与 serving path，不是 LoRA GEMM 算不动。

修正：

- 从 per-layer remote 改成 block-wise / grouped / fused；
- topic 重点从“Jetson 加速 LoRA”改成“如何隐藏/摊薄 remote provider latency”。

## 6. Codec / CUDA / Worker 优化

目标：把低 bit 和 grouped execution 从 Python 原型推进到更真实的 CUDA worker。

做法：

- 比较 NumPy unpack/dequant、CUDA decode、fused xA、fused xA + cuBLAS B；
- 接入 persistent CUDA worker；
- 做 trace replay。

结果：

- batch=8 INT4 decode 从 3.152 ms 降到 0.0104 ms；
- 完整 residual 到约 0.0583 ms；
- persistent worker 中 INT4 compute 从 7.93 ms 降到 0.60 ms；
- 端到端 RTT 从 72.19 ms 降到 64.44 ms。

坏的结果：

- RTT 仍然被网络 floor 主导；
- direct encode 只省 0.02-0.03 ms；
- naive module parallelism 没有加速，rows=3 甚至 0.790x；
- 普通 coalescing / buffer-pool variant speedup 小于 1。

修正：

- 不再继续押注“小幅 encode 优化”；
- 后续转向 fused/co-scheduled resident worker 或 serving-level overlap/batch scheduler。

## 7. Cache / Batch Motivation

目标：证明 Jetson 不只是远程算子，也应作为 private adapter repository/cache。

做法：

- 测 Jetson adapter cold load；
- 模拟 1000 adapters、Zipf/hot-cold workload；
- 比较 no cache、edge cache、prefetch、batch1/batch4。

结果：

- 512MB adapter cold load p95 约 126.64 ms；
- hot prefetch p95 从 463.30 ms 降到 317.84 ms；
- batch4 hot prefetch 进一步到 251.66 ms；
- cache hit 和 SLO 明显改善。

修正：

- cache/prefetch 被提升为系统核心机制；
- 后续 all-cloud baseline 必须限制 cloud LoRA cache，否则 all-cloud hot-cache 太理想。

## 8. All-cloud Baseline 校准

目标：避免把弱 cloud 配置当 baseline。

做法：

- 在 5090 上跑 all-cloud hot-cache；
- 另跑 all-cloud cache-limited，用动态 load/unload 模拟 cloud 只能驻留少量 LoRA；
- adapter 数覆盖 10/50/100，workload 覆盖 Zipf/hot-cold。

结果：

- hot-cache 是很强 baseline，A50/A100 p95 可到 41-56 ms；
- cache-limited 在多 adapter / hot-cold 下会产生 load/cache tail；
- 因此 claim 被拆成两条：
  - vs hot-cache：只能说缩小 gap；
  - vs cache-limited：可以作为当前主 exceed claim。

修正：

- 文档中明确禁止写“当前 production 系统全面超过 hot-cache cloud”；
- 后续所有表都分开报告 hot-cache 与 cache-limited。

## 9. 早期 Real-serving Pipeline

目标：把 proxy 逐步接到真实 vLLM serving。

做法：

- 5090 跑 vLLM OpenAI-compatible server；
- all-cloud hot / cache-limited 通过 runtime LoRA load/unload；
- ours 先用 cloud base request 加 edge residual cost 注入，模拟 edge-owned adapter path；
- 报告 TTFT、TPOT、e2e、throughput、SLO、memory、privacy。

结果：

- A10 Zipf r2 pilot 能跑通 pipeline，但 ours 0/4 p95 wins；
- 说明轻载小场景不是 cloud weak scenario；
- A50/A100 hot-cold 和 Zipf medium pilots 中，ours 开始稳定赢 cache-limited cloud 的 TTFT p95；
- 合并 request-rate sweep 后，A50/A100、Zipf/hot-cold、r2/r4/r8/r16 得到 64/64 TTFT p95 wins vs cache-limited cloud。

坏的结果：

- TPOT/e2e 仍受 residual 注入影响；
- high-rate throughput 低于 cloud；
- 这些结果仍含 optimized residual target，不能当作完整 production proof。

## 10. Residual Budget 与 Gate 化

目标：把“还差多少”定量化。

做法：

- 从 A50/A100 real-serving pilots 计算 e2e residual budget；
- 做 40/20/10 ms residual sensitivity；
- 分析 grouped/coalesced target。

结果：

- 当前 48 个可分析 comparison 中，e2e 0/48 赢 cache-limited；
- p95 e2e 平均 residual budget 约 37.32 ms；
- p10 budget 约 21.44 ms；
- p95 TPOT budget 约 10.81 ms；
- 40 ms residual 下 e2e 预计 16/48 wins；
- 20 ms 下 47/48 wins；
- 10 ms 下 e2e 48/48 wins，但 TPOT 仍只有 19/48 wins。

修正成四个 gate：

1. Gate 1：真实 fused/co-scheduled provider p95 residual <40 ms；
2. Gate 2：serving overlap/batch scheduler 让 visible residual 到 20 ms；
3. Gate 3：token path residual 接近 10 ms；
4. Gate 4：复跑完整 288-run matrix。

## 11. Gate 1：真实 qkv worker 与网络 floor

目标：证明真实 Jetson worker 能否进 40 ms。

做法：

- Jetson 启动 Qwen3 Meow layer0 fused-qkv worker；
- 5090 replay trace；
- 同时测 5090->Jetson ping。

结果：

- qkv smoke mean/p95/p99 residual = 57.54 / 57.71 / 57.74 ms；
- compute mean 只有 0.49 ms；
- overlay ping avg 57.44 ms；
- p95 residual - ping 只有 0.28 ms；
- LAN IP 互通失败。

结论：

- Gate 1 不过线，不是 compute 问题，而是网络 floor；
- 如果不换低 RTT 网络，就必须进入 Gate 2：通过 serving overlap 把这 57 ms 从 critical path 隐藏。

## 12. Gate 2：Overlap 目标与代码接入

目标：把 57.71 ms provider latency 隐藏到可接受的 visible residual。

做法：

- 以 57.71 ms raw residual 为 anchor；
- 计算进入 40/20/10 ms 需要隐藏多少；
- 修改 benchmark/suite/validator，让每个 ours run 同时记录：
  - raw edge residual；
  - hidden overlap；
  - visible residual。

结果：

| target visible residual | hidden ms | hidden ratio |
|---|---:|---:|
| 40 ms | 17.71 ms | 30.7% |
| 20 ms | 37.71 ms | 65.3% |
| 10 ms | 47.71 ms | 82.7% |

代码结果：

- `multi_adapter_request_rate_benchmark.py` 支持 `--edge-overlap-ttft-lead-ms` 和 `--edge-overlap-tpot-lead-ms`；
- `run_real_serving_cloud_weakness_suite.py` 支持 `--edge-overlap-scale`；
- validator 在 overlap run 中要求 raw/hidden/visible 字段存在。

重要边界：

- 当前 overlap 是参数注入的 visible residual，不是真实 scheduler event trace；
- 下一步必须记录 `provider_start/provider_ready/need_time/provider_wait`。

## 13. Gate 2 Smoke

目标：先确认字段和链路能跑。

做法：

- 8012 上跑 ours-only smoke：A10 Zipf r2，4 requests；
- 8016 上跑三模式 smoke：8 adapters、Zipf、2 req/s、4 requests。

结果：

- ours-only smoke：raw p95 57.71 ms，hidden 37.71 ms，visible 20.00 ms，SLO=1.0；
- 三模式 smoke：ours p95 TTFT=54.22 ms，hot-cache=82.39 ms，cache-limited=42.69 ms；
- ours 赢 hot-cache 28.17 ms，但输 cache-limited 11.52 ms。

结论：

- smoke 证明三模式 measured comparison 链路打通；
- 但 8-adapter/4-request 轻载不是最终 weak-scenario proof。

## 14. 第一个正式 Weak-scenario 节点

目标：在更像 cloud weak scenario 的场景中跑三模式实测。

配置：

| item | value |
|---|---:|
| adapter count | 10 |
| workload | hot_cold |
| request rate | 8 req/s |
| requests per mode | 24 |
| cloud cache slots | 2 |
| edge cache slots | 2 |
| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |

结果：

| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 114.39 ms | 9.17 ms | 178.53 ms | 10.43 req/s | 1.00 | 11.45 GiB | 1.00 |
| all_cloud_cache_limited | 237.09 ms | 5.29 ms | 266.51 ms | 10.49 req/s | 0.83 | 7.45 GiB | 1.00 |
| ours_edge_owned | 58.19 ms | 25.17 ms | 233.29 ms | 9.82 req/s | 1.00 | 6.45 GiB | 0.00 |

好的结果：

- ours p95 TTFT 比 cache-limited cloud 快 178.90 ms；
- ours p95 TTFT 比 hot-cache cloud 快 56.20 ms；
- ours p95 e2e 比 cache-limited cloud 快 33.23 ms；
- SLO 从 cache-limited 的 0.83 提升到 1.00；
- cloud memory 比 cache-limited 少 1.00 GiB，比 hot-cache 少 5.00 GiB；
- privacy exposure 从 1.0 降到 0.0。

坏的结果 / 边界：

- ours p95 e2e 仍比 hot-cache cloud 慢 54.76 ms；
- ours p95 TPOT 比 cache-limited cloud 慢 19.87 ms；
- throughput 低 0.67 req/s；
- 这是 A10/24-request 单点，不能替代完整 10/50/100 矩阵。

阶段性结论：

> 当前已经拿到第一个正式 weak-scenario 三模式 measured win：
> TTFT 同时赢两个 cloud baseline，e2e 赢 cache-limited cloud，但 TPOT /
> throughput / hot-cache e2e gap 仍是下一阶段重点。

## 15. 当前代码审查

### 15.1 目前没有发现会推翻 A10 measured 节点的硬错误

本轮关键 JSON 已通过 validator：

- rows = 3；
- comparisons = 1；
- modes = 3；
- validation = true。

summary builder 和 JSON 也可以正常解析。

### 15.2 必须写清楚的实现边界

1. **Overlap 目前是参数注入，不是真实调度器 trace。**

`multi_adapter_request_rate_benchmark.py` 中 visible residual 是
`raw - lead`：

- `overlapped_edge_cost_ms()` 计算 raw/visible/hidden；
- `run_one_request()` 把 visible TTFT/TPOT 加到总指标里。

这适合验证 Gate 2 目标和矩阵链路，但论文里应写成
“measured serving + overlap target injection”，不能写成已经实现真实
provider overlap scheduler。

2. **TTFT 和 TPOT 使用同一个 overlap scale。**

`run_real_serving_cloud_weakness_suite.py` 会把同一个 `edge_overlap_lead_ms`
同时传给 `--edge-overlap-ttft-lead-ms` 和 `--edge-overlap-tpot-lead-ms`。

这对 TTFT 论证比较直接；但 TPOT 需要真实 per-token overlap/consumer trace，
所以当前 TPOT 结论要保守。

3. **TPOT 主指标仍基于 streaming chunks，但已补 tokenizer-side 审计字段。**

`p95_tpot_ms` 为了和前面所有 serving 结果保持可比，仍沿用 streaming
chunk 口径；但 `multi_adapter_request_rate_benchmark.py` 已新增 tokenizer-side
generated-token 计数和 token-based every-N multiplier。最小 smoke
`real_serving_cloud_weakness_suite_20260630_tpot_token_metrics_smoke_N4.json`
已验证字段落盘：chunk-based p95 multiplier=0.3333，token-based p95
multiplier=0.2857，p95 generated tokens=8.0。因此后续论文可同时报告
serving chunk TPOT 和 tokenizer-token 审计值。

4. **cloud cache-limited load/unload 可能偏保守。**

cache controller 在 LRU prepare 时会等待 load/unload API 完成后再发请求。
这符合“miss 阻塞请求”的 baseline，但会让 cloud cache-limited 的 tail
更明显。论文里应说明该 baseline 表示 cache miss 位于 critical path；
后续可以补一个 cloud-side async prefetch baseline。

5. **validator 现在检查覆盖和字段，不检查数值语义。**

当前 validator 会检查 rows/comparisons 数量和字段完整性，但还没有强制：

- `failed == 0`；
- `completed == requests`；
- latency/throughput 是 finite positive number；
- `hidden_ms <= raw_ms`；
- `visible = raw - hidden`；
- 每个 scenario 三个 mode 都唯一存在。

当前 A10 节点手动检查是合理的；但完整矩阵复跑前，建议把这些 guardrail
加进 validator。

6. **50/100 adapter hot-cache 需要服务器配置配合。**

all-cloud hot-cache 会预加载所有 adapter。A10 节点用了 `max-loras=16`，
对 10 adapters 足够；但完整 50/100 adapters hot-cache 需要更高
`max-loras`、足够显存，或者明确把 hot-cache 改成逻辑 alias/proxy baseline。

## 16. 当前最安全的论文表述

可以写：

- edge-owned adapter scheduling 在 cloud cache-limited / hot-cold switching
  的 weak scenario 中已经显示 TTFT 优势；
- 第一个 A10 hot-cold r8 measured 节点中，ours p95 TTFT 同时优于
  cache-limited cloud 和 hot-cache cloud；
- ours 保留 cloud adapter exposure=0.0，并降低 cloud LoRA memory；
- TPOT、throughput 和 hot-cache e2e gap 仍未完成，需要真实 overlap/batch scheduler。

不能写：

- 当前系统已经全面超过 all-cloud hot-cache；
- adapter 放到 edge 后自然性能接近 cloud；
- INT4 一定比 INT8 快；
- 当前 overlap 数字就是最终真实 scheduler 性能。

## 17. 下一步建议

下一轮目标建议不要再扩散，按这个顺序做：

1. **TPOT/throughput 优化**：真实 batch scheduler 或 token-path overlap，否则不能 claim 端到端全面优于 cloud。
2. **加固 validator**：加入 failed/completed/finite/overlap consistency 检查。
3. **补真实 overlap trace 字段**：记录 provider_start、provider_ready、need_time、provider_wait。
4. **A10 长 run 复测**：hot-cold 和 Zipf 都跑更长请求数，确认 24-request 节点不是偶然。
5. **A50/A100 measured expansion**：先跑少量关键场景，再决定是否进入完整 288-run matrix。

### 17.1 TPOT-first 更新

当前已把 TPOT 优化从口头计划推进成可执行入口：

- `multi_adapter_request_rate_benchmark.py` 新增 `--edge-tpot-remote-every-n-tokens`，用于模拟 decode 阶段每 N 个 token/chunk 才远程更新一次 LoRA residual。
- `run_real_serving_cloud_weakness_suite.py` 新增 `--edge-tpot-cost-scale` 和 `--edge-tpot-overlap-scale`，让 TTFT 和 TPOT 的 residual / overlap 不再绑死。
- suite summary 新增 per-token TPOT residual 与 remote multiplier 字段。
- `validate_real_serving_cloud_weakness_suite.py` 增加 failed、finite、hidden<=raw、TPOT multiplier 范围检查。
- 新增 `tpot_optimization_plan_20260630.md/json`，基于 A10 hot-cold r8 measured 节点做 TPOT 投影。

当前推荐第一轮 TPOT 优化实验：

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py \
  --date 20260630_tpot_opt_dryrun \
  --adapter-counts 10 \
  --workloads hot_cold \
  --request-rates 8 \
  --requests 24 \
  --cloud-cache-slot-list 2 \
  --edge-cache-slot-list 2 \
  --modes ours_edge_owned \
  --edge-residual-ttft-ms 57.71158255 \
  --edge-residual-tpot-ms 57.71158255 \
  --edge-overlap-scale 0.6534491151291432 \
  --edge-tpot-overlap-scale 0.85 \
  --edge-tpot-remote-every-n-tokens 4
```

该组合保持 TTFT 的 20 ms visible residual 不变，同时把 TPOT visible residual
投影为约 8.66 ms；再通过 every-4 decode partial/stale residual，把 per-token
residual 投影到约 2.16 ms。基于当前 measured request-only TPOT 估计，
projected p95 TPOT 约为 7.33 ms，低于 hot-cache cloud 的 9.17 ms。

注意：这是 TPOT 上限模拟入口，不是最终质量结论。下一步必须加 quality check，
比较 every-1/every-2/every-4/every-8 是否牺牲任务效果。

### 17.2 TPOT-first measured 结果

已在 5090 端口 8016 上完成 A10 hot-cold r8 的 ours-only TPOT 优化实测：

- suite: `real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured.json`
- validation: `real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_ours_measured_validation.json`
- summary: `tpot_optimization_measured_summary_20260630.md/json`

配置：

- `edge_tpot_overlap_scale=0.85`
- `edge_tpot_remote_every_n_tokens=4`
- TTFT overlap 仍保持原来的 `0.6534491151291432`
- raw residual 仍使用 57.71158255 ms

结果：

| run | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|
| old ours | 58.19 ms | 25.17 ms | 233.29 ms | 9.82 req/s | 1.00 |
| TPOT-optimized ours | 108.85 ms | 7.59 ms | 150.92 ms | 10.34 req/s | 1.00 |
| hot-cache reference | 114.39 ms | 9.17 ms | 178.53 ms | 10.43 req/s | 1.00 |
| cache-limited reference | 237.09 ms | 5.29 ms | 266.51 ms | 10.49 req/s | 0.83 |

直接读法：

- p95 TPOT 从 25.17 ms 降到 7.59 ms，下降 17.57 ms。
- 新 TPOT 已低于 hot-cache reference 的 9.17 ms。
- p95 e2e 从 233.29 ms 降到 150.92 ms，也低于 hot-cache reference 的 178.53 ms。
- throughput 从 9.82 req/s 提升到 10.34 req/s，接近 cloud reference。
- TTFT 从 58.19 ms 升到 108.85 ms，但仍低于 hot-cache reference 的 114.39 ms。

边界：

- 这是 ours-only run 对旧 cloud reference 的比较，不是同一轮三模式复跑。
- `every_n=4` 是 decode partial/stale residual 的上限模拟，必须补 quality check。
- 下一步应先做三模式 TPOT-optimized measured comparison，再做 every-1/2/4/8 的质量-TPOT曲线。

### 17.3 TPOT-optimized 三模式同轮结果

已完成 A10 hot-cold r8 的三模式同轮实测：

- suite: `real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured.json`
- validation: `real_serving_cloud_weakness_suite_20260630_tpot_opt_a10_hotcold_r8_threemode_measured_validation.json`
- summary: `tpot_optimized_threemode_summary_20260630.md/json`

结果：

| mode | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_cloud_hot | 111.85 ms | 8.22 ms | 169.26 ms | 10.50 req/s | 1.00 | 11.45 GiB | 1.00 |
| all_cloud_cache_limited | 276.53 ms | 5.03 ms | 306.86 ms | 10.50 req/s | 0.83 | 7.45 GiB | 1.00 |
| ours_edge_owned | 57.13 ms | 7.34 ms | 108.06 ms | 10.35 req/s | 1.00 | 6.45 GiB | 0.00 |

直接读法：

- TPOT 优化在三模式同轮对比中成立：ours p95 TPOT=7.34 ms，优于 hot-cache 的 8.22 ms。
- ours p95 TTFT=57.13 ms，同时优于 hot-cache 的 111.85 ms 和 cache-limited 的 276.53 ms。
- ours p95 e2e=108.06 ms，同时优于 hot-cache 的 169.26 ms 和 cache-limited 的 306.86 ms。
- cache-limited cloud 的 p95 TPOT 仍更低，5.03 ms vs ours 7.34 ms；因此不能写 TPOT 全面超过所有 cloud baseline。
- cloud memory 仍保持优势：ours 比 hot-cache 少 5.00 GiB，比 cache-limited 少 1.00 GiB。
- privacy exposure 仍为 0.00，而两个 cloud baseline 都是 1.00。

下一步已经记录到 `tpot_quality_check_runbook_20260630.md`：跑 every-1/2/4/8 的 quality + TPOT curve，确认 every-4 不靠牺牲质量换 TPOT。

### 17.4 TPOT every-N 曲线与质量 smoke

已完成 every-1/2/4/8 的 TPOT 曲线和短答案质量 smoke，并汇总到：

- `tpot_everyN_curve_summary_20260630.md/json`
- `tpot_everyN_short_quality_eval_20260630.json`
- `tpot_everyN_copy_quality_eval_20260630.json`
- `real_serving_cloud_weakness_suite_20260630_tpot_token_metrics_smoke_N4.json`
- `real_serving_cloud_weakness_suite_20260630_tpot_token_metrics_smoke_N4_validation.json`
- `gsm8k_math_prompts_short_answer_20260630.jsonl`
- `copy_exact_prompts_20260630.jsonl`

性能曲线一：

| N | 场景 | p95 TPOT | p95 e2e | throughput | SLO |
|---:|---|---:|---:|---:|---:|
| 1 | A10 hot-cold r8, max_tokens=8 | 15.02 ms | 190.73 ms | 10.16 req/s | 1.00 |
| 2 | A10 hot-cold r8, max_tokens=8 | 9.57 ms | 125.94 ms | 10.31 req/s | 1.00 |
| 4 | A10 hot-cold r8, max_tokens=8 | 7.65 ms | 105.85 ms | 10.35 req/s | 1.00 |
| 8 | A10 hot-cold r8, max_tokens=8 | 5.71 ms | 100.42 ms | 10.39 req/s | 1.00 |

性能曲线二：

| N | 场景 | p95 TPOT | p95 e2e | throughput | SLO |
|---:|---|---:|---:|---:|---:|
| 1 | short-answer smoke, max_tokens=16 | 12.00 ms | 305.53 ms | 6.31 req/s | 1.00 |
| 2 | short-answer smoke, max_tokens=16 | 7.95 ms | 180.76 ms | 6.55 req/s | 1.00 |
| 4 | short-answer smoke, max_tokens=16 | 5.67 ms | 146.95 ms | 6.71 req/s | 1.00 |
| 8 | short-answer smoke, max_tokens=16 | 4.44 ms | 128.02 ms | 6.79 req/s | 1.00 |

质量 smoke 的结果需要谨慎解释：

- exact-match 是 0/10 for all N。
- 这不是 every-N 的质量退化证据，因为 N=1 baseline 也是 0/10。
- 直接看生成文本，Qwen3-0.6B raw completions 会先输出错误数字再继续解释，说明当前数学 short-answer 任务不适合作为最终质量验收。
- 但输出一致性是有用信号：N=2/4/8 相对 N=1 分别是 9/10、9/10、9/10 文本一致，说明当前 latency-side every-N 模拟没有实质改变输出路径。

随后补了一个 copy-quality smoke，用包含 `target_text` 的 copy/exact prompts
检查 baseline 非零时 every-N 是否丢掉已有正确输出：

| N | accuracy | text match vs N=1 | p95 TPOT | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 1/10 | 10/10 | 12.33 ms | 200.76 ms |
| 4 | 1/10 | 10/10 | 6.75 ms | 102.95 ms |
| 8 | 1/10 | 10/10 | 5.50 ms | 91.65 ms |

这个结果仍然不是最终 quality proof，因为 baseline accuracy 只有 1/10；
但它比数学 smoke 更进一步：在已有正确样本上，N=4/N=8 没有造成
accuracy drop，并且生成文本与 N=1 完全一致。

最后补了 token-based effective TPOT/e2e 字段，并正式复跑 N=1/2/4/8。
四个 suite validator 都是 `valid=true`：

| N | p95 TPOT | token p95 TPOT | p95 e2e | token p95 e2e | p95 generated tokens | chunk multiplier | token multiplier | token residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.35 ms | 13.35 ms | 217.26 ms | 217.26 ms | 8.00 | 1.0000 | 1.0000 | 8.66 ms |
| 2 | 8.98 ms | 9.32 ms | 123.71 ms | 123.71 ms | 8.00 | 0.5714 | 0.5714 | 4.95 ms |
| 4 | 7.63 ms | 7.49 ms | 109.28 ms | 109.28 ms | 8.00 | 0.3333 | 0.2857 | 2.47 ms |
| 8 | 5.99 ms | 5.85 ms | 98.86 ms | 98.86 ms | 8.00 | 0.1667 | 0.1429 | 1.24 ms |

这说明 token-based effective 字段已经可以直接用于正式曲线。N=4 和 N=8
的 token p95 TPOT 都低于 chunk p95 TPOT，说明 chunk 口径在这些点略保守；
N=2 因 chunk/token 分布和 tail request 不完全一致，token p95 TPOT 略高。
主表仍保留 chunk-based TPOT，因为它和前面所有 serving 结果可比。

当前结论：

- TPOT 性能优化方向已经成立。
- N=4 是当前默认候选：在三模式同轮实验中 ours p95 TPOT=7.34 ms，优于 hot-cache 的 8.22 ms；在 every-N 曲线中 p95 TPOT=7.65 ms，明显优于 N=1 的 15.02 ms；token-metrics curve 中 N=4 的 token multiplier=0.2857。
- N=8 性能更好，但策略更激进，应保留为 stress point，而不是直接作为默认。
- 最终 quality proof 仍未完全闭环：copy-quality 已证明 baseline 非零时没有观察到 drop，但 baseline 太弱；下一步需要换成更强任务/模型，或等真实 stale residual 实现后复跑同一 N 曲线。

### 17.5 真实 provider-side stale residual 开关

目标：

把 every-N 从 benchmark 的 latency-side 模拟推进到真实 LoRA residual
provider 路径。也就是说，不再只是把每 token residual latency 按比例缩小，
而是在 `vllm/lora/edge_lora_provider.py` 中真正跳过部分 socket RPC，并复用
上一次 edge residual。

实现：

- 新增环境变量 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N`。
- 默认 `N=1`，保持原有行为不变。
- 当 `N>1` 时，provider 第 1、1+N、1+2N... 次调用真实 socket worker。
- 中间 provider calls 如果 cached delta 的 shape/device/dtype 与当前 output
  匹配，则直接复用 cached residual。
- prefill/decode shape 切换、batch shape 变化或 dtype/device 不匹配时强制
  refresh，避免拿错 residual。
- trace 中新增 `stale_residual_reused`、`stale_residual_every_n`、
  `stale_residual_call_index`、`stale_residual_refresh_reason`。

已验证：

- 本地 `.venv/bin/python -m py_compile vllm/lora/edge_lora_provider.py` 通过。
- 同步到 5090 后，`/home/hucc/vllm/.venv/bin/python -m py_compile` 通过。
- 5090 上 `edge_lora_provider_resolver_verify.py` 通过；同时把 dummy provider
  的 `codec_backend` 和 every-N `config_key` 形状更新到当前实现，防止
  provider reuse/switch verifier 停留在旧接口。
- 5090 helper smoke 验证 `N=4` 行为：
  - call1: `scheduled_refresh`
  - call2: `reuse`
  - call3: `reuse`
  - call4: `shape_device_dtype_mismatch`
  - call5: `scheduled_refresh`

边界：

- 当前计数是 provider-call 级别，不是严格 request-token 级别。对单 layer /
  targeted qkv worker 来说，它近似 decode token 节奏；多 layer、多 request
  batch 下需要后续接入 request/token-aware scheduler。
- 已补 5090 `8016` + Jetson `9210` 的真实 provider-side serving smoke；
  但它仍是 qkv-only、小请求 smoke，不是最终 token-path TPOT proof。
- 下一步必须补 request/token-aware trace，并在更可控的 decode-loop
  benchmark 中复跑 N=1/2/4/8 的 TPOT + quality。

### 17.6 Provider-side stale residual serving smoke

目标：

验证 `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N` 是否真的进入 OpenAI serving
+ Jetson provider 路径，而不是只在 benchmark 里做 latency-side 模拟。

配置：

| item | value |
|---|---|
| server | 5090 `localhost:8016` |
| edge worker | Jetson `100.119.106.3:9210` |
| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |
| requests | 8 |
| request rate | 2 req/s |
| max tokens | 8 |

结果文件：

- `provider_side_stale_residual_smoke_20260701.md/json`
- `openai_8016_staleN1_qkv_smoke_r2_t8_req8_20260630.json`
- `openai_8016_staleN4_qkv_smoke_r2_t8_req8_20260630.json`
- `openai_edge_8016_staleN1_qkv_trace_20260630.jsonl`
- `openai_edge_8016_staleN4_qkv_trace_20260630.jsonl`

关键结果：

| N | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | trace rows | real provider calls | stale reuse calls | reuse ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8/8 | 9249.13 ms | 905.02 ms | 9768.46 ms | 0.82 req/s | 4 | 4 | 0 | 0.000 |
| 4 | 8/8 | 1150.50 ms | 7.07 ms | 1173.48 ms | 2.21 req/s | 8 | 3 | 5 | 0.625 |

结论：

- N=4 trace 中真实出现 `stale_residual_reused=true`，证明 provider-side
  skip/reuse 已进入真实 serving 路径。
- N=1 没有 reuse，provider RTT p95 为 4753.25 ms，说明逐次真实远程
  provider RPC 会严重放大 TPOT/e2e。
- N=4 p95 TPOT 从 N=1 的 905.02 ms 降到 7.07 ms，说明跳过/复用
  provider RPC 对 TPOT tail 有实际效果。

边界：

- 当前 qkv-only graph-safe path 的 provider-call 粒度不等于严格
  request-token 粒度：N=1 只有 4 条 provider trace，N=4 有 8 条 trace。
- 因此这次结果只能写成 provider-side serving smoke，不能写成最终
  token-path TPOT proof。
- 下一步需要 request/token-aware trace，或在 decode-loop benchmark 中强制
  每 token 触发 provider，再跑 N=1/2/4/8 曲线和质量检查。

### 17.7 Token-step TPOT 曲线

目标：

补一个比 OpenAI serving smoke 更可控的 token-step benchmark。做法是每一步
都直接调用真实 `EdgeLoRAResidualProvider` 和 Jetson `9210` qkv worker，
避免 serving/cudagraph batching 让 provider-call 粒度变得难解释。

结果文件：

- `token_step_tpot_conclusion_20260701.md/json`
- `provider_side_token_step_stale_curve_20260701.md/json`
- `provider_side_token_step_stale_curve_highN_20260701.md/json`
- `provider_side_token_step_stale_curve_20260701_N*.provider_trace.jsonl`
- `provider_side_token_step_stale_curve_highN_20260701_N*.provider_trace.jsonl`

结果：

| N | steps | real calls | reuse calls | reuse ratio | step mean | step p95 | reuse p95 | provider RTT p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 32 | 0 | 0.000 | 178.56 ms | 59.86 ms | 0.00 ms | 58.18 ms |
| 2 | 32 | 16 | 16 | 0.500 | 31.52 ms | 59.56 ms | 0.25 ms | 58.17 ms |
| 4 | 32 | 8 | 24 | 0.750 | 16.75 ms | 59.52 ms | 0.25 ms | 58.09 ms |
| 8 | 32 | 4 | 28 | 0.875 | 9.32 ms | 59.26 ms | 0.23 ms | 58.02 ms |
| 16 | 64 | 4 | 60 | 0.938 | 4.74 ms | 50.36 ms | 0.20 ms | 58.15 ms |
| 32 | 64 | 2 | 62 | 0.969 | 2.88 ms | 0.20 ms | 0.17 ms | 57.80 ms |

结论：

- every-N 真实降低 provider RPC 次数，符合预期：N=4 为 8 次真实 RPC +
  24 次 reuse，N=8 为 4 次真实 RPC + 28 次 reuse。
- mean token-step latency 明显下降：N=1 为 178.56 ms，N=4 为 16.75 ms，
  N=8 为 9.32 ms。
- 但 N<=16 的 step p95 仍接近 58-60 ms，因为 p95 仍采样到 scheduled
  refresh step。
- N=32 把 refresh ratio 降到 3.125%，step p95 才降到 0.20 ms；但它的
  residual 过旧风险更高，不能未经质量验证直接作为默认策略。

因此当前 TPOT 优化方向变得更清楚：

> N=4/8 适合作为默认候选；要进一步压 p95 TPOT，下一步不是继续盲目增大 N，
> 而是做 serving overlap / async refresh / batch scheduler，把 refresh step
> 从用户可见 token path 中隐藏掉。

### 17.8 Async-refresh TPOT prototype

目标：

验证如果 scheduled refresh 不阻塞当前 token，而是在后台访问 Jetson provider，
前台 token path 只消费 cached residual，p95 TPOT 是否能避开 58-60 ms
provider RTT。

实现方式：

- 新增 controlled benchmark：`run_async_refresh_token_step_benchmark_20260701.py`。
- 不改 vLLM serving 主路径，先在实验脚本里用后台线程发真实 Jetson refresh。
- 前台 token step 只做 cached residual add，并用 `token_compute_ms=8` 模拟
  base decode compute。

结果文件：

- `async_refresh_token_step_benchmark_20260701.md/json`
- `async_refresh_tpot_conclusion_20260701.md/json`
- `async_refresh_token_step_benchmark_20260701_N*.provider_trace.jsonl`

结果：

| N | visible mean | visible p95 | scheduled | started | completed | skipped pending | refresh p95 | provider RTT p95 | cache age p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.19 ms | 8.23 ms | 16 | 8 | 8 | 8 | 60.52 ms | 59.01 ms | 7.00 |
| 8 | 8.19 ms | 8.21 ms | 8 | 8 | 8 | 0 | 59.86 ms | 58.57 ms | 7.00 |
| 16 | 8.18 ms | 8.21 ms | 4 | 4 | 4 | 0 | 59.55 ms | 58.20 ms | 14.00 |

结论：

- async refresh 能把真实 Jetson refresh p95 约 59-60 ms 留在后台，前台
  visible p95 降到约 8.2 ms。
- N=4 的 visible p95 也低，但 16 次 scheduled refresh 只有 8 次真正启动，
  另外 8 次因为上一次 refresh 仍 pending 被跳过，说明 `4 * 8 ms` 间隔
  不足以覆盖当前 provider RTT。
- N=8 是当前 controlled prototype 的第一个稳定点：scheduled refresh 全部
  启动并完成，没有 pending skip，visible p95=8.21 ms。

因此下一步从“调 N”转成“实现 overlap”：

> 先做 `N=8 + async refresh/overlap` 的真实 vLLM serving path，再回头看
> `N=4 + batch scheduler` 是否能吸收 pending refresh。

### 17.9 Provider 内置 async refresh 与稳态 TPOT

目标：

把 17.8 的实验脚本 prototype 下沉到 `EdgeLoRAResidualProvider` 原型实现中，
验证 async refresh 不是只在外部 benchmark 中成立，而是 provider 自身可以把
远端 Jetson refresh 从前台 token path 中移出去。

代码改动：

- `vllm/lora/edge_lora_provider.py`
  - 新增 `VLLM_EDGE_LORA_ASYNC_REFRESH=1` 开关。
  - `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=N` 仍然控制 refresh 周期。
  - scheduled refresh 时，如果已有 cached residual，则前台返回缓存，同时后台
    线程请求 Jetson worker 并在完成后更新缓存。
  - provider config key 加入 async 开关，避免不同策略复用同一个 provider。
  - provider close 时等待后台 refresh 完成并清理线程池。
- `multiLora/experiments/run_provider_side_token_step_stale_curve_20260701.py`
  - 新增 `--async-refresh`、`--token-compute-ms`、`--warmup-steps`。
  - 记录 `async_refresh_started`、`async_refresh_pending`。
- `multiLora/experiments/edge_lora_provider_resolver_verify.py`
  - dummy provider 的 config key 同步包含 async 开关。

验证：

- 本地 py_compile 通过。
- 5090 py_compile 通过。
- 5090 `edge_lora_provider_resolver_verify.py` 通过。
- Jetson `100.119.106.3:9210` worker 真实在线。
- 5090 GPU3 上完成 provider-side token-step benchmark。

为什么加 warmup：

第一次 provider 调用需要 seed cache，这更像 TTFT/启动成本；TPOT 应该看后续
decode token 的稳态路径。因此新增 `warmup_steps=1`，把首次同步 cache seed
从统计中排除。

结果文件：

- `provider_side_token_step_sync_baseline_t8_warm_20260701.md/json`
- `provider_side_token_step_async_provider_curve_warm_20260701.md/json`

稳态结果：

| 模式 | N | real calls | reuse calls | async started | async pending | step mean | step p95 | provider RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 1 | 64 | 0 | 0 | 0 | 67.67 ms | 68.56 ms | 58.58 ms |
| sync | 8 | 8 | 56 | 0 | 0 | 15.77 ms | 67.47 ms | 58.46 ms |
| async | 4 | 0 | 64 | 8 | 8 | 8.44 ms | 8.57 ms | background约58 ms |
| async | 8 | 0 | 64 | 8 | 0 | 8.51 ms | 8.65 ms | background约58 ms |
| async | 16 | 0 | 64 | 4 | 0 | 8.46 ms | 8.61 ms | background约58 ms |

结论：

- sync N=8 能降低 mean，但 p95 仍然接近 58-68 ms，因为 scheduled refresh
  token 仍在前台等待 Jetson。
- provider 内置 async refresh 后，N=8 的前台稳态 p95 降到 8.65 ms，
  而 trace 中后台 refresh 仍真实完成，说明 58 ms provider RTT 被隐藏到后台。
- N=4 虽然 p95 也低，但出现 8 次 async pending，说明 refresh 请求太密；
  当前还不能作为稳定默认点。
- N=16 稳定但 residual 更旧；当前推荐下一阶段以 N=8 作为默认实验点。

当前边界：

- 这是 controlled provider benchmark，还不是完整 OpenAI serving benchmark。
- 质量还没验证，不能只根据 TPOT 选 N。
- async refresh 当前只有单 provider 后台线程；多 request、多 adapter、多 layer
  需要 scheduler/grouped refresh。

下一步：

1. 在完整 serving path 中打开 `N=8 + VLLM_EDGE_LORA_ASYNC_REFRESH=1`，测
   request/token-aware TPOT。
2. 增加 request id、token step、layer name 的 trace。
3. 对 N=4/8/16 补质量实验，确认 stale/async residual 对任务正确率的影响。
4. 做 grouped/batch refresh scheduler，优先解决 N=4 pending 问题。

### 17.10 OpenAI serving path async N=8 smoke

目标：

把 17.9 中 provider 内置的 async refresh 放进完整 OpenAI serving path，而不
只停留在 provider controlled benchmark。

第一次 serving 复测：

- 配置：5090 `8016` + Jetson `9210`，layer0 `qkv_proj` only，INT8 wire，
  `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`，
  `VLLM_EDGE_LORA_ASYNC_REFRESH=1`。
- 结果：16 requests、2 req/s、max_tokens=8 成功，但 trace 中没有
  `async_refresh_started`。
- 原因：完整 serving 中 output shape 会随 prefill/decode/batch 变化，旧实现
  只有单个 cached delta。第 9 次 scheduled refresh 时 cache shape 不匹配，
  触发 `shape_device_dtype_mismatch`，于是走了同步 RPC 而不是 async refresh。

修正：

- `EdgeLoRAResidualProvider` 的 stale cache 从单个 cached delta 改成按
  `(shape, device, dtype)` 分桶。
- trace 新增 `cache_key` 和 `cache_entries`，用来解释 serving 中不同 shape
  的 cache 行为。

复测结果文件：

- `openai_8016_asyncN8_qkv_serving_smoke_20260701.md/json`
- `openai_8016_asyncN8_qkv_smoke_r2_t8_req16_20260701_r2.json`
- `openai_edge_8016_asyncN8_qkv_trace_20260701_r2.jsonl`

Serving 结果：

| metric | value |
|---|---:|
| completed | 16/16 |
| mean TTFT | 100.96 ms |
| p95 TTFT | 289.80 ms |
| mean TPOT | 3.63 ms |
| p95 TPOT | 5.09 ms |
| mean e2e | 126.39 ms |
| p95 e2e | 323.01 ms |
| SLO | 0.8125 |

Provider trace：

| metric | value |
|---|---:|
| trace rows | 13 |
| foreground real RPC | 3 |
| foreground reuse | 9 |
| async started | 1 |
| background completed | 1 |
| async pending | 0 |
| foreground real provider RTT p95 | 277.66 ms |
| background provider RTT p95 | 231.65 ms |

Cache shape：

- `[24, 4096]`: 2 rows
- `[16, 4096]`: 8 rows
- `[2, 4096]`: 2 rows
- `null`: 1 background completion row

结论：

- provider 内置 async refresh 已经真实进入 OpenAI serving path；trace 中
  出现 `async_refresh_started=1` 和 `async_refresh_completed=1`。
- 分桶 cache 是完整 serving 必需的，否则 batch/prefill/decode shape 变化会
  让 async refresh 无法稳定启动。
- 本次 p95 TPOT 为 5.09 ms，说明 serving path 中至少有一次约 231 ms 的
  Jetson refresh 被隐藏到了后台。

边界：

- 这是 smoke，不是最终 A/B。下一步要在同一 server 配置下比较
  `sync N=8` 和 `async N=8`。
- 当前 trace 仍是 provider-call 粒度，还不是严格 request-token-aware trace。
- 还没有质量验证，不能仅凭 TPOT 选择默认 N。

### 17.11 Sync vs Async N=8 同口径 A/B

目标：

确认 17.10 的 async 收益不是由不同 workload 或 server 状态造成的，而是在同一
serving 配置下切换 async 开关得到的。

固定配置：

| item | value |
|---|---|
| server | 5090 `localhost:8016`, GPU3 |
| edge worker | Jetson `100.119.106.3:9210` |
| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |
| stale N | 8 |
| requests | 16 |
| request rate | 2 req/s |
| max tokens | 8 |
| base/adapter | Qwen3-0.6B + Meow LoRA |

唯一变量：

- sync：`VLLM_EDGE_LORA_ASYNC_REFRESH=0`
- async：`VLLM_EDGE_LORA_ASYNC_REFRESH=1`

结果文件：

- `openai_8016_sync_vs_async_N8_qkv_ab_20260701.md/json`
- sync: `openai_8016_syncN8_qkv_smoke_r2_t8_req16_20260701_r1.json`
- sync trace: `openai_edge_8016_syncN8_qkv_trace_20260701_r1.jsonl`
- async: `openai_8016_asyncN8_qkv_smoke_r2_t8_req16_20260701_r2.json`
- async trace: `openai_edge_8016_asyncN8_qkv_trace_20260701_r2.jsonl`

Serving A/B：

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | mean e2e | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 16/16 | 144.31 ms | 330.76 ms | 6.61 ms | 10.95 ms | 189.81 ms | 431.43 ms | 0.6875 |
| async N=8 | 16/16 | 100.96 ms | 289.80 ms | 3.63 ms | 5.09 ms | 126.39 ms | 323.01 ms | 0.8125 |

Provider trace A/B：

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 12 | 5 | 7 | 0 | 0 | 0 | 277.49 ms | 0.00 ms |
| async N=8 | 13 | 3 | 9 | 1 | 1 | 0 | 277.66 ms | 231.65 ms |

结论：

- async N=8 把 p95 TPOT 从 10.95 ms 降到 5.09 ms，下降约 53.5%。
- sync N=8 有 2 次 `scheduled_refresh` 留在前台；async N=8 把其中一次
  变成后台 refresh。
- p95 e2e 从 431.43 ms 降到 323.01 ms，SLO 从 0.6875 提升到 0.8125。
- 这一步首次在完整 OpenAI serving path 上完成了同口径 sync/async A/B，
  证明 async refresh 对 TPOT tail 有直接性能收益。

剩余边界：

- 仍然是短 smoke，需要更长 trace 验证稳定性。
- 还没有质量实验，不能只用 TPOT 决定默认策略。
- trace 仍是 provider-call 粒度，后续要补 request-token-aware trace。

### 17.12 Sync vs Async N=8 长 trace

目标：

把 17.11 的短 A/B 扩成 64 requests 长 trace，验证 async N=8 是否在多个
refresh 周期下仍稳定，并找出更高 request rate 下的新瓶颈。

配置：

| item | value |
|---|---|
| server | 5090 `localhost:8016`, GPU3 |
| edge worker | Jetson `100.119.106.3:9210` |
| policy | layer0 `qkv_proj` only, INT8 wire, torch_cuda codec |
| stale N | 8 |
| requests | 64 |
| max tokens | 8 |
| base/adapter | Qwen3-0.6B + Meow LoRA |

结果文件：

- `openai_8016_sync_vs_async_N8_qkv_longtrace_20260701.md/json`
- async rate=2: `openai_8016_asyncN8_qkv_long_r2_t8_req64_20260701.json`
- async trace: `openai_edge_8016_asyncN8_qkv_long_r2_trace_20260701.jsonl`
- sync rate=2: `openai_8016_syncN8_qkv_long_r2_t8_req64_20260701.json`
- sync trace: `openai_edge_8016_syncN8_qkv_long_r2_trace_20260701.jsonl`
- async overload rate=4: `openai_8016_asyncN8_qkv_long_r4_t8_req64_20260701.json`
- async overload trace: `openai_edge_8016_asyncN8_qkv_long_r4_trace_20260701.jsonl`

Rate=2 serving A/B：

| mode | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | mean e2e | p95 e2e | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 64/64 | 68.27 ms | 260.54 ms | 4.26 ms | 8.33 ms | 20.26 ms | 97.91 ms | 310.35 ms | 0.8906 |
| async N=8 | 64/64 | 51.24 ms | 190.31 ms | 3.87 ms | 6.61 ms | 7.20 ms | 78.12 ms | 235.81 ms | 0.9531 |

Rate=2 provider trace：

| mode | rows | foreground real RPC | foreground reuse | async started | background completed | async pending | foreground RTT p95 | background RTT p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync N=8 | 48 | 9 | 39 | 0 | 0 | 0 | 266.14 ms | 0.00 ms |
| async N=8 | 53 | 4 | 44 | 5 | 5 | 0 | 272.19 ms | 231.64 ms |

Rate=4 overload 边界：

| metric | value |
|---|---:|
| completed | 64/64 |
| p95 TTFT | 13936.56 ms |
| p95 TPOT | 2538.33 ms |
| p95 e2e | 22243.44 ms |
| throughput | 2.81 req/s |
| trace rows | 8 |
| foreground real RPC | 8 |
| foreground reuse | 0 |
| async started | 0 |
| shape mismatch | 7 |
| foreground RTT p95 | 5590.08 ms |

结论：

- Rate=2 长 trace 下，async N=8 的稳定性成立：5 次后台 refresh 全部完成，
  `async pending=0`。
- p95 TPOT 从 8.33 ms 降到 6.61 ms，p99 TPOT 从 20.26 ms 降到 7.20 ms，
  SLO 从 0.8906 提升到 0.9531。
- Rate=4 暴露新瓶颈：batch shape 连续变大，每次都是新 cache key，因此
  reuse=0、async 不启动，provider RTT p95 达 5590.08 ms。

下一步因此从“async 是否有效”转成“高负载下如何保持 cache 命中”：

1. 做 batch-shape-aware / row-slice cache，避免大 batch shape 变化导致全 miss。
2. 做 grouped refresh scheduler，让多个请求共享一个 refresh window。
3. 增加 request-token-aware trace，把 provider-call 与具体请求 token 对齐。

### 17.13 Row-bucket cache 实验

目标：

针对 17.12 中 rate=4 的过载现象，验证是否可以用 batch-shape-aware cache
减少 shape miss。新增实验开关：

```text
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=<N>
```

默认 `0`，不改变原路径。设置为 128/256 时，provider 会把 request rows
padding 到 bucket 上界，缓存按 bucket shape 复用，返回前再 slice 回真实行数。

代码改动：

- `vllm/lora/edge_lora_provider.py`
  - 新增 `CACHE_ROW_BUCKET_ENV`。
  - provider config key 加入 bucket size，避免不同 bucket 设置错误复用。
  - cache key 从 exact output shape 扩展为 bucketed row shape。
  - 真实远程请求可 padding 到 bucket rows，返回 delta 后 slice 回真实 output。
- `multiLora/experiments/run_provider_shape_bucket_cache_benchmark_20260701.py`
  - 新增 controlled varying-shape benchmark。

验证：

- 本地 py_compile 通过。
- 5090 py_compile 通过。
- 5090 resolver verifier 通过。
- Jetson `9210` 真实 provider benchmark 通过。
- 5090 OpenAI serving rate=4 bucket smoke 完成。

结果文件：

- `row_bucket_cache_tpot_experiment_20260701.md/json`
- `provider_shape_bucket_cache_benchmark_20260701.md/json`
- `provider_shape_bucket_cache_async_repeated_20260701.md/json`
- serving bucket=128:
  `openai_8016_asyncN8_bucket128_qkv_r4_t8_req64_20260701.json`
- serving bucket=256:
  `openai_8016_asyncN8_bucket256_qkv_r4_t8_req64_20260701.json`

Controlled varying-shape benchmark：

| bucket | real calls | reuse calls | reuse ratio | step p95 |
|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 0.000 | 5599.46 ms |
| 128 | 2 | 6 | 0.750 | 8719.61 ms |
| 256 | 1 | 7 | 0.875 | 7007.15 ms |

Controlled repeated-shape async benchmark：

| bucket | real calls | reuse calls | reuse ratio | step p95 |
|---:|---:|---:|---:|---:|
| 0 | 8 | 24 | 0.750 | 4141.62 ms |
| 128 | 2 | 30 | 0.938 | 2344.90 ms |
| 256 | 1 | 31 | 0.969 | 0.60 ms |

Serving rate=4 对比：

| mode | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | real RPC | reuse |
|---|---:|---:|---:|---:|---:|---:|
| no bucket | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 8 | 0 |
| bucket=128 | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 2 | 1 |
| bucket=256 | 30579.99 ms | 11.30 ms | 11.74 ms | 30655.67 ms | 2 | 1 |

结论：

- row-bucket cache 证明了 batch-shape-aware cache 的方向有效：rate=4 的
  p95 TPOT 从 2538.33 ms 降到约 11-13 ms。
- 但它不能直接作为最终策略，因为首次同步 seed 大 bucket 会严重伤 TTFT：
  bucket=128/256 的 p95 TTFT 分别为 14.76s/30.58s。
- 当前最合理的下一步不是继续增大 bucket，而是做 background prewarm /
  grouped refresh / row-slice cache，避免用户请求在前台同步 seed 大 bucket。

### 17.14 Bucket prewarm 实验

目标：

验证能否把 17.13 的大 bucket seed 从前台同步路径移到后台，保留 TPOT 收益，
同时避免 TTFT 被大 bucket payload 打爆。

新增开关：

```text
VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1
```

语义：

- 前台 cache miss 先按 exact shape 请求，不同步 padding 到大 bucket。
- 如果 bucket cache 缺失，则尝试后台 prewarm bucket cache。
- 后续新增 no-wait 修正：如果 pending prewarm 与当前 exact miss 无关，不再
  强制 wait。

结果文件：

- `bucket_prewarm_tpot_experiment_20260701.md/json`
- `provider_shape_bucket_prewarm_async_20260701.md/json`
- `provider_shape_bucket_prewarm_async_nowait_20260701.md/json`

Controlled prewarm 结果：

| mode | bucket | real calls | reuse calls | reuse ratio | step p95 |
|---|---:|---:|---:|---:|---:|
| prewarm v1 | 128 | 3 | 13 | 0.8125 | 5928.70 ms |
| prewarm v1 | 256 | 2 | 14 | 0.8750 | 3866.63 ms |
| prewarm no-wait | 128 | 3 | 13 | 0.8125 | 6273.55 ms |
| prewarm no-wait | 256 | 2 | 14 | 0.8750 | 3565.43 ms |

结论：

- Provider 内部 prewarm 能启动后台 bucket seed，但仍不能根治 p95，因为前台
  exact miss 仍然会落到真实 Jetson RPC。
- no-wait 只小幅改善 bucket=256，对 bucket=128 没有改善。
- 因此下一步不能只在 provider 内部被动 prewarm；需要 scheduler 层提前预测
  或组织未来 batch bucket，做 grouped/background refresh，或者用多连接/多
  worker 把 seed 从用户前台请求中完全移走。

### 17.15 Prewarmed serving 阶段性节点

目标：

把 17.14 的结论推进到真实 OpenAI serving：如果 bucket cache 已经被提前
seed，rate=4 下 TPOT 是否能真正恢复，而不是只在 controlled benchmark 里好看。

做法：

- 在 5090 `8016` 启动 vLLM OpenAI server；
- Jetson `9210` 继续作为 qkv-only edge LoRA provider；
- 环境设置：
  - `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`
  - `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
  - `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`
  - `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=1`
- 先跑 16 requests warmup，让 bucket cache 被 seed；
- 再跑 64 requests measured，request rate=4，max_tokens=8。

结果文件：

- `bucket_prewarmed_serving_tpot_experiment_20260701.md/json`
- warmup:
  `openai_8016_asyncN8_bucket128_prewarm_warmup_r4_t8_req16_20260701.json`
- measured:
  `openai_8016_asyncN8_bucket128_prewarmed_r4_t8_req64_20260701.json`
- trace:
  `openai_edge_8016_asyncN8_bucket128_prewarm_trace_20260701.jsonl`

Serving rate=4 对比：

| mode | p95 TTFT | p95 TPOT | p99 TPOT | p95 e2e | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|
| no bucket | 13936.56 ms | 2538.33 ms | 2897.82 ms | 22243.44 ms | 2.81 req/s | - |
| bucket=128 cold | 14756.42 ms | 12.72 ms | 13.59 ms | 14844.77 ms | 4.17 req/s | - |
| bucket=128 warmup phase | 6695.12 ms | 7.57 ms | 8.81 ms | 6747.74 ms | 2.30 req/s | 0.00 |
| bucket=128 prewarmed measured | 43.67 ms | 5.55 ms | 7.29 ms | 77.41 ms | 4.69 req/s | 1.00 |

Trace 结果：

| item | count |
|---|---:|
| trace rows | 54 |
| foreground real RPC | 2 |
| foreground cache reuse | 49 |
| background completed | 3 |
| bucket prewarm started | 1 |
| foreground async refresh started | 3 |
| foreground async refresh pending | 3 |

好的结果：

- p95 TPOT 相对 no-bucket 从 2538.33 ms 降到 5.55 ms；
- p95 TTFT 相对 cold bucket=128 从 14756.42 ms 降到 43.67 ms；
- trace 中 49 次前台 cache reuse，说明 measured 阶段基本没有被 provider RPC 卡住；
- measured SLO 达到 1.00。

坏的结果 / 边界：

- warmup 阶段本身 p95 TTFT 仍有 6695.12 ms，说明 seed 成本没有消失，只是被提前支付；
- 这还是 single adapter / qkv-only / prewarmed serving，不是完整多 adapter 生产负载；
- scheduler 自动 prewarm、grouped refresh、request-token-aware trace 还没真正实现。

修正后的下一步：

1. 把手动 warmup 变成 scheduler admission 阶段自动 prewarm。
2. 按 adapter/layer/precision/row bucket 做 grouped refresh。
3. 在 trace 中记录 `provider_start`、`provider_ready`、`need_time`、
   `provider_wait`，证明 provider latency 真正被 overlap 隐藏。
4. 回到多 adapter hot/cold workload 复跑，确认不是 single-adapter 特例。
5. 对真实 stale residual + bucket prewarm 组合补 quality smoke。

代码审查补充：

- scheduler 已经在 `_build_edge_lora_execution_metadata()` 里为 scheduled
  requests 生成 edge LoRA runtime metadata。
- worker 侧 `InputBatch.update_edge_lora_execution_metadata()` 每步更新这份
  metadata，`make_lora_inputs()` 再把它传入 LoRA mapping。
- LoRA linear hook 最终通过 Punica wrapper 把 metadata 交给
  `EdgeLoRAResidualProvider`。
- 因此 scheduler-owned prewarm 可以沿用现有 metadata 通道，先增加 prewarm
  intent，而不是一开始就大改 scheduler 主循环。

本轮顺手修正了一个 TPOT 相关小问题：

- 如果当前请求等待到了匹配的 pending async refresh，provider 现在会立刻从
  cache 复用 delta；
- 之前等待完成后仍可能继续发一次前台 provider RPC；
- 新增 trace reason：`async_refresh_waited_reuse`；
- 新增 trace 字段：`async_refresh_waited`、`async_refresh_wait_ms`。

验证：

- 本地 `py_compile` 通过；
- 5090 `py_compile` 通过；
- 5090 `edge_lora_provider_resolver_verify.py` 通过；
- 5090 monkeypatch smoke 验证 pending async wait 后不会触发重复前台 RPC。

### 17.16 Scheduler prewarm intent 接入

目标：

把 17.15 的手动 warmup 结果向真实 scheduler-owned prewarm 推进一步。当前先不
大改 scheduler 主循环，而是沿用已有 `edge_lora_scheduler_policy` metadata
通道，让 request policy 显式携带 prewarm intent。

新增协议：

| field/env | 含义 |
|---|---|
| `edge_lora_prewarm=true` | 该 request/layer 允许 provider 主动预热 bucket cache |
| `edge_lora_scheduler_prewarm=true` | 同义字段，强调来自 scheduler policy |
| `edge_lora_prewarm_bucket_rows=128` | 只对指定 row bucket 生效 |
| `VLLM_EDGE_LORA_SCHEDULER_PREWARM=1` | 实验环境统一开启 prewarm intent |

代码改动：

- `vllm/lora/edge_lora_metadata.py`
  - materialize runtime metadata 时规范化 `edge_lora_prewarm`；
  - 保留 `edge_lora_prewarm_bucket_rows`；
  - 支持环境变量 `VLLM_EDGE_LORA_SCHEDULER_PREWARM`。
- `vllm/v1/core/sched/scheduler.py`
  - `scheduler_metadata` debug trace 增加 `prewarm_request_ids`。
- `vllm/lora/edge_lora_provider.py`
  - 新增 `_metadata_requests_prewarm()`；
  - cache reuse 路径中，如果 exact cache 已命中但 bucket cache 缺失，会按
    scheduler intent 启动后台 bucket prewarm；
  - exact miss 路径也会按 scheduler intent 尝试 prewarm；
  - 新增 trace reason：`scheduler_prewarm_started`、
    `scheduler_prewarm_pending`、`scheduler_prewarm_completed`。

验证：

- 本地 `py_compile` 通过；
- 5090 `py_compile` 通过；
- 5090 `edge_lora_provider_resolver_verify.py` 通过；
- 5090 metadata smoke 验证 prewarm intent 被 materialize；
- 5090 provider monkeypatch smoke 验证 scheduler intent 会触发后台 bucket
  prewarm。

边界：

- 这仍不是完整 admission scheduler；它是 metadata-driven 自动 prewarm 的第一步。
- 下一步要在 OpenAI serving extra body 中加入 `edge_lora_prewarm=true`，复跑
  rate=4 A/B，看能否用真实请求自然 seed bucket，而不是单独手动 warmup。

### 17.17 Scheduler prewarm serving smoke

目标：

验证 17.16 的 prewarm intent 在真实 OpenAI serving 中是否能替代手动 warmup。

做法：

- 新增 extra body：
  `openai_edge_lora_extra_body_layer0_qkv_only_int8_scheduler_prewarm_20260701.json`
- 设置 `edge_lora_prewarm=true` 和 `edge_lora_prewarm_bucket_rows=128`。
- server 环境：
  - `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`
  - `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
  - `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`
  - `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM=0`
- 先用 8 requests / 2 req/s / max_tokens=4 做 smoke。

结果文件：

- `scheduler_prewarm_tpot_smoke_20260701.md`
- `openai_8016_scheduler_prewarm_smoke_r2_t4_req8_20260701.json`
- `openai_8016_scheduler_prewarm_smoke_r2_t4_req8_afterfix_20260701.json`
- `openai_8016_scheduler_prewarm_smoke_r2_t4_req8_asyncsocket_20260701.json`

结果：

| run | p95 TTFT | p95 TPOT | p95 e2e | throughput | 结论 |
|---|---:|---:|---:|---:|---|
| scheduler intent v1 | 4429.64 ms | 5.99 ms | 4447.45 ms | 1.73 req/s | intent 下来了，但 foreground 仍同步 bucket seed |
| foreground exact fix | 4748.70 ms | 6.61 ms | 4768.48 ms | 1.41 req/s | foreground exact 生效，但后台 seed 仍拖慢 |
| async socket attempt | 119816.19 ms | 6.30 ms | 119816.19 ms | 0.07 req/s | 当前 worker 多连接后台 seed timeout，已回退 |

好的结果：

- `scheduler_prewarm_requested=true` 已进入 provider trace。
- foreground exact 修正后，第一次请求的 `request_output_shape=[24,4096]`，
  不再同步请求 `[128,4096]`。
- TPOT 仍在 6 ms 左右，说明 bucket/reuse 对 decode token 有效。

坏的结果：

- TTFT 仍是秒级，因为后台 bucket seed 仍会占用同一 provider/worker 队列。
- 尝试独立 async socket 后，Jetson worker 在真实 serving 中 timeout，
  EngineCore 被拉死，因此不能采用这个简单方案。

修正：

- 回退独立 async socket 改动。
- 保留 scheduler prewarm intent、foreground exact 修正和 trace 字段。

下一步：

1. 做 worker/provider 侧优先级队列：foreground RPC 优先，prewarm 低优先级。
2. 或启动独立 prewarm-only worker 端口，避免 prewarm 影响 foreground serving。
3. 再复跑 rate=4 64-request A/B。

### 17.18 Prewarm-only worker port + skip-wait 修正

目标：

继续围绕 TPOT 优化，把 17.17 暴露出的两个问题拆开处理：

1. 后台 prewarm 不能和 foreground RPC 共享同一个 socket/worker 队列。
2. foreground 不应该等待 pending scheduler prewarm 完成，否则 TTFT 会被后台
   bucket seed 拖到秒级。

代码改动：

- `vllm/lora/edge_lora_provider.py`
  - 新增 `VLLM_EDGE_LORA_PREWARM_PORT`；
  - background async refresh 使用独立 prewarm socket；
  - request id 加锁，避免 foreground/prewarm 两条 socket 并发时复用 id；
  - scheduler prewarm pending 时，foreground 不再 `_finish_async_refresh(wait=True)`，
    而是继续走 foreground exact delta；
  - `config_key` 纳入 prewarm port，避免 resolver 复用旧 provider。

部署方式：

| role | machine | port | weight |
|---|---|---:|---|
| foreground qkv worker | Jetson | 9210 | layer0 qkv |
| prewarm-only qkv worker | Jetson | 9214 | layer0 qkv |
| OpenAI server | 5090 GPU3 | 8016 | Qwen3-0.6B + Meow LoRA |

验证过程：

1. 第一次直接跑失败：foreground 配置仍指向 `9210`，但 `9210` 没有监听，
   第一条请求 `ConnectionRefused`，EngineCore 退出。
2. 补启动 Jetson `9210` foreground worker 后，smoke 跑通。
3. 未加 skip-wait 时，trace 出现 `async_refresh_waited_reuse`，
   `async_refresh_wait_ms=4516.78`，说明 foreground 仍在等后台 prewarm。
4. 加 skip-wait 后，trace 不再出现 `async_refresh_waited_reuse`，TPOT 恢复，
   但 cold TTFT 仍高。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p95 e2e | SLO | 读法 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| prewarm port + skip wait cold | 8 / 2 / 4 | 3315.58 ms | 4475.26 ms | 5.16 ms | 6.61 ms | 4495.03 ms | 0.125 | TPOT 已恢复，但 cold prewarm 抢 Jetson 计算导致 TTFT 秒级 |
| prewarm port + skip wait warmed smoke | 8 / 2 / 4 | 39.26 ms | 47.85 ms | 6.85 ms | 14.47 ms | 89.09 ms | 1.0 | bucket 完成后 TTFT 回到几十 ms；短 run TPOT 有尖峰 |
| prewarm port + skip wait warmed main | 64 / 4 / 8 | 27.72 ms | 35.87 ms | 4.20 ms | 6.70 ms | 78.17 ms | 1.0 | 正式 warmed run 稳定，TPOT 达到当前最好水平 |

关键 trace 证据：

- `provider_prewarm_port=9214` 证明后台 prewarm 走独立 worker。
- cold run 中仍有 foreground exact miss roundtrip 被拉到 1724.30 ms 和
  2697.22 ms，说明 `9214` 的大 bucket prewarm 会和 `9210` 抢 Jetson 计算。
- warmed run 后续请求全部走 `reuse`，foreground provider roundtrip 为 0。

当前结论：

- 对 TPOT 来说，`bucket cache + stale residual + scheduler prewarm + skip-wait`
  是有效组合；正式 warmed run p95 TPOT 为 6.70 ms，mean TPOT 为 4.20 ms。
- 对 TTFT 来说，在线 cold prewarm 仍不可接受。prewarm 需要在 admission 阶段提前
  完成，或者在 Jetson worker 上实现低优先级/限速，避免和 foreground exact miss
  同时抢计算。

下一步：

1. 先保留本阶段代码，不回退；它已经解决了 TPOT 和 foreground wait 的问题。
2. 做 prewarm admission / rate limit：第一批在线请求不要和 128-row bucket
   prewarm 同时竞争 Jetson。
3. 做 grouped/fused encode，减少 segment 分别 pack/encode/send 对 TPOT tail 的影响。
4. 复跑多 adapter hot/cold workload，验证该结果不是 single adapter 特例。

### 17.19 Async refresh min-gap 负结果

目标：

上一阶段 warmed smoke 的短样本里出现 TPOT 尖峰。怀疑原因之一是周期性
async refresh 在 decode 期间过密启动，和 foreground serving 抢 Jetson 或本地
资源。因此做一个受控开关：限制两次后台 refresh 之间至少间隔若干 provider
调用。

代码改动：

- 新增环境变量 `VLLM_EDGE_LORA_ASYNC_REFRESH_MIN_GAP_CALLS`。
- 默认值为 0，保持原行为。
- 当设置为 16 时：
  - scheduler prewarm 仍可启动；
  - foreground 仍可复用 cache；
  - 周期性 async refresh 如果距离上次启动不足 16 calls，则记录
    `async_refresh_throttled`，不启动新的后台 refresh。
- `config_key` 和 resolver verify 同步纳入该环境变量。

验证：

- 本地 `py_compile` 通过。
- 5090 `py_compile` 通过。
- 5090 `edge_lora_provider_resolver_verify.py` 通过。
- 5090 monkeypatch 验证：在 `N=8`、`min_gap=16`、call index 到 9 时，
  provider 复用 cache，并记录 `async_refresh_throttled`，没有启动后台 refresh。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | SLO | 读法 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| min-gap=16 cold | 8 / 2 / 4 | 3262.88 ms | 4406.86 ms | 4.81 ms | 6.59 ms | 7.27 ms | 0.125 | cold TTFT 仍秒级，瓶颈不是周期 refresh |
| min-gap=16 warmed main | 64 / 4 / 8 | 32.97 ms | 47.38 ms | 4.37 ms | 7.12 ms | 8.09 ms | 1.0 | min-gap 生效但 TPOT 没改善 |

对照上一阶段最佳 warmed main：

| run | mean TPOT | p95 TPOT | p99 TPOT | p95 TTFT |
|---|---:|---:|---:|---:|
| min-gap=0 warmed main | 4.20 ms | 6.70 ms | 7.75 ms | 35.87 ms |
| min-gap=16 warmed main | 4.37 ms | 7.12 ms | 8.09 ms | 47.38 ms |

trace 证据：

- `async_refresh_throttled=24`，说明开关确实生效；
- 后台 prewarm/refresh 走 `provider_prewarm_port=9214`；
- 但 TPOT p95/p99 没下降，反而略差。

当前结论：

- 简单拉大周期 refresh 间隔不是当前 TPOT 的收益点。
- TPOT 已经主要由 cache reuse 后的本地 decode/batching 波动、短输出统计，
  以及 segment pack/encode/send 的固定开销决定。
- min-gap 可以保留为稳定性/限流开关，但不作为默认优化结论。

下一步：

1. 继续保留 `min_gap` 开关，默认 0。
2. TPOT 主线转向 grouped/fused encode：减少 segment 分别 pack/encode/send。
3. 用更长输出或 token-step trace 复核 TPOT，避免短输出下 p95 被单个 token
   抖动放大。

### 17.20 N=32 refresh 周期与 grouped/coalesced 复核

目标：

在 17.19 证明 `min_gap=16` 没有改善 TPOT 后，再验证一个更直接的问题：
如果把 stale refresh 周期从 `N=8` 拉到 `N=32`，让 warmed decode 期间几乎只走
cache reuse，TPOT tail 是否会下降。

同时复核已有 grouped/coalesced 证据，避免重复实现已经测过的普通 frame 合并。

已有 grouped/coalesced 证据：

- `remote_lora_coalesced_proxy_probe.py` 支持把 qkv/o/gate_up/down 多个 worker
  payload 合成一个外部 frame。
- C++ worker 已有 `dtype_id=6` coalesced multi-module 请求。
- 历史结果显示普通 coalescing 是负结果：

| method | rows | direct mean | coalesced mean | speedup |
|---|---:|---:|---:|---:|
| python coalesced proxy | 3 | 463.88 ms | 538.57 ms | 0.861x |
| python coalesced proxy | 23 | 4106.76 ms | 4148.58 ms | 0.990x |
| C++ coalesced worker | 3 | 486.02 ms | 556.72 ms | 0.873x |
| C++ coalesced worker | 23 | 4086.02 ms | 4223.28 ms | 0.967x |
| C++ buffer-pool worker | 3 | 473.03 ms | 575.19 ms | 0.822x |
| C++ buffer-pool worker | 23 | 4094.68 ms | 4167.50 ms | 0.983x |

因此下一步如果做 grouped/fused encode，不能只是把多个 frame 合并；需要更深的
resident/fused worker，减少 per-module compute/encode/decode 和 full delta 返回。

N=32 实验配置：

- `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=32`
- `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
- `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`
- `VLLM_EDGE_LORA_PREWARM_PORT=9214`
- 仍使用 qkv-only layer0、Qwen3-0.6B Meow LoRA。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | SLO | 读法 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| N=32 cold | 8 / 2 / 4 | 2737.90 ms | 3706.56 ms | 7.79 ms | 10.83 ms | 11.96 ms | 0.125 | cold 包含 prewarm/miss，不代表 warmed TPOT |
| N=32 warmed main | 64 / 4 / 8 | 32.90 ms | 43.88 ms | 4.66 ms | 7.56 ms | 12.94 ms | 1.0 | 几乎全 reuse，但 TPOT 没改善 |

对照最佳 `N=8` warmed main：

| run | mean TPOT | p95 TPOT | p99 TPOT | p95 TTFT |
|---|---:|---:|---:|---:|
| N=8 warmed main | 4.20 ms | 6.70 ms | 7.75 ms | 35.87 ms |
| N=32 warmed main | 4.66 ms | 7.56 ms | 12.94 ms | 43.88 ms |

trace 证据：

- `reuse=47`；
- `async_refresh_started=1`、`async_refresh_completed=1`；
- foreground provider roundtrip 为 0；
- 说明 warmed decode 大部分时间已经不走远端 RPC。

当前结论：

- 当前 single-qkv warmed TPOT tail 不是周期 refresh 主导。
- `N=8` 仍是当前最好的经验配置。
- 普通 external-frame coalescing 已有负结果，不能作为下一步主要优化。

下一步：

1. 用更长输出或 token-step trace 复核 TPOT，降低短输出 p95/p99 抖动。
2. grouped/fused encode 如果继续做，应转向 resident/fused worker，而不是普通
   coalesced frame。
3. 回到多 adapter hot/cold workload，看 batch scheduler 和 adapter cache 在真实
   多 adapter 下是否还能维持 `N=8` warmed TPOT。

### 17.21 长输出 TPOT 复核

目标：

前面所有 serving smoke 主要使用 `max_tokens=4/8`。这种短输出对快速 smoke 很有用，
但 TPOT 是用 streaming chunks 计算的，chunk 数太少时，p95/p99 很容易被单个 token
或调度抖动放大。因此需要用更长输出复核真正的 warmed TPOT。

配置：

- 仍使用当前最佳组合：
  - `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`
  - `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
  - `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`
  - `VLLM_EDGE_LORA_PREWARM_PORT=9214`
  - skip-wait 修正保留
- 先跑 8 requests / rate=2 / max_tokens=4 作为 cold seed。
- 再跑 64 requests / rate=4 / max_tokens=64 作为 warmed main。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | p95 e2e | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| long-output cold seed | 8 / 2 / 4 | 2766.74 ms | 3745.77 ms | 4.72 ms | 6.49 ms | 7.17 ms | 3765.08 ms | 0.125 |
| long-output warmed main | 64 / 4 / 64 | 31.58 ms | 41.45 ms | 3.92 ms | 4.77 ms | 5.17 ms | 330.94 ms | 1.0 |

对照短输出最佳 warmed main：

| run | max_tokens | mean TPOT | p95 TPOT | p99 TPOT | p95 TTFT |
|---|---:|---:|---:|---:|---:|
| short-output warmed main | 8 | 4.20 ms | 6.70 ms | 7.75 ms | 35.87 ms |
| long-output warmed main | 64 | 3.92 ms | 4.77 ms | 5.17 ms | 41.45 ms |

trace 证据：

- warmed main 中 foreground provider 基本全是 `reuse`；
- foreground provider roundtrip 为 0；
- 后台 prewarm/refresh 走 `provider_prewarm_port=9214`；
- p95/p99 TPOT 收窄，说明短输出的坏尾巴主要是统计放大，不是 provider 路径。

当前结论：

- 当前 single-qkv warmed path 的可信 TPOT 应以长输出结果为主：
  mean 3.92 ms、p95 4.77 ms、p99 5.17 ms。
- TPOT 目标已经在 qkv-only warmed 场景基本收敛。
- 后续不要继续用 `max_tokens=4/8` 的 p95/p99 判断 TPOT 优化成败；短输出只适合
  smoke。

下一步：

1. 回到多 adapter hot/cold workload，验证长输出 TPOT 在 adapter 切换下是否稳定。
2. 继续处理 cold TTFT：prewarm admission、低优先级/限速，避免第一批在线请求和
   bucket prewarm 抢 Jetson。
3. 若继续做 grouped/fused encode，目标放在多模块/多 adapter resident worker，
   不再重复普通 frame coalescing。

### 17.22 多 adapter 长输出 TPOT 验证

目标：

验证 17.21 的长输出 TPOT 结论不是 single-adapter 特例。这里把 5090 端同时预加载
`qwen3_0p6b_meow`、`qwen3_0p6b_oink`、`qwen3_0p6b_woof` 三个 LoRA，并用
hot-cold workload 触发 adapter 切换。

方法学边界：

- 5090 上三个 LoRA 的 `adapter_config.json` 指向同一配置 blob，rank/target
  兼容，可以同时加载。
- Jetson 端当前只有 meow 的 layer0 qkv runtime export；因此这轮用于验证
  multi-LoRA serving/scheduler 对 TPOT 的影响，不用于证明三个 adapter 的语义质量。
- 配置仍沿用当前最佳 TPOT 组合：`N=8`、async refresh、row bucket=128、
  `VLLM_EDGE_LORA_PREWARM_PORT=9214`、skip-wait。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | p95 e2e | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| animals3 cold seed | 12 / 2 / 4 | 263.53 ms | 720.49 ms | 18.54 ms | 84.01 ms | 155.52 ms | 999.67 ms | 0.583 |
| animals3 warmed hot-cold | 96 / 4 / 64 | 25.34 ms | 31.36 ms | 3.71 ms | 4.29 ms | 4.39 ms | 300.43 ms | 1.0 |

对照 single-adapter 长输出：

| run | mean TPOT | p95 TPOT | p99 TPOT | p95 TTFT |
|---|---:|---:|---:|---:|
| single adapter long-output warmed | 3.92 ms | 4.77 ms | 5.17 ms | 41.45 ms |
| animals3 warmed hot-cold | 3.71 ms | 4.29 ms | 4.39 ms | 31.36 ms |

trace 证据：

- provider trace 共 88 条；
- `stale_residual_reused=true` 为 80 条，非 reuse 为 8 条；
- 非零 provider roundtrip 只有 8 次；
- `async_refresh_background=true` 为 5 次，且这些后台 refresh 使用
  `provider_prewarm_port=9214`；
- warmed 主实验 completed=96、failed=0、SLO=1.0。

当前结论：

- 在旧实现的多 adapter hot-cold serving 压力下，warmed 长输出 TPOT 没有退化，
  反而略优于 single-adapter 长输出 run。
- 当前 TPOT 主线可以收敛到：`bucket cache + stale residual N=8 +
  scheduler prewarm + prewarm-only port + skip-wait` 能把 warmed TPOT 稳定在
  p95 约 4-5 ms。
- 剩余 TPOT 风险不在 warmed foreground provider path，而在更完整的多模块/full
  adapter export、以及 cold 阶段 prewarm 与 foreground 抢 Jetson 计算。
- 后续代码审查发现旧 provider cache key 未区分 adapter identity，因此本轮
  animals3 结果只能作为 scheduler 压力测试，不能作为 adapter-correct
  multi-LoRA 性能结论。

下一步：

1. 补齐 oink/woof 各自的 Jetson qkv export，再做多 adapter 质量和性能同轮验证。
2. 做 prewarm admission / low-priority prewarm，优先解决 cold TTFT 和 cold 短输出
   tail。
3. 如果继续优化 TPOT 实现层，目标转向多模块 resident/fused worker，而不是普通
   frame coalescing。

### 17.23 Adapter-aware cache guard

目标：

修正 17.22 暴露出的一个方法学风险：provider 的 stale/bucket cache key 只包含
shape/device/dtype。如果多个 adapter 共用同一个 edge provider 实例，旧实现可能把
adapter A 的 delta 复用到 adapter B 上，使 TPOT 结果看起来很好，但语义上不正确。

修正：

- scheduler 构造 edge metadata 时，若 request 带 `lora_request`，写入：
  - `edge_lora_adapter_identity = request.lora_request.lora_name`
  - `edge_lora_adapter_int_id = request.lora_request.lora_int_id`
- provider 从当前 layer 匹配的 metadata 中提取 adapter identity。
- exact/bucket cache key 从 `(shape, device, dtype)` 改成
  `(adapter_identity, shape, device, dtype)`。
- 如果同一 provider hook 中同一 layer 同时匹配到多个 adapter identity，直接抛错：
  当前单 provider/cache path 不能安全服务混合 adapter batch，需要按 adapter 分组或
  实现 adapter-routed edge provider。

验证：

- 5090 上 `py_compile` 通过：
  - `vllm/lora/edge_lora_provider.py`
  - `vllm/lora/edge_lora_metadata.py`
  - `vllm/v1/core/sched/scheduler.py`
  - `multiLora/experiments/edge_lora_provider_resolver_verify.py`
- 5090 上 `edge_lora_provider_resolver_verify.py` 通过，新增 checks：
  - `adapter_identity_in_cache_key=true`
  - `mixed_adapter_identities_rejected=true`
  - `single_adapter_identity_resolved=true`
- 直接 materialize metadata 验证通过：
  - `edge_lora_adapter_identity=adapter_a`
  - `edge_lora_adapter_int_id=11`
  - `layer_names=['model.layers.0.self_attn.qkv_proj']`

当前结论：

- TPOT 优化不能继续依赖旧 animals3 结果作为多 adapter 正确性证明。
- adapter-aware cache guard 让后续实验更严格：如果 batch 混了多个 adapter，
  需要 scheduler 按 adapter 分组，或实现 adapter-routed provider/cache。
- 单 adapter TPOT 结论仍成立；多 adapter TPOT 需要在新 guard 下复跑。

下一步：

1. 先复跑 single-adapter warmed long-output，确认 adapter-aware key 不影响当前最佳
   TPOT 路径。
2. 再实现或配置 adapter 分组 / adapter-routed provider，复跑 animals3。
3. 补齐 oink/woof edge export 后，做 multi adapter 性能 + 质量同轮验证。

### 17.24 Adapter-aware single-adapter TPOT 复跑

目标：

验证 17.23 的 adapter-aware cache key 不会损伤当前最佳 single-adapter warmed
TPOT 路径。这里继续使用 Qwen3-0.6B + Meow LoRA，OpenAI server 只预加载
`qwen3_0p6b_meow`，请求使用 `--model-field adapter_name`，确保 scheduler 能看到
真实 LoRA request 并写入 `edge_lora_adapter_identity`。

配置：

- `VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N=8`
- `VLLM_EDGE_LORA_ASYNC_REFRESH=1`
- `VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE=128`
- `VLLM_EDGE_LORA_PREWARM_PORT=9214`
- Jetson 9210 为 foreground qkv worker，9214 为 prewarm/refresh worker。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | p95 e2e | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| adapter-aware single cold seed | 8 / 2 / 4 | 762.37 ms | 1937.46 ms | 9.73 ms | 17.00 ms | 18.42 ms | 1985.28 ms | 0.375 |
| adapter-aware single warmed | 64 / 4 / 64 | 24.36 ms | 36.64 ms | 3.57 ms | 4.17 ms | 4.37 ms | 293.30 ms | 1.0 |

对照 17.21 single-adapter long-output：

| run | mean TPOT | p95 TPOT | p99 TPOT | p95 TTFT |
|---|---:|---:|---:|---:|
| old single-adapter long-output warmed | 3.92 ms | 4.77 ms | 5.17 ms | 41.45 ms |
| adapter-aware single warmed | 3.57 ms | 4.17 ms | 4.37 ms | 36.64 ms |

trace 证据：

- provider trace 共 57 条；
- `adapter_identity=qwen3_0p6b_meow` 出现在所有 trace 中；
- cache key 样例：
  `['qwen3_0p6b_meow', [128, 4096], 'cuda:0', 'torch.bfloat16']`；
- exact key 样例：
  `['qwen3_0p6b_meow', [24, 4096], 'cuda:0', 'torch.bfloat16']`；
- 57 条 trace 中 51 条 `stale_residual_reused=true`；
- 非零 provider roundtrip 6 次；
- 3 次后台 refresh 使用 `provider_prewarm_port=9214`。

当前结论：

- adapter-aware cache guard 不会损伤 single-adapter warmed TPOT。
- 当前最可信的 single-adapter warmed TPOT 为 mean 3.57 ms、p95 4.17 ms、
  p99 4.37 ms。
- cold TTFT 仍然很差，说明 cold admission / low-priority prewarm 仍是后续必须
  处理的问题。

下一步：

1. 保留 adapter-aware cache key。
2. 做 adapter 分组或 adapter-routed provider，让多 adapter 在正确隔离 cache 的
   前提下复跑。
3. 补齐 oink/woof 的 edge qkv export 后，再做 adapter-correct 的 multi-adapter
   性能 + 质量实验。

### 17.25 Naive adapter grouping 复跑 multi-adapter

目标：

在 17.23 的 adapter-aware guard 下，让 multi-adapter 实验至少能 adapter-correct 地
跑通。当前 provider/cache path 不能在同一 layer hook 中混合多个 adapter identity，
因此先实现一个保守 scheduler guard：同一个 scheduling step 只调度同一个 edge-LoRA
adapter identity，也不把 edge-LoRA 请求和 plain 请求混在同一步。

实现：

- scheduler 中新增 `_edge_lora_adapter_identity_for_request()`。
- scheduler 中新增 `_edge_lora_step_can_schedule()`。
- RUNNING decode 和 WAITING admission 两处都检查当前 step 已选择的
  edge adapter identity。
- 如果本 step 已经有 `adapter_a`，则跳过 `adapter_b` 和 plain request。
- 如果本 step 已经有 plain work，则跳过 edge-LoRA request。

验证：

- 本地 `py_compile` 通过：`scheduler.py`、`test_scheduler.py`。
- 5090 `py_compile` 通过：`scheduler.py`、`edge_lora_provider.py`、
  `test_scheduler.py`。
- 远端 targeted pytest 和 test-utils smoke 因 vLLM test import/collection
  长时间无输出被中断；最终以真实 serving smoke 验证功能。
- 真实 serving smoke `grouped animals3 smoke r3/18/t8` completed=18、failed=0，
  没有再触发 mixed adapter identity error。

结果：

| run | requests/rate/tokens | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | p95 e2e | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| grouped animals3 smoke | 18 / 3 / 8 | 3274.52 ms | 6536.65 ms | 84.37 ms | 335.77 ms | 464.60 ms | 6578.47 ms | 0.0 |
| grouped animals3 warmed | 96 / 4 / 64 | 4384.51 ms | 10954.32 ms | 9.09 ms | 25.31 ms | 83.98 ms | 11395.70 ms | 0.302 |

trace 证据：

- provider trace 共 45 条；
- adapter identity 分布：
  - meow: 31
  - oink: 9
  - woof: 5
- `stale_residual_reused=true` 为 31 条；
- 非零 provider roundtrip 14 条；
- p95/p99 TPOT 和 TTFT 退化来自：
  - 每个 adapter identity 独立 cache/bucket seed；
  - naive grouping 降低跨 adapter batch 混合度；
  - cold/admission 阶段多个 adapter 轮流抢 Jetson compute。

当前结论：

- naive adapter grouping 是正确性护栏，但不是性能方案。
- adapter-correct multi-adapter 能跑通，说明 17.23 的 mixed identity guard 不再是
  阻塞点。
- 但是 TPOT 从 single-adapter adapter-aware 的 p95 4.17 ms 退化到 grouped
  animals3 的 p95 25.31 ms，说明简单串行化 adapter 会损伤最终目标。

下一步：

1. 不把 naive adapter grouping 当最终 TPOT 优化，只作为 correctness fallback。
2. 下一步应做 adapter-routed provider/cache：同一 serving step 允许多个 adapter
   混合，但 provider 按 adapter identity 分别维护 cache 和远端 worker。
3. 对 hot adapter 可保持 batch 混合，对 cold adapter 做 admission/prewarm，避免
   多 adapter cold seed 抢 Jetson。
4. 补齐 oink/woof edge qkv export 后，再做 adapter-correct 的 multi-adapter
   性能 + 质量同轮实验。

### 17.26 Adapter-routed provider/cache

目标：

替代 17.25 的 naive adapter grouping。新的目标是同一 scheduling step 仍允许
多 adapter 混合 batch，但在 edge provider 内按 token row 的 adapter identity
拆分 cache/RPC，避免不同 LoRA delta 串用。

实现：

- `LoRAMapping` 新增：
  - `edge_lora_lora_id_to_adapter_identity`
  - `edge_lora_token_adapter_identities`
- V1/V2 LoRA 输入链路都会生成每个 token row 的 adapter identity。
- edge-owned 模式没有云侧 `LoRARequest` 时，benchmark 会把当前请求的
  `edge_lora_adapter_identity` 注入 `edge_lora_scheduler_policy`。
- Punica wrapper 保存 `edge_lora_token_adapter_identities`。
- LoRA hook 调 provider 时传入 token-row adapter identity。
- `EdgeLoRAResidualProvider` 支持 mixed rows：
  - 单 adapter 无 plain padding 时仍走原 fast path；
  - 多 adapter 或 CUDA graph padding rows 时，按 adapter 分组请求；
  - padding/plain rows 不加 remote residual；
  - cache key 仍包含 adapter identity。
- scheduler 的 adapter grouping 改为 fallback：
  - 默认允许多 adapter 混合；
  - 只有 `VLLM_EDGE_LORA_GROUP_BY_ADAPTER=1` 时恢复 naive grouping。

验证：

- 本地 `py_compile` 通过相关文件。
- 5090 上 `py_compile` 通过。
- 5090 targeted pytest：
  - `tests/lora/test_layers.py -k edge_lora_provider_routes_mixed_adapter_rows`
    通过；
  - `tests/v1/worker/test_gpu_model_runner.py -k
    'v2_lora_state_forwards_edge_lora_execution_metadata or
    set_active_loras_forwards_edge_lora_execution_metadata'` 通过。
- 远端 scheduler 行为脚本验证：
  - 默认模式：两个不同 edge adapter 同一步都被调度；
  - `VLLM_EDGE_LORA_GROUP_BY_ADAPTER=1`：只调度第一个 adapter，恢复 fallback。

真实 serving 结果：

| run | requests/rate/tokens | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| routed animals3 smoke | 18 / 3 / 8 | 18/18 | 258.18 ms | 575.89 ms | 5.43 ms | 6.65 ms | 6.97 ms | 4.40 req/s |
| routed animals3 mix | 36 / 12 / 24 | 36/36 | 13201.65 ms | 14518.50 ms | 20.86 ms | 8.14 ms | 310.99 ms | 2.43 req/s |

trace 结论：

- `routed animals3 smoke` 中 provider path 生效，但每个 routed hook 基本只有
  一个 adapter，属于轻并发 smoke。
- `routed animals3 mix` 中首次出现真正 3-adapter route：
  - `route_counts={3: 2, 1: 1}`
  - route identities 覆盖 meow/oink/woof
  - 非零 provider roundtrip 共 10 次
  - 最大 provider roundtrip 10700.96 ms
  - provider roundtrip 总和 28705.64 ms
- 说明 adapter-routed 修正了正确性和 batch admission，但当前实现对多个 adapter
  仍在 provider 内串行发 RPC；高并发时，一个 decode/prefill step 会被多个
  adapter 的远端等待拖垮。

当前结论：

- naive grouping 的问题是“调度层串行化 adapter”。
- adapter-routed 的当前问题是“provider 层串行化 adapter RPC”。
- 正确方向已经从 scheduler grouping 收敛到 provider/scheduler overlap：
  下一步应做 multi-adapter routed RPC 并行、per-adapter connection/worker、
  或 admission 阶段提前完成 hot adapter bucket prewarm。

### 17.27 Adapter-routed bucket cache 修复

17.26 后继续做两个实验：

1. route parallelism 直接并发打同一个 Jetson worker。
2. adapter->port map，把 meow/oink/woof 分别路由到 9210/9212/9213。

结果：

- 同 worker 并发会触发 socket timeout / EngineDead，说明不能默认并发打同一个
  provider worker。
- adapter->port map 确认生效，但 pre-fix warmed 仍然很差：
  mean TPOT 61.71 ms、p95 TPOT 378.71 ms、p99 TPOT 459.85 ms。
- trace 显示仍有 `shape_device_dtype_mismatch`，说明问题不是端口路由，而是
  scheduler prewarm 场景下 foreground request 绕过了 row bucket，只写入 exact
  shape cache，后续 row 数变化时不能稳定复用。

修正：

- `VLLM_EDGE_LORA_ROUTE_PARALLELISM` 默认值从 `4` 改成 `1`；需要并行 route
  时必须显式设置。
- scheduler prewarm 请求存在时，foreground request 仍按 row bucket 请求和缓存。
- 新增单测
  `test_edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm`。

验证：

- 本地 `py_compile` 通过：
  `vllm/lora/edge_lora_provider.py`、`tests/lora/test_layers.py`。
- 5090 targeted pytest 通过：4 passed。

真实 serving 结果：

| run | requests/rate/tokens | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pre-fix routed portmap warmed | 36 / 12 / 24 | 36/36 | 9105.60 ms | 11065.29 ms | 61.71 ms | 378.71 ms | 459.85 ms | 0.0 |
| bucketfix cold | 36 / 12 / 24 | 36/36 | 14411.93 ms | 15461.45 ms | 8.09 ms | 8.27 ms | 8.34 ms | 0.0 |
| bucketfix warmed | 36 / 12 / 24 | 36/36 | 33.48 ms | 48.86 ms | 4.22 ms | 5.34 ms | 5.53 ms | 1.0 |

trace 结论：

- bucketfix cold 仍有 5 次非零 provider RTT，因此 TTFT 高。
- bucketfix warmed 有 65 条 trace、44 条 top-level reuse、40 条 nested reuse，
  非零 provider RTT 为 0。

当前结论：

- adapter-routed + row bucket cache 修复后，mixed-adapter 稳定态 TPOT 已经压到
  single-adapter warmed 同一量级。
- 当前最主要的剩余问题不再是 warmed TPOT，而是 cold/admission 阶段为多个
  adapter 建 bucket cache 导致的 TTFT。
- 详细记录见 `adapter_routed_bucketfix_tpot_20260701.md`。

### 17.28 Cold/admission TTFT stale-first

17.27 后，瓶颈从 warmed TPOT 转到 cold/admission TTFT。问题是多个 adapter
第一次建立 128-row bucket cache 时，在线请求会同步等待真实 Jetson provider
roundtrip。

关键判断：

- 这里的 bucket cache 缓存的是给定 activation 的 LoRA residual，不是纯 adapter
  权重；
- 因此没有真实 `x` 之前不能严格预计算；
- 如果要降低 cold TTFT，当前可验证的上限方案是 cold miss 时先返回 zero/stale
  residual，并在后台补 bucket seed。

实现：

- 新增显式实验开关 `VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST=1`；
- cold miss + scheduler prewarm + async refresh 时，在线路径返回 zero residual；
- trace 记录 `cold_miss_stale_first=true` 和
  `cold_miss_stale_first_zero_residual=true`；
- async refresh 从全局单槽改为 per-adapter slot；
- cold-miss stale-first 的后台 seed 走 adapter-specific port，配合
  adapter->port map 并行启动多个 adapter 的 bucket seed。

验证：

- 本地 `py_compile` 通过；
- 5090 targeted pytest 通过：4 passed。

真实 serving 结果：

| run | requests/rate/tokens | completed | mean TTFT | p95 TTFT | p99 TTFT | mean TPOT | p95 TPOT | SLO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline cold | 36 / 12 / 24 | 36/36 | 13974.93 ms | 15027.65 ms | 15081.70 ms | 7.21 ms | 7.38 ms | 0.0 |
| stale-first cold | 36 / 12 / 24 | 36/36 | 33.20 ms | 76.83 ms | 131.77 ms | 3.23 ms | 4.06 ms | 1.0 |
| stale-first per-adapter cold | 36 / 12 / 24 | 36/36 | 47.52 ms | 112.60 ms | 167.34 ms | 5.07 ms | 5.89 ms | 1.0 |
| stale-first per-adapter warmed | 36 / 12 / 24 | 36/36 | 33.68 ms | 43.31 ms | 46.40 ms | 4.78 ms | 5.41 ms | 1.0 |
| bounded wait 5 ms | 36 / 12 / 24 | 36/36 | 39.39 ms | 87.50 ms | 142.00 ms | 3.64 ms | 5.13 ms | 1.0 |
| bounded wait 50 ms | 36 / 12 / 24 | 36/36 | 116.21 ms | 202.07 ms | 208.29 ms | 9.03 ms | 17.54 ms | 0.917 |

trace 结论：

- baseline cold 有 5 次非零 provider RTT，总和 51179.68 ms，最大
  21595.94 ms；
- stale-first cold 在线路径非零 provider RTT 为 0，p95 TTFT 降到 76.83 ms；
- per-adapter async refresh 让 3 个 adapter 都能 started，而不是只有第一个
  adapter started；
- warmed rerun 回到稳定态，p95 TTFT 为 43.31 ms，p95 TPOT 为 5.41 ms。
- bounded wait 5 ms 和 50 ms 都没有 wait hit；5 ms 成本可控，50 ms 明显伤害
  TPOT/SLO。这说明在线 forward 路径等待不是当前环境下的质量修复手段。

当前结论：

- cold/admission TTFT 的主因已被定位并用 stale-first 上限实验验证；
- 但 cold miss 返回 zero residual 是近似策略，不是最终质量结论；
- 下一步必须补 quality check，并把质量风险控制放到 admission pre-seed /
  bounded admission queue，而不是 online forward wait。

详细记录见 `cold_admission_ttft_stalefirst_20260701.md`。

### 17.29 Admission pre-seed serial

17.28 证明了 cold-miss stale-first 可以把在线 TTFT 拉下来，但代价是 cold miss
阶段返回 zero residual，质量上只是 upper bound。于是本轮继续验证更接近最终系统的
admission 方案：正式计时前先按 adapter 建好 128-row bucket cache，再放行
measured 请求。

代码改动：

- `multi_adapter_request_rate_benchmark.py` 新增
  `--prewarm-adapters-before-measure`；
- 新增 `prewarm_summary` / `prewarm_rows`，把 admission 预热成本和 measured
  latency 分开记录；
- prewarm 请求复用真实 OpenAI completion、edge metadata、adapter identity 和
  provider port map；
- 本地和 5090 `.venv/bin/python -m py_compile` 均通过。

实验配置：

- 5090 GPU3，OpenAI server 8016；
- Jetson 9210/9212/9213/9214 qkv workers；
- workload 与 17.28 相同：3 adapters，hot-cold，36 requests，rate=12，
  max-tokens=24；
- prewarm：每个 adapter 1 个请求，`prewarm_concurrency=1`。

结果：

| run | completed | mean TTFT | p95 TTFT | p99 TTFT | mean TPOT | p95 TPOT | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline cold | 36/36 | 13974.93 ms | 15027.65 ms | 15081.70 ms | 7.21 ms | 7.38 ms | 0.0 |
| stale-first per-adapter cold | 36/36 | 47.52 ms | 112.60 ms | 167.34 ms | 5.07 ms | 5.89 ms | 1.0 |
| stale-first per-adapter warmed | 36/36 | 33.68 ms | 43.31 ms | 46.40 ms | 4.78 ms | 5.41 ms | 1.0 |
| admission pre-seed serial | 36/36 | 26.32 ms | 46.05 ms | 55.80 ms | 2.92 ms | 4.43 ms | 1.0 |

prewarm/admission 成本：

- 3 个 prewarm 请求全部成功；
- TTFT 分别约 4413.09 / 5502.95 / 5513.21 ms；
- mean prewarm TTFT 为 5143.08 ms；
- p95 prewarm TTFT 为 5512.18 ms。

trace 证据：

- `openai_edge_8016_coldttft_admission_preseed_trace_20260701.jsonl`
  共 68 行；
- 非零 provider RTT 只出现在前 6 行，即 3 个 prewarm 请求和 routed wrapper；
- 后续 measured 请求没有非零 provider roundtrip，主要走 `reuse`。

读法：

- admission pre-seed 把 cold bucket seed 从用户可见 measured online path 中移走；
- measured p95 TTFT 从 baseline cold 的 15027.65 ms 降到 46.05 ms；
- measured p95 TPOT 为 4.43 ms，比 warmed run 5.41 ms 还略好，说明在线阶段已接近
  warmed/cloud-like 路径；
- 这不是零成本冷启动，而是把每个 cold adapter 约 4.4-5.5 s 的 seed 成本放进
  admission queue。

边界：

- 当前 Jetson 只看到 Meow 的 qkv 导出权重，9212/9213 本轮使用同权重作为
  multi-adapter identity/port-map 性能替身；
- 因此这轮可作为 cold/admission 性能证据，但不能作为 oink/woof 多 adapter
  质量证据；
- 下一步需要导出 oink/woof qkv 权重，并把 pre-seed 做进 scheduler/runtime 的
  admission queue，而不是只停留在 benchmark prewarm。

详细记录见 `cold_admission_ttft_stalefirst_20260701.md`。

### 17.30 Admission pre-seed real3

17.29 的性能结果很好，但仍有一个方法学边界：Jetson 当时只有 Meow 的 layer0
qkv 导出权重，因此 9212/9213 是同权重性能替身。为了让 multi-adapter
admission 结论更扎实，本轮补齐 oink/woof 的真实 qkv 权重并复跑同一实验。

新增动作：

- 5090 上使用 `export_fused_qkv_lora_weights.py` 导出：
  - `qwen3_oink_layer0_runtime`
  - `qwen3_woof_layer0_runtime`
- 两个导出目录均为 `A=[1024,24]`、`B=[4096,24]`、`rank=24`、
  `scaling=2.0`；
- 从 5090 直接 `scp` 到 Jetson；
- Jetson worker 映射：
  - 9210：meow qkv
  - 9212：oink qkv
  - 9213：woof qkv
  - 9214：prewarm qkv

实验配置与 17.29 一致：

- 3 adapters，hot-cold，36 requests，rate=12，max-tokens=24；
- prewarm：每个 adapter 1 个请求，`prewarm_concurrency=1`；
- measured 请求不计入 prewarm 成本。

结果：

| run | completed | mean TTFT | p95 TTFT | p99 TTFT | mean TPOT | p95 TPOT | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|
| admission pre-seed same-weight | 36/36 | 26.32 ms | 46.05 ms | 55.80 ms | 2.92 ms | 4.43 ms | 1.0 |
| admission pre-seed real3 | 36/36 | 30.81 ms | 52.23 ms | 62.73 ms | 3.64 ms | 5.31 ms | 1.0 |

real3 prewarm/admission 成本：

- completed：3/3；
- TTFT：4633.31 / 5182.32 / 5409.03 ms；
- mean prewarm TTFT：5074.89 ms；
- p95 prewarm TTFT：5386.36 ms；
- max prewarm e2e：5424.14 ms。

trace 证据：

- `openai_edge_8016_coldttft_admission_preseed_real3_trace_20260701.jsonl`
  共 69 行；
- 非零 provider RTT 只在前 6 行，即 3 个 prewarm 请求和 routed wrapper；
- 非零 provider ports 为 9210/9212/9213，分别对应 meow/oink/woof；
- 后续 measured 请求没有非零 provider roundtrip，主要走 `reuse`。

读法：

- 真实 meow/oink/woof qkv 权重下，admission pre-seed 仍能把 measured p95
  TTFT 控制在 52.23 ms；
- 相比 baseline cold 的 15027.65 ms，这是两个数量级改善；
- 相比 warmed run 的 43.31 ms，real3 只慢约 8.92 ms；
- 因此“多个真实 adapter 首轮建立 128-row bucket cache”的在线等待问题，
  可以通过 admission/pre-seed 从用户可见路径中移走。

剩余工作：

- 把 benchmark prewarm 推进到 scheduler/runtime admission queue；
- 做 quality check，比较 full residual、stale-first zero residual、
  pre-seed stale bucket 的任务输出差异；
- 分离 admission/prewarm trace 与 measured online trace，避免读表时混淆。

详细记录见 `cold_admission_ttft_stalefirst_20260701.md`。

## 18. 当前最推荐阅读入口

如果只看一份：

- `current_goal_phase_closure_20260630.md`

如果要看证明链：

- `all_cloud_performance_proof_ladder_20260630.md`

如果要看本 step-by-step 过程：

- `step_by_step_experiment_and_code_review_20260630.md`
