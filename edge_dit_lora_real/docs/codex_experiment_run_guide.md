# Codex 实验运行与边侧部署指南

更新时间：2026-08-16（补充单卡单请求 Base/Warm-LoRA/Cold-LoRA 计算与内存管理拆分）。本文只描述
当前仓库中已经真实执行或静态验证过的实现；密码不写入命令、代码或结果。

## 2026-08-16 单卡单请求 Base / Warm / Cold 对照（修正版）

### 旧结果失效原因

`single_req_valid_20260816T105014Z` 结果不再用于结论。该轮次使用
`warmup-runs=0`，而 vLLM-Omni 内部 dummy warmup 的 latent shape 是 512x512，
测量请求是 1024x1024；因此 Warm 的第一个 measured denoise step 承担了
1024 shape 的 lazy initialization/autotune。运行顺序还固定为 Warm→Cold，
Cold 后启动，可能复用驱动/kernel/cache 状态。旧结果中 Warm/Cold 第一 measured
step 分别出现约 1.45–2.30 s 与 1.47–1.49 s，造成 Cold 看起来反常地更快。

旧原始文件保留用于审计，但不能用于“Cold 比 Warm 更快”或 loading latency
结论。

### 目的与配置

该补充实验专门区分两个问题：

1. `Base-only -> Warm-LoRA`：LoRA 已在 GPU slot 中时，残差计算和 routing
   给单请求增加多少延迟；
2. `Warm-LoRA -> Cold-LoRA`：LoRA 已在 CPU cache、但不在 GPU slot 中时，
   请求路径上的 slot swap/memory management 增加多少延迟。

正式环境与参数：Docker `vllm-adapter`、Conda `vllm-env`、GPU2、TP=1、DP=1、
`B=1`、`C=1`、1024x1024、8 denoise steps、每状态 5 个 fresh-engine 独立重复、
每个 engine 先执行 1 个同分辨率 warmup，再执行 1 个 measured request。
Warm/Cold 顺序交替，避免固定顺序偏差。Warm measured 请求 adapter ID 1
（预载 GPU slot），Cold measured 请求 adapter ID 3（CPU resident、GPU
non-resident），Cold 每次均验证到 `1/1` 次真实 swap-in/out。

有效控制器日志与状态：

```text
logs/codex/single_request_shape_warmup_20260816T113053Z.log
results/raw/single_request_shape_warmup_20260816T113054Z_command_status.tsv
```

时间戳 `20260816T104029Z` 的早期尝试使用了会旋转 adapter 的 warmup，可能提前
预热 Cold adapter，属于无效控制，不纳入任何结论。

### 汇总与复现

十五个有效 `result.json` 位于：

```text
results/raw/c_peak/single_req_shape_{base,warm,cold}_20260816T113054Z_rep{0,1,2,3,4}/all_cloud/client_1_batch_1/result.json
```

在正式容器中重新执行严格校验和汇总：

```bash
sg docker -c "docker exec vllm-adapter bash -lc '
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vllm-env
cd /workspace/edge_dit_lora_real
python scripts/build_single_request_lora_summary.py \
  --stamp 20260816T113054Z \
  --run-prefix single_req_shape \
  --replicates 5 \
  --output-stem single_request_shape_warmup_20260816
'"
gnuplot results/summary/single_request_shape_warmup_20260816.gnuplot
```

汇总器强制检查十五个结果均成功、每个 measured trial 恰好完成 1 个请求、实际
batch=1、只使用 GPU2、无 instrumentation error、Warm 无 swap、Cold 有 swap。
它按 `burst_lifecycle.measured_trial.requests[0].runtime_request_id` 从
`dit_events.jsonl` 选择 measured request 的恰好 8 个 CUDA Event denoise step，
不会把同分辨率 warmup 混入测量。

### 结果与限定结论

| State | Mean wall (ms) | Mean CUDA denoise (ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap-in/out |
|---|---:|---:|---:|---:|---:|
| Base-only | 2467.822 | 2124.163 | 343.658 | 21.586 | 0 / 0 |
| Warm-LoRA | 4147.825 | 3791.764 | 356.061 | 21.973 | 0 / 0 |
| GPU-Cold LoRA | 4792.529 | 3783.954 | 1008.576 | 21.973 | 1 / 1 |

- Warm 比 Base 的 wall 增量为 `1680.003 ms (68.08%)`，其中 CUDA denoise
  增量为 `1667.600 ms`。因此这组单请求中，主要成本是 DiT 内 LoRA
  residual/routing 计算，而不是 loading。
- Cold 比 Warm 的平均 wall 增量为 `644.705 ms (15.54%)`，中位数增量为
  `212.778 ms (5.18%)`；五个配对重复全部是 Cold 更慢。
- 去掉 CUDA denoise 后，Cold 的 non-denoise request path 增加 `652.515 ms`；
  独立 swap-in telemetry 平均为 `665.177 ms`，差 `12.663 ms`。因此可以确认
  CPU cache→GPU slot 的 Cold memory-management 成本已计入请求延迟，且导致
  明确的正向延迟惩罚。
- `cache_add` 与初始 GPU preload 在 measured request 之前发生，单独写入 CSV/JSON，
  不得加到 request latency 中。

正式产物：

```text
results/summary/single_request_shape_warmup_20260816.csv
results/summary/single_request_shape_warmup_20260816_replicates.csv
results/summary/single_request_shape_warmup_20260816.json
results/summary/single_request_shape_warmup_20260816.md
results/summary/single_request_shape_warmup_latency_20260816.png
```

## 2026-08-15 修订计划执行状态

本节覆盖旧记录中同口径的结论。正式 Cloud 测量始终在 `vllm-adapter` 容器的
`vllm-env` 中运行；宿主机 Python 仅用于结果自检和文档汇总。

### 最新多 GPU 因果矩阵状态（2026-08-15，覆盖旧的 Exp4/Exp5 完成性表述）

`[IMPLEMENTED / NOT MEASURED]` 已实现并经隔离 manifest 自检的新正式矩阵：

- `scripts/run_exp4_multigpu_placement_matrix.py`：在 `DP4` 与真正的
  `TP2×DP2`（`num_replicas=1, TP=2, engine-DP=2`）下，配对执行
  `All-Cloud` 和 `Offload-Equivalent(memory_only)`。每个 batch-search cell 是
  32-request barrier burst：8 个 Base-only、24 个逻辑 LoRA 请求，Cloud arm
  实际循环激活 10 个内容不同 LoRA，GPU slot=6；`C=1..32` 搜索按相同比例保留
  Base/LoRA 请求组成。`C=1` 仅是单请求控制，显式要求 1 个 LoRA；其他 cell
  要求实际映射全部可行的 working-set LoRA，避免把无法并发激活的请求误标为成功。
- `scripts/run_exp5_multigpu_warm_cold_matrix.py`：每种 `DP4/TP2DP2 ×
  No-LoRA/Warm/Cold/Offload-Equivalent` 状态运行 2 个丢弃重复和 5 个测量重复；
  每个重复均为新 engine，Cold 使用 slot 外的 ID 7/8 并强制要求真实
  `lora_gpu_slot_swap_in/out` telemetry。Offload-Equivalent 仅隔离 Cloud HBM，
  不声称执行远程 LoRA 或测得 Cloud-Edge E2E。
- Exp4 先产生 28 个 batch-search 和 32 个 C-peak screening cells；每个候选为
  2 warmup + 1 次真实测量。每个 placement/topology 选出 `(Bmax, Cpeak)` 后额外运行
  1 个 final cell（2 warmup + 5 measured），故完整矩阵最多 64 个独立 engine starts。
  Exp5 共有 56 个独立 engine starts。两个 runner 都支持 `--resume`：保留已有正常
  失败/OOM 证据，且只补跑没有 `result.json` 的中断单元。

截至 2026-08-15 当前检查，外部 `sglang` 服务占用 GPU0/1/3 约
`3.7/30.9/31.3 GiB`；同时当前账号无 Docker daemon socket 权限。因此没有启动
上述正式矩阵，也没有生成任何新的 `[Measured]` 多 GPU 因果数据。早期 DP4/TP2DP2
512×512、All-Cloud 饱和点只证明该拓扑曾完成内容不同 LoRA/routing/swap，不是
相同 workload 的 placement 对照，不能用来回答“降低 LoRA HBM 是否带来吞吐收益”或
“避免 loading 是否带来延迟收益”。

在拥有 Docker 权限且四张 GPU 均低于 100 MiB 外部占用后，使用以下受控命令；该脚本
只轮询状态，绝不 kill/reset 外部进程：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
./scripts/run_exp4_exp5_when_gpus_free.sh \
  --interval-minutes 30 --max-wait-minutes 120
```

结果将分别保存到：

```text
results/raw/exp4_multigpu_placement/<matrix-id>/matrix_manifest.json
results/raw/exp5_multigpu_warm_cold/<matrix-id>/matrix_manifest.json
results/summary/<exp4-matrix-id>_<exp5-matrix-id>_causal_summary.json
```

完整重跑队列、时长估计、GPU 占用边界和安全重跑判据见
`docs/multigpu_rerun_queue_20260815.md`。当需要同时补齐多 GPU Exp1、Exp4 和 Exp5
时，应使用 `scripts/run_multigpu_replay_when_gpus_free.sh`，而不是并行启动多个
Omni engine。

### 强制 GPU-slot swap

`--require-gpu-slot-swap` 要求一个 trial 有至少两个 LoRA wave，且真实
LoRA manager 产生 `lora_gpu_slot_swap_out` 和
`lora_gpu_slot_swap_in` telemetry。GPU 只有四个 LoRA slot 时，第二个 wave
请求 slot 外的内容不同 adapter，运行时会 LRU 驱逐一个已驻留 adapter 后将新
adapter 载入同一物理 GPU slot。它不是 sleep、模拟传输，也不是把理论延迟写成
Measured。

`scripts/run_real_batch_gate.py` 支持 `--lora-adapter-offset`：`0` 选择预载
IDs `1..4`（warm），`4` 首先选择 IDs `5..8`（cold）。这使 warm/cold 组的选择
可复现，而不依赖随机调度。

### 已完成的真实运行

- **Exp1 历史 smoke**：`N=8/16/24/32`，每点均为四并发、两个 wave、8 个不同
  Derived artifacts、四个实际 slot 和 `4` 次 swap-in/out。它不是正式 30-request
  曲线，结果目录：
  `results/raw/c_peak/exp1_swap_n8_20260814T043029Z/`、
  `results/raw/c_peak/exp1_swap_n16_20260814T043204Z/`、
  `results/raw/c_peak/exp1_swap_n24_20260814T043346Z/`、
  `results/raw/c_peak/exp1_swap_smoke_20260814T025251Z/`。
- **Exp1 正式矩阵**：36 个 30-request burst 单元已合并；30 个 B=1..5
  单元有效，6 个 B=6 单元因 `RPC result router is closed` 未验证。正式原始和
  图表路径见本指南的“Exp1 正式矩阵执行结果”小节。
- **Exp2**：B=5 正式成功结果为
  `results/raw/c_peak/exp2_distinct_swap_b5_retry_20260814T045302Z/`；B=6
  的 DiT telemetry 在
  `results/raw/c_peak/exp2_distinct_swap_b6_20260814T045828Z/`，但输出
  EngineCore 失败，不能将其当作成功或 OOM。
- **Exp3**：单卡 `C_client=8`、configured max batch=`5` 的真实并发点为
  `C_active=5`、`Q_waiting=3`，actual batch 同时出现 `5` 和 `3`；8 个不同
  LoRA artifacts 激活，发生 `4/4` slot swap。结果目录：
  `results/raw/c_peak/exp3_single_gpu_c8_20260814T052343Z/`。
- **Exp5**：warm state proof：
  `results/raw/c_peak/exp5_warm_slots_20260814T051513Z/`；cold swap state
  proof：`results/raw/c_peak/exp5_cold_slot_swap_20260814T051908Z/`。
- **Exp4**：DP4 与 TP2DP2 均已完成支持拓扑的四 GPU 真实测量。DP4 饱和点
  `C=16`、每 replica actual batch=4、throughput=`3.048719 image/s`；TP2DP2
  饱和点 `C=8`、每 replica actual batch=4、throughput=`1.216095 image/s`。
  两者均实际激活 8 个内容不同 Derived LoRA 并验证 swap telemetry。
- **Exp6**：Cloud base-only 1024x1024/8-step CUDA Event 已测量，16 个正式
  denoise step 平均 `266.435 ms`；Cloud 单次 LoRA GEMM CUDA Event 平均
  `0.073171 ms`。修复 PEFT `.default` 权重键解析后，Edge `to_q` GEMM
  CUDA Event 已真实测量：稳定单次 `0.419424 ms`，3 次请求均值
  `0.327840 ms`；profile RPC 为 `66.941 ms`。结果见
  `results/raw/final_real/20260814T074627Z/measurements.json`、
  `results/raw/c_peak/exp6_cloud_base_only_event_20260814T062738Z/`
  和 `results/processed/final_real_measurements.json`。

### Exp1 正式矩阵（30 请求 burst）

此前 `exp1_swap_n8/n16/n24` 和 `exp1_swap_smoke` 是四并发、两 wave 的
routing/swap proof，不是最终 Exp1 曲线。正式 Exp1 必须运行完整矩阵：

```text
Resident N = 0, 2, 8, 16, 24, 31
batch_size = 1, 2, 3, 4, 5, 6
client_concurrency = 30
arrival = burst/barrier
```

The formal run configures `max_gpu_loras=6`, because a `batch_size=6` cell
may schedule six distinct LoRA IDs in one real DiT wave. This is a serving
configuration requirement, not an inferred HBM result. For `N>6`, the
30-request burst must therefore exercise real GPU-slot replacement; `N=2`
may legitimately have zero swaps. Each cell uses `0` request warmups and one
measured burst so warmup traffic cannot pre-populate slots before the recorded
arrival barrier.

每个点都要保存 actual batch、scheduler active/waiting、wave 数、30 个请求的
arrival/completion、makespan、P50/P95/P99、峰值 HBM、active LoRA IDs、slot
mapping、swap-in/out 和失败原因。`N=0` 是 base-only；`N=31` 是 31 个 resident
adapter 类型，但 30 个同时到达请求最多在首个 burst 中激活 30 个 distinct IDs。

Exp1 最终只生成两张六曲线图：

- Peak HBM vs batch size，曲线为 `N=0/2/8/16/24/31`。
- All-Cloud 30-request latency/makespan vs batch size，曲线为
  `N=0/2/8/16/24/31`。

旧四并发 swap proof 继续保留为实现证据，不得替代这 36 个正式矩阵点。
If a point rejects a scheduler wave, crashes a worker, or loses telemetry, the
raw `result.json` remains in the matrix manifest and the corresponding graph
point is left missing. It must not be interpolated or converted into a memory
value or latency value.

### Exp1 正式矩阵执行结果（2026-08-15）

正式矩阵已完成两轮真实运行并合并：首轮
`exp1_formal_burst_seq_20260814T1005Z` 的有效 N 为 `0/2/8`；由于旧 catalog
只有 8 个内容不同条目，N=`16/24/31` 单元在启动前被 fail-closed 拒绝，不能
混入结果。随后使用 31-entry deterministic tensor-content-distinct catalog
完成 `exp1_formal_repair_n16_n31_20260814T1110Z` 的 N=`16/24/31` 全部 18 个
单元。

- 合并矩阵：36 个计划点、36 个 `result.json` 路径存在；30 个点
  `all_measured_success=true`，6 个点为 B=6 未验证。
- 有效范围：每个 N 的 B=`1..5` 均完成 30/30 请求，并保存 actual batch、
  active/waiting、scheduler waves、per-request lifecycle、HBM、mapping 和
  swap telemetry。
- B=6 边界：N=`0/2/8/16/24/31` 均未完成 30 个 client 返回；共同出现
  `RuntimeError: RPC result router is closed`。没有 CUDA OOM telemetry，不能把
  这些点写成 OOM 或绘制成数值。
- 实际 swap：N=2 无 swap；N>=8 的 B=1 有 `24/24` swap-in/out；N=8 的 B=5
  有 `10/10`，N=16/24/31 的 B=5 有 `24/24`。
- 结果结论：B=1 的峰值 HBM 为 N=0=`21.586 GiB`、N=2=`21.973 GiB`、
  N>=8=`22.680 GiB`；N>=8 从 B=1 到 B=5 仅增加约 `0.172 GiB`，但真实
  all-cloud makespan 仍受到 LoRA routing/swap 开销影响。

合并和汇总命令如下。第一条在 Docker root 环境中写入 root-owned raw
manifest；第二条只是宿主机静态结果汇总，不是正式 benchmark。构图脚本使用
项目已有 Pillow，并自动把 `/workspace/edge_dit_lora_real` 结果路径映射回宿主机。

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/merge_exp1_formal_manifests.py \
    results/raw/exp1_formal/exp1_formal_burst_seq_20260814T1005Z/matrix_manifest.json \
    results/raw/exp1_formal/exp1_formal_repair_n16_n31_20260814T1110Z/matrix_manifest.json \
    results/raw/exp1_formal/exp1_formal_burst_complete_20260815/matrix_manifest.json
'
/home/hucc/cyn/vllm/.venv/bin/python scripts/build_exp1_formal_burst_summary.py \
  results/raw/exp1_formal/exp1_formal_burst_complete_20260815/matrix_manifest.json
```

正式输出：

- `results/raw/exp1_formal/exp1_formal_burst_complete_20260815/matrix_manifest.json`
- `results/summary/exp1_formal_burst_complete_20260815_summary.csv`
- `results/summary/exp1_formal_burst_complete_20260815_summary.json`
- `results/summary/exp1_formal_burst_complete_20260815_peak_hbm.png`
- `results/summary/exp1_formal_burst_complete_20260815_all_cloud_latency.png`

两张图均包含 N=`0/2/8/16/24/31` 六条曲线；B=6 失败单元被显式留空，绝不
插值。合并脚本为 `scripts/merge_exp1_formal_manifests.py`，汇总脚本为
`scripts/build_exp1_formal_burst_summary.py`。

Container command (sequential cells on one selected GPU):

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_exp1_formal_matrix.py \
    --matrix-id <matrix_id> --gpu-lora-slots 6 \
    --parallel-cells 1 --devices 0 --execute &&
  python scripts/build_exp1_formal_burst_summary.py \
    results/raw/exp1_formal/<matrix_id>/matrix_manifest.json
'
```

Do not start several standalone `Omni` engines in parallel for this matrix. On
August 14, 2026, four concurrent starts failed worker initialization with an
`EOFError` in `multiproc_executor._launch_workers`; this runtime limitation is
separate from the per-cell one-GPU HBM measurement. DP4/TP2DP2 remain the
proper multi-GPU experiments.

### 多 GPU 修复、执行与复现

旧版多 replica 在首次 `collective_rpc(get_cuda_memory_snapshot)` 超时的根因已经定位：
`StageDiffusionClient._rpc_async()` 发送 `type=rpc`，而
`StageDiffusionProc.run_loop()` 只处理 `type=collective_rpc`，消息被静默忽略。
修复后，TP1 replica 不再要求 all-rank 返回，TP2 仍保留 all-rank collective。

支持拓扑的正式结果：

- DP4 低负载：`1.667610 image/s`，global C=4，每 replica actual batch=1。
- TP2DP2 低负载：`0.810840 image/s`，global C=4，每 replica actual batch=2。
- DP4 饱和：`3.048719 image/s`，global C=16，每 replica actual batch=4。
- TP2DP2 饱和：`1.216095 image/s`，global C=8，每 replica actual batch=4。

饱和结果路径：

```text
results/raw/c_peak/dp4_saturated_retry_20260814T064253Z/all_cloud/client_16_batch_4/result.json
results/raw/c_peak/tp2dp2_saturated_20260814T064824Z/all_cloud/client_8_batch_4/result.json
```

两个结果都要求并通过：`all_measured_success`、所有 replica 完成、actual batch=4、
8 个 distinct weight artifacts、全部请求完成 adapter mapping、真实
`lora_gpu_slot_swap_in/out`。TP4 不执行性能 benchmark，因为 Z-Image 30 heads 不可被
4 整除，属于真实 unsupported boundary。

### 多 GPU 正式 Exp1 矩阵（待 GPU 释放后执行）

已实现 `scripts/run_exp1_multigpu_formal_matrix.py`：对指定拓扑运行与单卡 Exp1
同口径的 N=`0/2/8/16/24/31`、per-replica B=`1..6`、30-request barrier burst，
固定 1024x1024 / 8-step、0 warmup、1 measured。每个结果保存每 GPU peak HBM、
burst makespan/P95、aggregate throughput、active/waiting、actual batch 和 swap。
`scripts/build_exp1_multigpu_formal_summary.py` 为每个拓扑生成六条 N 曲线的
per-GPU HBM、makespan 和 aggregate-throughput PNG；失败点留空，不插值。

2026-08-15 检查时 GPU0/GPU1/GPU2 分别有外部 `sglang` worker 占用约
`13.8/1.7/13.8 GiB`。这些不是本实验进程，禁止为运行实验而杀掉它们。因此 DP4 和
TP2DP2 正式矩阵目前是 `[NOT MEASURED]`，不要把旧 512x512 饱和点画成这套 1024x1024
正式曲线。

TP3DP1 已真实 smoke，但属于 `[Measured: Unsupported]`：模型初始化报
`ffn_hidden_dim=10240` 不能被 `TP=3` 整除。它即使支持也只使用 3 张 GPU，不能与
固定 4-GPU 的 DP4/TP2DP2 直接比较。原计划第三种固定 4-GPU 方式 TP4 同样不支持，
但其根因是 30 attention heads 不能被 4 整除。

在确认 GPU0–3 均无外部 compute process 后，按顺序执行：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_exp1_multigpu_formal_matrix.py \
    --topology DP4 --matrix-id exp1_dp4_formal_YYYYMMDDTHHMMSSZ --execute
'

docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_exp1_multigpu_formal_matrix.py \
    --topology TP2DP2 --matrix-id exp1_tp2dp2_formal_YYYYMMDDTHHMMSSZ --execute
'

/home/hucc/cyn/vllm/.venv/bin/python scripts/build_exp1_multigpu_formal_summary.py \
  results/raw/exp1_multigpu_formal/exp1_dp4_formal_YYYYMMDDTHHMMSSZ/matrix_manifest.json \
  results/raw/exp1_multigpu_formal/exp1_tp2dp2_formal_YYYYMMDDTHHMMSSZ/matrix_manifest.json
```

这些新曲线才可用于回答“降低 LoRA HBM 是否转化为多 GPU 吞吐收益”。还必须为每个
拓扑运行匹配的 `offload_equivalent --offload-execution-mode memory_only` 对照；
没有相同拓扑、相同 N/B/C 的 All-Cloud/Offload 对照，不能从 topology 差异推断
LoRA HBM 移除的因果收益。避免 LoRA loading 的延迟收益则需要同一 topology 的 warm
resident-slot 与 cold swap-in 对照，不能用 All-Cloud 与 TP/DP 差异替代。

## 当前结论

- 已实现并在真实 `vllm-adapter` / `vllm-env` 中验证：scheduler 波次、实际
  batch、DiT tensor signature/bytes、LoRA cache 事件、GPU HBM JSONL 采集。
- 已实现真实多 GPU-slot LoRA 常驻池：`max_gpu_loras`、slot 预加载 RPC、slot
  列表和 HBM 事件。旧版 batch=1 控制实验只使用 slot 0；当前 mixed workload 已在
  同一 scheduler wave 中按 request 映射并实际消费多个 GPU slots。自 2026-08-13
  起，正式 mixed catalog 必须由 deterministic generator 本地物化并通过 manifest
  校验；旧 symlink/clone catalog 会被 `run_real_batch_gate.py` fail-closed 拒绝。
- 真实 HBM 正向变化**没有**转化成更大的稳定单卡 batch，B_max 仍为 5。
  用户要求的支持拓扑验证已作为额外 falsification 完成：DP4 与 TP2DP2 均真实运行，
  并补充到 per-replica batch=4 的饱和点。TP4 因模型结构不支持。Phase gate 只继续
  阻止完整 Cloud-Edge E2E，不再阻止已经完成的多 GPU throughput 测量。
- TCP 直连和 SSH 隧道均已实测。直连 overlay 可连接但吞吐严重退化；在当前网络
  下，SSH 隧道是唯一可以承载大帧的可用数据平面。详细表见
  `docs/cloud_edge_transport_measured_conclusion.md`。
- 新增正式 Docker→Jetson 内网实测并修正命名：ICMP RTT 均值为
  `1.868 ms`，TCP connect 均值为 `3.007 ms`，1 B/64 B/1 KiB 小载荷 framed
  RPC 均值为 `6.727 ms`。真实 `4096x3840` tensor 的约 60 MiB 往返完整 RPC
  为 `5590.633 ms`，该值是 payload-aware full RPC，不能称为固定 `T_comm`。
  结论见
  `docs/cloud_edge_internal_ip_measured_latency_20260812.md`。

## 已实现的运行时采集

Cloud 正式运行时，环境变量 `VLLM_OMNI_EXPERIMENT_TELEMETRY_DIR` 指向每次
run 的 `telemetry/` 目录。事件来自真实 Z-Image/vLLM-Omni 路径：

- `scheduler_events.jsonl`：`active_requests`、`waiting_requests`、实际调度
  request ID、configured max。
- `dit_events.jsonl`：`actual_batch_size`、真实 latent/noise signature、shape、
  bytes、dtype、allocator/free HBM。例如 1024x1024 测量到的 latent signature
  是 `dit_input_latents|torch.float32|Bx16x128x128`；`B` 来自运行时而不是写死。
- `lora_events.jsonl`：cache add/hit/deactivate、真实 adapter ID、GPU slot
  preload、同波次 request→slot mapping、真实 residual matmul 消费 slot、每个事件的 HBM snapshot。
  自本次代码变更起，`lora_batch_slot_applied` 还会记录真实 `x_flat` / output tensor 的
  runtime-derived shape、dtype、bytes 和 signature；不复制 tensor 数据。
- `result.json`：同时保存 `after_resident_pool_hbm`、reset 后 measured peak、
  `mixed_lora_verified_wave_count` 和独立 weight artifact 数量。

实现位置：

```text
../vllm-omni/vllm_omni/diffusion/experiment_telemetry.py
../vllm-omni/vllm_omni/diffusion/sched/base_scheduler.py
../vllm-omni/vllm_omni/diffusion/worker/diffusion_model_runner.py
../vllm-omni/vllm_omni/diffusion/worker/diffusion_worker.py
../vllm-omni/vllm_omni/diffusion/lora/manager.py
../vllm-omni/vllm_omni/diffusion/models/z_image/pipeline_z_image.py
../vllm-omni/vllm_omni/diffusion/lora/layers/base_linear.py
```

`pipeline_z_image.py` 还修复了真实 batch>1 暴露的两个实现问题：请求 embedding
只取第一条，以及多个 request 共享一个 diffusers scheduler。`omni.py` 现支持
per-request sampling params；mixed scheduler 会把不同 LoRA 放入同一 wave，worker
建立 request→GPU-slot mapping，LoRA layer 按 batch 行实际消费对应 slot。

## 历史运行时覆盖审计

`analysis/analyze_runtime_coverage.py` 对 `results/raw` 下已有真实 `result.json` 和
telemetry JSONL 进行了只读汇总，结果在
`results/summary/runtime_coverage_20260813.json`。这是 `[Measured]` 的历史遥测分析，
不是本次新启动的 Cloud/Edge 性能运行。

- 共纳入 `58` 份结果：`47` 成功、`11` 失败；历史结果的 request resolution 全部为
  `1024x1024`，其他分辨率仍为 `[NOT MEASURED]`。
- 实际 DiT batch/scheduler active-request 事件分别覆盖 `B=1/2/3/4/5/6/8`，计数为
  `189/116/112/115/194/27/1`；这些是运行时事件，不是配置 batch 候选值。
- 已观察到 `15` 个 DiT latent/noise tensor signatures。它们描述 DiT 输入/输出，不能
  代替逐 LoRA 线性层的 activation signature。
- 历史 bounded remote telemetry 仅观察到一个 Edge activation signature
  `lora_activation_input|torch.bfloat16|4096x3840`（2 次）和一个 module
  `transformer.noise_refiner.0.attention.to_out.0`。这不构成 136 个 runtime LoRA
  module 的 Edge benchmark matrix。
- 旧的 all-cloud `lora_batch_slot_applied` 事件尚未包含 activation metadata，因此其
  per-module activation signature 为 `[NOT MEASURED]`。本次已在
  `base_linear.py` 实现该 metadata；只有后续 Docker 正式运行真正产出新 telemetry 后，
  才能将对应签名标记为 `[Measured]`。
- `C_peak` 单卡 adaptive matrix 仍为 `[PARTIAL MEASURED]`，但 multi-GPU
  throughput 已成功：DP4 global C=16 与 TP2DP2 global C=8 均达到 per-replica
  actual batch=4。Docker daemon、GPU 资源和 multi-replica control RPC 均已验证可用。

## 新 deterministic catalog 的正式 Cloud 验证

2026-08-13 在正式 Docker `vllm-env`、GPU3 上完成了一个真实的 single-GPU
control run：4 个 tensor-content-distinct Synthetic/Derived LoRA、actual batch=4、
4 个并发请求、1 个 DiT forward。结果为 `[Measured]`，不是预期数据：

- `all_measured_success=true`，actual batch 达到 `4`。
- 请求实际使用 adapter IDs `[1,2,3,4]`，对应 4 个不同的
  `adapter_model.safetensors` artifact，GPU slots `[0,1,2,3]`。
- `lora_batch_slot_applied` 事件在真实 residual matmul 中消费 slots `[0,1,2,3]`；
  该波次有 `136` 个 runtime LoRA layer apply events。
- 实际激活 tensor 由 forward 遥测采集，示例 signature 为
  `lora_activation_input|torch.bfloat16|16384x3840`，不是写死的 feature shape。
- 结果文件：
  `results/raw/c_peak/single_gpu_distinct_lora_concurrent_20260813T130237Z/all_cloud/client_4_batch_4/result.json`。

这证明新 catalog 已经在真实 Cloud forward 中被不同请求实际激活；它仍然不是多 GPU
结果。

## 四 GPU 执行状态

### DP4 饱和复现

```bash
sudo docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_real_batch_gate.py \
    --mode all_cloud --topology-name DP4_saturated \
    --num-replicas 4 --tensor-parallel-size 1 --devices 0,1,2,3 \
    --batch-size 16 --client-concurrency 16 --configured-max-batch-size 4 \
    --resident-lora-count 8 --resident-gpu-lora-count 4 \
    --mixed-lora-batch --mixed-lora-working-set 4 --lora-wave-count 2 \
    --require-gpu-slot-swap \
    --mixed-lora-catalog adapters/derived/edge_replay_cloud_catalog \
    --height 512 --width 512 --num-inference-steps 8 \
    --warmup-runs 1 --measured-runs 3
'
```

### TP2DP2 饱和复现

把 topology/并发参数替换为：

```text
--topology-name TP2DP2_saturated
--num-replicas 2 --tensor-parallel-size 2 --devices 0,1,2,3
--batch-size 8 --client-concurrency 8 --configured-max-batch-size 4
```

其余 LoRA、resolution、step 和 repeat 参数与 DP4 相同。不要用 global C=4 的结果
声称饱和吞吐：该设置下 DP4 每 replica 只有 batch 1，TP2DP2 每 replica 只有 batch 2。
饱和比较必须读取 `actual_batch_reached_configured_max=true` 和 actual batch 4。

## 两端本地合成多 LoRA（不传输权重）

`adapters/catalog/zimage_distill_patch/model.safetensors` 是唯一的本地源 LoRA。不能
从一个 checkpoint 变出独立训练来源的 checkpoint；本实现生成的是**可复现的
Synthetic/Derived** LoRA：保留真实 A/B tensor 的结构与大小，并对每个派生条目的
LoRA-B 行应用由固定 seed/key/variant 计算出的确定性符号扰动。因此每个条目有不同
的真实 `adapter_model.safetensors` 内容，能触发不同 LoRA residual；但不能写成多份
独立训练 LoRA。

生成时不使用网络，也不通过 SCP/rsync 传输约 `2.5 GiB` 的派生权重。Cloud 和 Edge
各自在**本地已有的** `zimage_distill_patch` 源目录上运行同一命令。脚本和 manifest
只有少量文本；如果 Edge 代码版本没有这两个脚本，应通过你现有的 Git/代码发布方式
更新 `scripts/generate_deterministic_lora_catalog.py` 与
`scripts/verify_lora_catalog_manifest.py`，不要同步 `adapters/derived`。

Cloud（正式环境内）执行：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/generate_deterministic_lora_catalog.py \
    --source-dir adapters/catalog/zimage_distill_patch \
    --output-root adapters/derived/edge_replay_cloud_catalog \
    --root-seed 20260813 --overwrite &&
  python scripts/verify_lora_catalog_manifest.py \
    adapters/derived/edge_replay_cloud_catalog
'
```

Edge（Jetson 本地）执行：

```bash
cd /mnt/ssd/cyn/vllm
source .venv-vllm-jetson/bin/activate
cd edge_dit_lora_real
python scripts/generate_deterministic_lora_catalog.py \
  --source-dir adapters/catalog/zimage_distill_patch \
  --output-root adapters/derived/edge_replay_cloud_catalog \
  --root-seed 20260813 --overwrite
python scripts/verify_lora_catalog_manifest.py \
  adapters/derived/edge_replay_cloud_catalog
```

两端验证的比较对象是小型 `catalog_manifest.json`，不是权重。两端的
`entry_count=8`、`generator=deterministic_standard_lora_signflip_v1`、`root_seed=20260813`
以及 8 个 `tensor_content_sha256` 必须完全相同。Cloud 本机已完成第二次独立生成比对，
结果在 `results/summary/deterministic_lora_catalog_cloud_20260813.json` 和
`results/summary/deterministic_lora_catalog_repro_20260813.json`。若需要机器间自动比对，
只取回 Edge 的 `catalog_manifest.json`（约 KB 级文本）后运行：

```bash
python scripts/verify_lora_catalog_manifest.py \
  adapters/derived/edge_replay_cloud_catalog \
  --compare-manifest /path/to/edge/catalog_manifest.json
```

在 Edge catalog 更新后，若 worker 实际加载这个 catalog，先重启 worker；如重启失败，
保留错误日志并跳过 Edge runtime，不阻塞 Cloud catalog/HBM 重跑。

## 边侧需要复制的文件

将以下目录和脚本复制到 Edge 的
`/mnt/ssd/cyn/vllm/edge_dit_lora_real`。不要复制 Cloud 模型权重，也不要复制
`../vllm-omni` 整个仓库。

```text
scripts/edge_runtime/edge_dit_lora_worker.py
scripts/edge_runtime/dit_lora_common.py
scripts/edge_runtime/edge_dit_lora_wire.py
scripts/edge_runtime/edge_dit_lora_provider.py
scripts/start_edge_dit_lora_worker.sh
scripts/start_edge_lora_profile_worker.sh
```

不要用 SCP/rsync 同步 `adapters/derived/edge_replay_cloud_catalog` 或模型权重。若需
更新 Edge worker 代码，以下仅同步小型脚本；再在 Edge 按上一节本地合成 catalog：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
rsync -av -e 'ssh -p 80' \
  scripts/edge_runtime scripts/start_edge_dit_lora_worker.sh \
  scripts/start_edge_lora_profile_worker.sh \
  test@10.204.109.116:/mnt/ssd/cyn/vllm/edge_dit_lora_real/
```

部署后，Edge 端必须有与 Cloud 相同的 adapter catalog 名称；worker 会用 catalog
目录名作为 `adapter_id`。`edge_dit_lora_worker.py` 是串行 worker，当前并不提供
多请求并行 GEMM；这是已知后续完善项。

## Edge 启动

在 Edge 上执行：

```bash
cd /mnt/ssd/cyn/vllm/edge_dit_lora_real
pkill -f '[e]dge_dit_lora_worker.py' || true
./scripts/start_edge_dit_lora_worker.sh
```

该脚本遵循环境约束：先进入 `/mnt/ssd/cyn/vllm`，再 source
`.venv-vllm-jetson/bin/activate`，默认监听 `0.0.0.0:9262`。启动日志中应出现
`"event": "ready"`。可用下列命令检查监听：

```bash
ss -ltnp | rg ':9262'
```

## 方案 A：TCP 直连

直连 worker 的已测 endpoint 是 overlay 地址 `100.119.106.3:9262`；这不是 SSH
管理地址。Cloud 容器内使用：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/measure_edge_transport.py \
    --host 100.119.106.3 --port 9262 \
    --payload-bytes 1048576 --warmup-runs 1 --measured-runs 1 \
    --timeout-s 120 --transport-label direct_tcp_recheck
'
```

这条路径目前只应作为诊断/修复 overlay 的候选方案。真实测量中，1 MiB payload
send 为 5111.900 ms，4 MiB 为 33294.526 ms，16 MiB timeout；不能用于真实
## 方案 B：SSH 隧道（当前可用）

`10.204.109.116:80` 是可用的**内部 SSH 管理 endpoint**。它并不是 worker 的
裸 TCP 端口。隧道通过该地址建立，然后 Cloud Docker 访问 host gateway：

用户声明的 Cloud endpoint 为 `xuliangliang@10.195.42.78:2227`，Edge endpoint
为 `jetson@10.204.109.116:80`。实际验证中 Edge SSH session 看到的 client address
是 `10.195.42.78`，所以链路确实走该内网源地址；但 `jetson` 账号不可用/不可验证，
当前实际可登录账号为 `test`。不要继续猜测或在日志中保存凭据。

Cloud host 的独立终端：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
LOCAL_BIND_HOST=0.0.0.0 LOCAL_FORWARD_PORT=19262 \
  ./scripts/start_cloud_edge_full_rpc_tunnel.sh
```

脚本默认使用 `test@10.204.109.116 -p 80`，并将 Cloud host 的 `19262` 转发到
Edge `127.0.0.1:9262`。Docker 内访问 endpoint 是 `172.17.0.1:19262`：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/measure_edge_transport.py \
    --host 172.17.0.1 --port 19262 \
    --payload-bytes 4194304 --warmup-runs 1 --measured-runs 1 \
    --timeout-s 120 --transport-label ssh_tunnel_recheck
'
```

安全说明：`LOCAL_BIND_HOST=0.0.0.0` 使 Docker 能通过 host gateway 访问。若 host
不需要容器访问，可改为 `127.0.0.1`；不要把 `19262` 暴露到不受控网络。

### 为什么此时选择 SSH 隧道

SSH 并不会天然提高链路带宽；它增加加密与转发开销。当前结论仅是**本环境实测**：
overlay TCP 的数据面退化到约 1 Mbps，而通过内部 SSH endpoint 的隧道在 1/4 MiB
帧上完成得多得多。原因应当归因于两条实际路由/overlay 数据面不同，不能归因于
“SSH 比 TCP 快”。直接 TCP 在修复 Netmaker/overlay 后应重新测量。

### 正确读取延迟结果

- `1.868 ms`：ICMP L3 RTT。
- `3.007 ms`：到 Edge SSH `:80` 的 TCP connect mean。
- `6.727 ms`：1 B/64 B/1 KiB 小载荷 framed application RPC mean。
- `5590.633 ms`：约 30 MiB 上行 + 30 MiB 下行的完整 tensor RPC mean。

最后一个值包含 payload transfer、Cloud/Edge codec、SSH forwarding、framing 和
同步，不能标为内网固定 `T_comm`。计划中的 `0.200 ms/RPC` 和 `2.000 ms/RPC`
仍只作为 `[Estimated]` 敏感性场景保留。

## 有界 remote smoke（非完整 E2E）

完整 E2E 被 B_max 门槛否决，因此不应启动完整逐层 production RPC。真实 forward
显示每个 denoise wave 有 `136` 个运行时 LoRA 层：34 个 block × 每 block 的
`to_qkv/to_out.0/w13/w2` 四次调用。每个 denoise step 只执行一次完整 transformer；
CFG 通过增加同一次 forward 的 batch rows 实现，不把调用次数额外乘 2。

当前 v1 wire header 一次只携带一个 `adapter_id`，所以调用量是每个 distinct Edge
adapter group `136 RPC/step`：8 steps、K=1 为 `1088 RPC`；mixed K=5 即使完全合批
也为 `5440 RPC`。Cloud hook 已按 request rows 分组调用不同 adapter，并按原行位置
回填；`scripts/test_edge_mixed_batch_rpc_routing.py` 已完成 K=2 + CFG repeat 自检。
脚本默认 `--max-planned-remote-rpcs 64`，超出时会在模型启动前 fail-closed；只有明确
理解成本后才允许 `--allow-large-remote-rpc-plan`。仅验证链路时使用一个真实 module：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_real_batch_gate.py \
    --mode offload_equivalent --offload-execution-mode remote \
    --batch-size 1 --configured-max-batch-size 1 \
    --warmup-runs 0 --measured-runs 1 --num-inference-steps 1 \
    --edge-host 172.17.0.1 --edge-port 19262 \
    --edge-target-modules transformer.noise_refiner.0.attention.to_out.0
'
```

已有成功证据在
`results/raw/batch_gate/20260812T113313Z/offload_equivalent/client_1_batch_1/`。它只覆盖一个
远程模块，不能报告为完整 LoRA 推理或完整 Cloud-Edge serving。

每次 `edge_lora_residual` telemetry 现在记录：`call_index`、`module_call_index`、
`runtime_request_ids` 和 `denoise_step_index`；`result.json` 会汇总每个
request/step/module 的真实 RPC 数、双向 payload bytes、provider roundtrip 总时间。
注意 `pipeline_z_image.py` 必须在 transformer forward **之前**写入 step context；旧版
是在 forward 后写入，无法可靠归属 RPC 所在 denoise step。

## Edge 融合 LoRA Worker 更新

Cloud runtime 将 checkpoint 的 `to_q/to_k/to_v` 融合成 `to_qkv`，将 `w1/w3` 融合
成 `w13`。旧 Edge loader 只认识原始名称，而且对没有 `base_model.model.` 前缀的 key
进行了错误切片，不能支撑完整 runtime module offload。当前代码已修复：

- 正确保留无 PEFT 前缀的完整 module path。
- 为 34 个 block 构建 `to_qkv` 和 `w13` 多分支权重。
- Edge 分别计算低秩分支并按 runtime output 顺序拼接，避免构造大型零填充矩阵。
- `scripts/test_edge_fused_lora_runtime.py` 已验证 136 个 runtime module 的 shape 和
  数学等价；本地真实 TCP smoke 已验证 `to_qkv/w13` 协议结果逐元素一致。

不要同步任何派生权重。仅同步以下小型代码文件：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
rsync -av -e 'ssh -p 80' \
  scripts/edge_runtime/dit_lora_common.py \
  scripts/edge_runtime/edge_dit_lora_worker.py \
  scripts/edge_lora_profile_worker.py \
  scripts/start_edge_dit_lora_worker.sh \
  scripts/start_edge_lora_profile_worker.sh \
  scripts/test_edge_fused_lora_runtime.py \
  test@10.204.109.116:/mnt/ssd/cyn/vllm/edge_dit_lora_real/
```

由于 `rsync` 多文件到目录不会自动保留本地的 `scripts/edge_runtime/` 层级，推荐在
Edge 上确认路径；若文件落到项目根目录，手动移动：

```bash
cd /mnt/ssd/cyn/vllm/edge_dit_lora_real
mkdir -p scripts/edge_runtime
mv -f dit_lora_common.py edge_dit_lora_worker.py scripts/edge_runtime/
mv -f edge_lora_profile_worker.py start_edge_dit_lora_worker.sh \
  start_edge_lora_profile_worker.sh test_edge_fused_lora_runtime.py scripts/
```

Edge 本地自检和重启：

```bash
cd /mnt/ssd/cyn/vllm
source .venv-vllm-jetson/bin/activate
cd edge_dit_lora_real
python scripts/test_edge_fused_lora_runtime.py
pkill -f '[e]dge_dit_lora_worker.py' || true
./scripts/start_edge_dit_lora_worker.sh
```

若启动失败，保存输出后跳过 Edge runtime，不要死卡；Cloud 调用量分析和报告已经可
独立完成。启动成功时，日志的 `ready.modules_sample` 应包含 `to_qkv` 和 `w13`。

## 当前实现距离完整执行计划的差距

1. DP4 与 TP2DP2 已完成真实内容不同多 LoRA、多 GPU、并发激活和 per-replica
   batch=4 的饱和测量；TP4 是模型结构不支持，不再列为待执行性能点。
2. 当前 8 个 adapter 是一个真实标准 LoRA 的 deterministic Synthetic/Derived
   变体，不是 8 份独立训练 checkpoint。它们可用于 HBM、routing、swap、batch 和
   throughput stress，不能用于训练来源多样性结论。
3. `offload_equivalent --offload-execution-mode memory_only` 只做 HBM 容量隔离，
   不代表功能等价的远端全 LoRA。
4. Cloud base-only CUDA Event 与 Cloud 单模块 LoRA CUDA Event 已测量。Edge
   kernel-only CUDA Event 仍未测量，因为 Jetson 上正在运行的是旧 worker；只能保留
   synchronized wall-time，不能伪装成 Event。
5. 当前 vLLM-Omni 与 vLLM major/minor 版本不匹配警告仍存在；需对齐后重跑 B=6
   稳定性边界。
6. 完整 E2E 仍不执行：逐层协议为 `1088 x K` RPC/8-step request group，并且当前
   每 RPC 新建 TCP connection。需要 persistent connection、block coalescing 或
   adapter-aware batch RPC 后再测。

### Edge Event 手动同步与重启

本次边侧报错 `ModuleNotFoundError: No module named edge_runtime` 的原因是旧启动脚本
从项目根目录执行 `edge_lora_profile_worker.py`，而 `edge_runtime` 位于
`scripts/edge_runtime`。启动前必须把 `scripts` 加入 `PYTHONPATH`，或使用
`scripts/edge_lora_profile_worker.py` 这个正确路径。不要同步模型权重或
`adapters/derived`；只同步已修改的小型 profile worker：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
rsync -av -e 'ssh -p 80' \
  scripts/edge_lora_profile_worker.py \
  test@10.204.109.116:/mnt/ssd/cyn/vllm/edge_dit_lora_real/scripts/
```

然后在 Edge 手动执行：

```bash
cd /mnt/ssd/cyn/vllm
source .venv-vllm-jetson/bin/activate
cd edge_dit_lora_real
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
pkill -f '[e]dge_lora_profile_worker.py' || true
./start_edge_lora_profile_worker.sh
```

若启动失败，保存输出并跳过，不要死卡；此时报告将
`edge_gemm_cuda_event_ms` 标记为 `[NOT MEASURED]`。本次已通过修复后的
临时 Edge `9264` worker 完成真实测量；正常 `9263` 服务恢复后可用同样参数
做端口稳定性复测：

```bash
/home/hucc/cyn/vllm/.venv/bin/python scripts/run_final_real_measurements.py \
  --adapter-path adapters/catalog/zimage_distill_patch/adapter_model.safetensors \
  --edge-host 127.0.0.1 --edge-port 19264 --device cuda:0 \
  --rows 16 --request-count 3 --client-concurrency 1 \
  --module-name layers.0.attention.to_q --local-repeat 5 --timeout-s 120
```

## Corrected mixed-LoRA artifacts

- Summary: `results/summary/corrected_multi_lora_hbm_20260813.json`.
- HBM matrix: `results/raw/batch_gate/hbm_boundary_n{1,8,16,24,31}_k{1,5}_20260813T072000Z/`.
- Bmax: `results/raw/batch_gate/bmax_mixed_n31_k5_b{5,6}_strict_20260813T061000Z/`.
- Catalog self-check: `results/summary/deterministic_lora_catalog_cloud_20260813.json`.
- Catalog reproducibility self-check: `results/summary/deterministic_lora_catalog_repro_20260813.json`.
- Formal Exp1 merge helper: `scripts/merge_exp1_formal_manifests.py`.
- Formal Exp1 36-cell summary and figures:
  `results/summary/exp1_formal_burst_complete_20260815_*`.
- RPC granularity: `results/summary/remote_lora_rpc_granularity_20260813.json`.
- New catalog single-GPU measured run:
  `results/raw/c_peak/single_gpu_distinct_lora_concurrent_20260813T130237Z/all_cloud/client_4_batch_4/`。
- DP4 environment-boundary attempt:
  `results/raw/c_peak/dp4_distinct_lora_retry_20260813T125858Z/all_cloud/client_4_batch_1/result.json`。

### Exp4 连续拓扑执行与 GPU 独占窗口

`Exp4` 的正式四卡阶段应在管理员或调度器已提供的四卡独占窗口中连续运行；不要使用
CUDA dummy allocation、显存填充或修改 NVIDIA compute mode 来“保卡”，这些都会污染 HBM、
Bmax、吞吐与延迟结果。项目内 `flock` 只能避免重复 controller，不能阻止其他用户。

新增 host controller `scripts/run_exp4_reserved_topology_sequence.sh` 按 `DP4 → TP2DP2`
运行正式 Exp4，运行期间只落盘原始结果和 GPU 状态日志，不生成 summary/figure：

```bash
scripts/run_exp4_reserved_topology_sequence.sh \
  --reservation-id <scheduler-or-admin-reservation-id>
```

该脚本在启动前要求四张 GPU 连续空闲，并在每个 topology 开始前再次检查；若检测到 GPU
已被占用则停止后续 topology，保留已有 raw results。`--reservation-id` 是外部独占分配的
审计标识，不是脚本自行创建的 reservation。DP4/TP2DP2 内部仍需要按 B 候选重建引擎，
因为 `max_num_seqs`、TP/DP 和 LoRA slot 上限均在 Omni engine 初始化时写入 deploy config；
外部 reservation 必须覆盖这些计划内重启间隙。

只在 DP4、TP2DP2、DP2、TP2DP1 与单卡阶段全部结束后，才运行 aggregation、作图和
`final_report.md` 更新。

## Base/LoRA Compute Breakdown (post-fix)

This controlled experiment answers why Warm-LoRA increases denoise time. It uses
an adapter-resident Base request (`lora_request=None`) and a Warm-LoRA request
(slot `0`) on the same rank-32 adapter and wrapper topology.

```bash
sg docker -c "docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  VLLM_OMNI_LORA_COMPUTE_BREAKDOWN_OPERATIONS=base_gemm,transformer_block,lora_total \
    ./scripts/run_lora_compute_breakdown.sh lora_compute_breakdown_<stamp> 0 3 &&
  python scripts/build_lora_compute_breakdown_summary.py \
    --run-prefix lora_compute_breakdown_<stamp> --replicates 3 \
    --allow-partial-operations
'"
```

For a fine-grained attribution trace, omit
`VLLM_OMNI_LORA_COMPUTE_BREAKDOWN_OPERATIONS`. It records A GEMM, B GEMM,
residual add, masks, gathers, writeback, every wrapper module and every
transformer block. Do **not** use that high-cardinality trace as a production
latency number: it intentionally creates thousands of CUDA Events. The full
method, data caveats, and current measured result are in
`results/summary/lora_compute_breakdown_20260816.md`.

## Base Model vs Warm-LoRA Resource Matrix

### Purpose

This experiment quantifies the local All-Cloud resource cost of LoRA relative to a clean base-model request. It changes both the request input resolution and the concurrent request batch, then records measured peak HBM, actual scheduler batch, denoise CUDA Event time, burst wall time, and throughput. It is intentionally separate from Edge RPC and does not use theoretical communication latency.

### Design

The default matrix is:

- Resolutions: `512x512`, `768x768`, `1024x1024`.
- Requested batches: `B=1`, `B=2`, `B=4`.
- Two states per cell: `Base-clean` and `Warm-LoRA`.
- One fresh engine per cell, one warmup burst, one measured burst, and 8 denoise steps.
- Single GPU All-Cloud control: `TP=1`, `DP=1`, `client-concurrency=B`, `configured-max-batch-size=B`.

`Base-clean` uses `resident_lora_count=0`, `resident_gpu_lora_count=0`, and `lora_request=None`. `Warm-LoRA` preloads one GPU-resident LoRA and activates slot `0` for every measured request. This means the HBM difference includes LoRA residency plus request-time LoRA resources, which matches the purpose of measuring the complete Base-versus-LoRA resource difference.

### Run command

Run only inside the formal Docker/Conda environment:

```bash
sg docker -c "docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  ./scripts/run_lora_vs_base_resource_matrix.sh \
    lora_vs_base_resource_<stamp> 0 512,768,1024 1,2,4
'"
```

The runner is resumable: if a cell already has its `result.json`, it records the cell as `existing` and skips the fresh-engine rerun. A failed cell is logged and the matrix continues to the next cell.

### Measurements and validation

For each cell, validate:

- `all_measured_success=true`.
- `actual_batch_sizes` contains the requested batch; the summary reports `actual_batch_max`.
- `dit_events.jsonl` contains 8 measured `dit_step_end` events for the measured request IDs.
- No OOM, worker crash, request failure, or instrumentation error appears in the per-cell log.
- Base-clean has no LoRA slot-apply event; Warm-LoRA has the expected slot-0 activation.

The denoise CUDA value is the sum of measured `dit_step_end.denoise_cuda_event_ms` over the measured burst. It is a GPU execution-time measurement, not a FLOP estimate. The HBM value is the maximum `cuda_max_allocated_bytes` observed by the real DIT telemetry divided by `2^30`; request increment is relative to `reset_before_measured_hbm`.

### Current measured artifacts

The completed 2026-08-16 matrix is:

- Matrix summary: `results/summary/lora_vs_base_resource_matrix_20260816.md`.
- Full CSV: `results/summary/lora_vs_base_resource_matrix_20260816.csv`.
- Matched delta CSV: `results/summary/lora_vs_base_resource_deltas_20260816.csv`.
- HBM plot: `results/summary/lora_vs_base_hbm_20260816.png`.
- CUDA and wall-time plot: `results/summary/lora_vs_base_compute_20260816.png`.
- Status: `results/raw/lora_vs_base_resource_20260816_command_status.tsv`.

The current result supports that Warm-LoRA adds measurable HBM and denoise execution time at every tested input/batch point. It does not by itself measure SM utilization, power, achieved TFLOP/s, or Edge communication cost; those require separate hardware-counter and transport experiments.

## Base / Warm / Cold Hardware Matrix (2026-08-17 update)

The Base/Warm resource matrix now uses a host-side `nvidia-smi` sampler at
100 ms and records derived FLOPs from real forward tensor shapes. It also has
a separate Cold-LoRA matrix. Cold cannot be produced by merely removing a
single adapter: it preloads four CPU-resident adapters into a two-slot GPU
pool, submits two measured waves, and requires telemetry to prove GPU
slot swap-in and swap-out.

### Run commands

Run Base/Warm with a single raw prefix:

```bash
scripts/run_lora_vs_base_resource_matrix_host.sh \
  lora_vs_base_resource_hw_<stamp> 0 512,768,1024 1,2,4,5,6 base,warm
```

Run Cold separately so its different two-wave protocol cannot overwrite the
Base/Warm raw status:

```bash
scripts/run_lora_vs_base_resource_matrix_host.sh \
  lora_vs_base_resource_cold_<stamp> 0 512,768,1024 1,2,4,5,6 cold
```

Generate the views after the runs complete:

```bash
../.venv/bin/python scripts/build_lora_vs_base_resource_hardware_summary.py \
  --prefix lora_vs_base_resource_hw_<stamp> \
  --states base,warm \
  --resolutions 512,768,1024 --batches 1,2,4,5,6 \
  --output-stem lora_vs_base_resource_hardware_<stamp>

../.venv/bin/python scripts/build_lora_vs_base_resource_hardware_summary.py \
  --prefix lora_vs_base_resource_cold_<stamp> \
  --states cold \
  --resolutions 512,768,1024 --batches 1,2,4,5,6 \
  --output-stem lora_vs_base_resource_cold_hardware_<stamp>

../.venv/bin/python scripts/build_lora_vs_base_resource_hardware_summary.py \
  --prefix lora_vs_base_resource_hw_<stamp> \
  --states base,warm,cold \
  --state-prefix cold=lora_vs_base_resource_cold_<stamp> \
  --resolutions 512,768,1024 --batches 1,2,4,5,6 \
  --output-stem lora_vs_base_resource_three_state_hardware_<stamp>
```

### Required Cold validation

- Successful cells require `all_measured_success=true` and
  `mixed_lora_gpu_slot_swap_verified=true`.
- Check nonzero `mixed_lora_gpu_slot_swap_in_count` and
  `mixed_lora_gpu_slot_swap_out_count`; `B=1` normally has two swaps and
  `B>=2` normally has four for this protocol.
- Do not compare Cold wall/CUDA time directly against Base/Warm: Cold includes
  two measured waves explicitly to load and evict distinct adapters.
- If a worker exits before returning output, retain the raw log and report the
  cell as `NOT MEASURED`; do not reuse partial telemetry as a measured
  performance result.

The completed run is in
`results/summary/lora_vs_base_resource_three_state_hardware_20260817.md`.
It has 14 valid Base rows, 14 valid Warm rows, and 14 valid Cold swap rows;
the Cold `1024x1024, B=6` worker failure is retained as an invalid boundary
cell rather than being converted to a numerical result.
