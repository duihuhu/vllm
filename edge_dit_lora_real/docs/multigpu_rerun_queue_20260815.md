# 多 GPU 重跑队列与运行时预估

更新时间：2026-08-15。本文件只安排仍缺少有效、可比较真实测量的数据；不重新生成
已有单 GPU 正常结果，也不使用模拟值替代 Measured 结果。

## 运行前提

- 正式 Cloud 运行只能在 Docker `vllm-adapter` 的 `vllm-env` 中执行。
- 启动前，GPU0--3 必须连续三次、每次间隔 15 秒都低于 100 MiB 外部占用。
- 2026-08-15 当前外部 SGLang 服务仍占用 GPU0/1/3 约 3.7/30.9/31.3 GiB；不得杀掉
  它来运行本实验。
- 当前 Codex 账号没有 Docker daemon socket 权限。因此总控脚本已经实现但尚未启动；
  必须由有 Docker 权限的账号运行。

## 必须重跑的 Cloud 多 GPU 阶段

| 顺序 | 实验 | 为什么必须重跑 | 单元数 | 真实数据需求 | 预估时间 |
| ---: | --- | --- | ---: | --- | --- |
| 1 | Exp1 DP4 | 旧 DP4 1024 30-request 矩阵是部分成功、部分 control-plane failure，不能形成完整六条 `N×B` 曲线 | 36 | `N=0/2/8/16/24/31`，`B=1..6`，30-request burst，per-GPU HBM/makespan/swap | 1.5--2.5 h |
| 2 | Exp1 TP2DP2 | `v2` 不是正确的 2 TP groups × 2 DP groups；正确 `v3` 是 0/36 未测 | 36 | 与 DP4 完全同口径，真实 4-rank mapping | 2--3.5 h |
| 3 | Exp4 matched capacity | 尚无同 workload 的 All-Cloud vs Offload-Equivalent 多 GPU 对照，无法回答 HBM 是否转化为 Bmax/Cpeak/throughput | 60 screening + 4 final | DP4/TP2DP2 × All-Cloud/Offload，32 request 中 8 Base-only + 24 LoRA，10 distinct LoRA，B search 后 C search；候选点 2 warmup+1 measured，最终 Bmax/Cpeak 点 2+5 | 6--8.5 h |
| 4 | Exp5 matched loading latency | 当前 warm/cold 是小型 proof，不是匹配的多 GPU fresh-engine 对照 | 56 | DP4/TP2DP2 × No-LoRA/Warm/Cold/Offload，2 discard + 5 measured，Cold 必须观察真实 swap | 3--5 h |

总预估为 **13--20 小时**。此估计由已有真实 30-request DP4 单 trial
`21.7--77.6 s`（均值约 `42.6 s`）和 TP2DP2 单 trial约 `67 s`，加上每个独立
Omni engine 的约 `170--188 s` 初始化开销推导。Exp4 的 B/C 候选各保留 2 warmup
+ 1 次真实筛选，只有每个 topology/placement 的最终 `(Bmax, Cpeak)` 点使用 2 warmup
+ 5 measured，因此不再把 5 次重复错误施加到所有候选。必须为完整夜间/专用窗口安排，
不适合零散空闲数十分钟。

## 不直接排入本次 GPU 空闲重跑

1. **单 GPU Exp1 B=6 的六个无效 cell**：真实错误是 `RPC result router is closed`，
   不是已证实 OOM；应先对齐 vLLM/vLLM-Omni control-plane 版本，再只重跑这六格。
2. **Exp6 全量 Cloud-Edge E2E**：仍受 capacity gate 和 `136 × K × 8` runtime RPC
   放大限制；不能因 GPU 空闲就擅自启动。Jetson 多 tensor-signature GEMM 可单独排期，
   不占四卡 Cloud 窗口。
3. **TP4**：Z-Image 30 attention heads 不能被 4 整除，是已记录的真实 unsupported
   boundary，不重跑。

## 启动方式与占用保证

使用总控脚本：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
nohup ./scripts/run_multigpu_replay_when_gpus_free.sh \
  --max-wait-minutes 720 \
  > logs/codex/multigpu_replay_launcher_$(date -u +%Y%m%dT%H%M%SZ).out 2>&1 &
```

它会取得一个 cooperative `flock`，连续确认四卡空闲后立刻启动正式 Docker
process，并在每个大阶段前再次检查外部占用。每个 stage 的模型初始化和 forward
期间，实验进程会真实占用全部所需 GPU；controller 每 30 秒把四卡 memory/utilization
快照写入 `logs/codex/multigpu_replay_<timestamp>.log`，用于确认进程仍在推进。

**无法以实验脚本单方面保证 GPU 排他。** 在每个独立 engine cell 结束到下一 cell
开始之间，GPU 内存短暂下降是正常的 clean-server-restart 行为。用 dummy CUDA
allocation 持续占位会改变 HBM baseline、降低 Bmax，因而使 Exp1/Exp4 数据无效；
本脚本刻意不这么做。若必须保证不被其他人抢占，应由管理员或调度器提供专用 GPU
reservation/exclusive allocation，并提前通知其他用户；不要从脚本中改全局 NVIDIA
compute mode。

## “显存不变化”时能否重跑

不能仅凭显存曲线平坦就重跑：模型加载完成后的稳态 HBM、LoRA prewarm 后的稳态 HBM，
以及一次长 burst 内稳定的 allocator reserved 值都可能正常。

只有同时满足以下条件才允许以新 matrix ID 重跑该 stage：

1. 本次实验自己的 `docker exec`/Python 子进程已退出，或明确报错；
2. 对应 cell 没有有效 `result.json`（`all_measured_success != true`）且没有仍增长的
   `telemetry/*.jsonl` 或 controller log；
3. 至少等待 20 分钟无新的日志行、无新的 result/manifest 修改时间；
4. 保存原始 stdout/stderr、manifest 和部分 telemetry，再使用新 ID 重跑；不要覆盖旧
   OOM/control-plane 证据。

若只是某个 cell 执行期间显存维持稳定，但日志、scheduler telemetry 或
`result.json` 仍在更新，则继续等待。不要重跑活动中的进程，也不要杀掉其他用户的
服务。
