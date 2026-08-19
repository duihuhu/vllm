# Codex 实验会话交接（2026-08-12）

> 用途：在新的 Codex 会话中从当前真实实验状态继续执行。本文只记录已验证
> 的事实和明确未验证的改动；不包含任何密码或其他凭据。

## 1. 强制约束与工作目录

- 项目根目录：`/home/hucc/cyn/vllm/edge_dit_lora_real`。
- 先完整阅读并严格遵守：`environment_prompt.md`、
  `codex_experiment_prompt.md`、以及上级目录 `../AGENTS.md`。
- Cloud 正式 benchmark 只能在 Docker `vllm-adapter` 的 Conda
  `vllm-env` 中运行；容器项目目录已经验证为
  `/workspace/edge_dit_lora_real`，模型路径为
  `/data/models/Tongyi-MAI--Z-Image-Turbo`。
- Edge 正式环境约束为：登录后进入 `/mnt/ssd/cyn/vllm`，激活
  `.venv-vllm-jetson/bin/activate`，项目目录是
  `/mnt/ssd/cyn/vllm/edge_dit_lora_real`。不要新建/升级环境。
- 不要在日志、结果、文档、代码中写入密码。

## 2. 已完成且已验证的实现

### 2.1 真实 vLLM-Omni telemetry

已修改相邻仓库 `../vllm-omni`，并在 Cloud Docker 正式环境中通过语法编译和
真实运行验证：

```text
../vllm-omni/vllm_omni/diffusion/experiment_telemetry.py
../vllm-omni/vllm_omni/diffusion/sched/base_scheduler.py
../vllm-omni/vllm_omni/diffusion/worker/diffusion_model_runner.py
../vllm-omni/vllm_omni/diffusion/worker/diffusion_worker.py
../vllm-omni/vllm_omni/diffusion/lora/manager.py
../vllm-omni/vllm_omni/diffusion/lora/edge_dit_lora_runtime.py
../vllm-omni/vllm_omni/diffusion/lora/edge_dit_lora_metadata.py
../vllm-omni/vllm_omni/diffusion/models/z_image/pipeline_z_image.py
../vllm-omni/vllm_omni/diffusion/data.py
```

运行时设置 `VLLM_OMNI_EXPERIMENT_TELEMETRY_DIR` 后可得到真实 JSONL：

- `scheduler_events.jsonl`：`active_requests`、`waiting_requests`、调度
  request ID 和 configured max。
- `dit_events.jsonl`：`actual_batch_size`、运行时 tensor signature、shape、
  bytes、dtype、CUDA allocator/free HBM。
- `lora_events.jsonl`：cache add/hit/deactivate、GPU-slot preload 和 HBM。

真实 1024x1024 forward 的 latent signature 形如
`dit_input_latents|torch.float32|Bx16x128x128`，其中 `B` 来自运行时，未写死。

### 2.2 已修复并重跑的 batch>1 实现缺陷

已修复下列真实 bug，并在
`results/raw/batch_gate/smoke_batch2_all_cloud_scheduler_fixed_20260812T083056Z/`
中确认 `actual_batch_sizes` 包含 `2`：

1. `Omni.generate` 的 requests 必须共享一个 sampling params。
2. Z-Image batch conditioning 不可只使用第一条 prompt embedding。
3. 多 request 不可共享同一个 diffusers scheduler。

### 2.3 多 GPU-slot LoRA 常驻池

已实现 `max_gpu_loras`、GPU-slot allocation/preload/list RPC，主 runner 为
`scripts/run_real_batch_gate.py`，Cloud deploy config 为
`configs/cloud/z_image_cloud_clean.yaml`。

重要限制：正常 diffusion LoRA forward 仍只读取 slot `0`。多 slot 已用于
真实多 LoRA GPU residency/HBM 测量，**未实现**完整的 per-request 多 adapter
GPU-slot routing；文档和报告不得将它称为该能力已经完成。

## 3. 已完成的真实实验结果

所有数字均是 `[Measured]`，除非段落另行标记。

### 3.1 多 LoRA HBM 曲线（238-module、rank-32、真实 adapter）

固定 batch=1，真实 add/pin/preload 后的 CUDA allocated HBM：

| GPU resident slots | allocated after final preload | peak during batch=1 |
| ---: | ---: | ---: |
| 1 | 20,813,393,408 B | 21,444,578,304 B |
| 2 | 21,038,427,648 B | 21,669,219,328 B |
| 8 | 22,158,339,584 B | 22,789,917,696 B |
| 16 | 23,677,988,352 B | 24,309,566,464 B |
| 24 | 25,290,567,168 B | 25,923,062,784 B |
| 31 | 26,625,568,256 B | 27,257,539,584 B |

N=1 至 N=31 的 allocated 增量是 `5,812,174,848 B`。

原始目录：

```text
results/raw/batch_gate/gpu_slot_hbm_n1_20260812T093529Z/
results/raw/batch_gate/gpu_slot_smoke_n2_20260812T093216Z/
results/raw/batch_gate/gpu_hbm_curve_20260812T101642Z_n8/
results/raw/batch_gate/gpu_hbm_curve_20260812T101642Z_n16/
results/raw/batch_gate/gpu_hbm_curve_20260812T101642Z_n24/
results/raw/batch_gate/gpu_hbm_residency_20260812T093905Z_n31/
```

### 3.2 单 GPU B_max gate（关键负结果）

统一条件：1024x1024、8 denoise steps、candidates `1,2,3,4,5,6,8`、每点
2 warmup + 5 measured，且从真实 DiT telemetry 验证 actual batch。

| Mode | N resident GPU LoRA | stable actual B_max | batch 6 | batch 8 |
| --- | ---: | ---: | --- | --- |
| All-Cloud | 31 | 5 | failed | CUDA OOM |
| Offload-Equivalent `memory_only` | 0 | 5 | engine/worker death | NOT RUN |

All-Cloud 原始根：
`results/raw/batch_gate/bmax_all_cloud_n31_20260812T094346Z/`。

- 成功 B=1..5；B=6 失败；B=8 有明确 CUDA OOM（申请 `640 MiB`）。
- B=5 peak 为 `29,794,350,080 B`；B=5 throughput 为 `0.3442 images/s`。

Offload-Equivalent 原始根：
`results/raw/batch_gate/bmax_offload_memory_only_20260812T100143Z/`。

- 成功 B=1..5；B=6 已记录 actual batch=6，随后 engine/worker death；没有独立
  CUDA OOM 文本或 kernel Xid，因此标记为 framework/environment stability
  boundary，不能伪称 CUDA OOM。
- B=5 peak 为 `23,363,220,480 B`；B=5 throughput 为 `0.4003 images/s`。
- B=5 相比 All-Cloud 少用约 `6,431,129,600 B` peak HBM，但没有转化为更大的
  stable actual batch。

### 3.3 Gate 决策

`B_max_all_cloud = 5` 与 `B_max_offload_equivalent = 5`。因此核心假设在当前
工作集/配置下被否定：移除 Cloud LoRA residency 释放 HBM，但没有增加稳定 batch。

`codex_experiment_prompt.md` 明确要求在此情形暂停复杂 Cloud-Edge 工作。因此：

- `C_peak`：尚未形成可报告的最终测量（见第 5 节的未验证改动）。
- DP4 / TP2DP2 / TP4：`NOT MEASURED`，不应启动。
- warm/cold LoRA：`NOT MEASURED`，不应继续作为容量收益链条的一部分。
- variable-resolution Jetson tensor benchmark：`NOT MEASURED`。
- 完整 238-module Cloud-Edge E2E：`NOT IMPLEMENTED / NOT MEASURED`。

不要为了获得正收益而改动这些真实负结果。

## 4. 网络与边侧 worker

### 4.1 已测两条通信路径

| Path | Payload | payload send | full elapsed | status |
| --- | ---: | ---: | ---: | --- |
| Direct overlay TCP `100.119.106.3:9262` | 1 MiB | 5111.900 ms | 9431.733 ms | success, 1.641 Mbps |
| Direct overlay TCP `100.119.106.3:9262` | 4 MiB | 33294.526 ms | 39726.647 ms | success, 1.008 Mbps |
| Direct overlay TCP `100.119.106.3:9262` | 16 MiB | NOT MEASURED | timeout at 120 s | failed |
| SSH tunnel via `10.204.109.116:80` | 1 MiB | 3.453 ms | 79.882 ms | success |
| SSH tunnel via `10.204.109.116:80` | 4 MiB | 4.964 ms | 152.977 ms | success |
| SSH tunnel via `10.204.109.116:80` | 30 MiB | 2100.091 ms | 2884.153 ms | success |

原始目录：

```text
results/raw/network/transport_direct_20260812T075620Z/
results/raw/network/transport_ssh_tunnel_20260812T080233Z/
results/raw/network/transport_ssh_tunnel_30m_20260812T080347Z/
```

完整解释见 `docs/cloud_edge_transport_measured_conclusion.md`。

结论：SSH **不天然更快**；实际差异来自当前直连 overlay 数据面退化。当前 SSH
隧道是唯一已验证可承载大帧的路径，但 30 MiB 仍为 seconds 级，不能声称可用于
低延迟 full E2E。若要使用裸 TCP，先修复/验证 overlay 路由、MTU 或限速后，按
同一脚本复测 1/4/16/30 MiB。

### 4.2 Edge 需要部署的文件与启动命令

部署到 `/mnt/ssd/cyn/vllm/edge_dit_lora_real`：

```text
scripts/edge_runtime/edge_dit_lora_worker.py
scripts/edge_runtime/dit_lora_common.py
scripts/edge_runtime/edge_dit_lora_wire.py
scripts/edge_runtime/edge_dit_lora_provider.py
scripts/start_edge_dit_lora_worker.sh
adapters/edge_distill_catalog_vllm/
```

Edge 启动：

```bash
cd /mnt/ssd/cyn/vllm/edge_dit_lora_real
pkill -f '[e]dge_dit_lora_worker.py' || true
./scripts/start_edge_dit_lora_worker.sh
```

该脚本会进入 `/mnt/ssd/cyn/vllm` 并激活
`.venv-vllm-jetson/bin/activate`，默认监听 `0.0.0.0:9262`。

SSH tunnel（Cloud host，交互认证；不将密码写入命令）：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
LOCAL_BIND_HOST=0.0.0.0 LOCAL_FORWARD_PORT=19262 \
  ./scripts/start_cloud_edge_full_rpc_tunnel.sh
```

Docker 通过 `172.17.0.1:19262` 访问隧道；该 tunnel 最终使用内部 SSH 管理
endpoint `test@10.204.109.116 -p 80`。已存在一个后台 tunnel 时，应先用
`ss -ltnp | rg ':19262'` 确认后复用，不要重复启动。

### 4.3 有界 remote smoke

SSH tunnel 的单真实 module remote smoke 已成功：
`results/raw/batch_gate/smoke_offload_ssh_retry_20260812T081050Z/`。
它只证明一个 module 的通信/residual 路径，不是 238-module 完整 E2E。

## 5. 当前工作树与未完成的立即事项

### 5.1 刚修改、仅通过 py_compile、尚未 smoke 的 C_peak 相关 runner 改动

文件：`scripts/run_real_batch_gate.py`。

本会话最后做了两项最小改动：

1. 在 `result.json` 增加 `scheduler_wave_count`、`peak_active_requests` 和
   `peak_waiting_requests`，来源是已存在的真实 `scheduler_events.jsonl`。
2. 新增 `--client-concurrency`：当该参数存在时，runner 用一个 Omni engine burst
   提交该数量的 requests，同时将 `--configured-max-batch-size` 保持为已测 batch
   容量；输出目录改到 `results/raw/c_peak/...`。

该改动已在 Cloud Docker / `vllm-env` 中通过：

```bash
python -m py_compile scripts/run_real_batch_gate.py
```

但**尚未执行 smoke 或正式 C_peak 测试**。新会话开始时应先审阅 diff，再跑最小
smoke（建议 `client-concurrency=2`，`configured-max-batch-size=5`，1 warmup、1
measured），验证：

- 两个 request 均成功；
- `scheduler_events.jsonl` 中存在 active/waiting；
- `peak_active_requests` 不是由 configured value 推断；
- `peak_waiting_requests` 在 `C_client > B_max` 时可出现；
- 与既有 B_max 结果目录不冲突。

注意：固定计划的 gate 已否决四卡与 full E2E；是否继续完成单卡 `C_peak` 必须在
新会话中以“解释为何释放 HBM 不转化为 slot”的诊断实验处理，不能将它作为进入
DP/TP/E2E 的理由。若 C_peak runner 的 burst 模式不代表真实 serving client，记录
为 implementation limitation，不要把结果伪称 production serving。

### 5.2 过期且需要修复的报告

`results/summary/final_report.md` 是旧版本，仍声称 telemetry/HBM/B_max 未测，
与本交接中的原始真实结果冲突。文件当前是 `root:root`、mode `644`，当前用户无
写权限；不要删除或强制重建。

新会话应先确定以何种受控方式修改权限或让所有者更新，然后用小块 patch 更新：

- HBM 曲线与 N=31 数据；
- 两个 B_max 都为 5 的负结论；
- C_peak / DP4 / TP2DP2 / TP4 / warm-cold / variable resolution / complete E2E
  的准确 `NOT MEASURED` 原因；
- 新的真实 transport 表与 SSH 有界 smoke；
- 明确 `[Measured]`、`[Estimated]`、`[Theoretical]`、`[Simulated]`。

不要继续使用 `scripts/build_final_report.py` 直接生成旧模板，因为其内容也过期。

### 5.3 现有文档状态

- `docs/codex_experiment_run_guide.md` 已相对准确，包含 Edge 部署、两套通信方案
  和 B_max gate。
- `docs/cloud_edge_transport_measured_conclusion.md` 已相对准确，包含实测传输表。
- `results/summary/environment.md` 的 Edge Python 路径是较早记录，和强制环境
 约束 `.venv-vllm-jetson` 不一致；本会话尝试无密码 SSH 只读 preflight 时收到
 认证拒绝，不能据此覆盖现有记录。下一会话如果需要真实 Edge 复核，使用允许的
 交互认证方式，不在持久化输出中写入密码。

## 6. 进程与会话状态（停止时快照）

- Cloud Docker `vllm-adapter` 正在运行；四张 RTX 5090 在本会话检查时均约 `2 MiB`
  已用，没有 benchmark workload。
- 一个 SSH background forward 正在监听 host `0.0.0.0:19262` 并转发至 Edge
  `127.0.0.1:9262`；不要在未知是否被其他用户使用时杀掉它。
- 本会话没有正在运行的 `run_real_batch_gate.py`、vLLM benchmark 或 Edge worker
  workload。
- 先前卡死的旧 Codex 会话曾由遗留控制平面进程导致；当时 GPU idle，不能归因于
  CUDA OOM。当前会话的 Codex 控制进程仍正常存在；结束本会话即可，不要从会话内
  kill 自己的 parent process。

## 7. 新会话建议恢复顺序

1. 阅读第 1 节列出的约束文件与本 handoff；检查 `git status --short`，不清理父
   仓库的大量无关改动。
2. 验证 `vllm-adapter` 和 `vllm-env`，并确认容器内项目/模型路径。
3. 查看 `scripts/run_real_batch_gate.py` 最新 diff；运行 py_compile 与最小
   `--client-concurrency` smoke，之后决定是否做单卡 C_peak 诊断。
4. 若 C_peak 未能给出明确有效测量，记录 root cause；无论如何都不要执行
   DP4/TP2DP2/TP4/full E2E，因为 B_max gate 没有正收益。
5. 用权限正确的方法更新 `results/summary/final_report.md`；不要制造新的估算
   数据来填空。
6. 最后运行 JSON/JSONL 完整性、`git diff --check`、正式 Docker py_compile，并扫描
   `docs scripts results/summary` 确认没有凭据文本。

## 8. 推荐的恢复前检查命令

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
git status --short
docker ps --format '{{.Names}}\t{{.Status}}'
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  echo "$CONDA_DEFAULT_ENV" && which python && python --version &&
  python -m py_compile scripts/run_real_batch_gate.py
'
ss -ltnp | rg ':19262|:9262' || true
git diff --check
rg -n --hidden -g '!*.pyc' '(?i)sshpass|ssh.*password|password=' \
  docs scripts results/summary || true
```

若最后一条有输出，先检查是否有不应持久化的认证配置，再继续实验。
