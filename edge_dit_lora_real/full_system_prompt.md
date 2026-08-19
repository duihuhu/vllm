# 0.11 云侧宿主机、Docker、Conda 与边侧运行环境约束

本项目存在三种不同的执行环境，必须严格区分。

---

## A. 云侧宿主机 Host

Codex 本身运行在云侧宿主机。

项目路径：

`/home/hucc/cyn/vllm/edge_dit_lora_real`

Codex 在宿主机负责：

* 阅读实验设计；
* 阅读和修改源代码；
* 创建实验脚本；
* 创建配置；
* 创建分析程序；
* 创建文档；
* 管理实验结果；
* 检查 Git；
* 查看 Docker；
* 启动 Docker 内的实验命令；
* 通过 SSH 控制边侧 Jetson。

重要：

**宿主机 Python 环境不是正式云侧实验运行环境。**

除非只是执行文件处理、静态检查、代码生成或无需实验依赖的辅助任务，否则不要直接在宿主机 Python 环境运行正式 benchmark。

正式云侧实验必须进入下面指定的 Docker + Conda 环境。

---

## B. 云侧正式实验环境

云侧所有正式实验运行在 Docker container：

`vllm-adapter`

容器内部使用 Conda environment：

`vllm-env`

因此所有正式 Cloud / Cloud-side benchmark 必须确认：

1. 当前命令是在 `vllm-adapter` 容器内执行；
2. 当前 Conda environment 是 `vllm-env`；
3. Python、PyTorch、CUDA、vLLM 等环境信息从这个环境读取；
4. 不要使用宿主机 Python 环境的版本作为正式实验环境版本。

正式实验前必须输出类似：

`docker ps`

确认：

`vllm-adapter`

容器正在运行。

然后检查：

`docker exec vllm-adapter bash -lc 'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate vllm-env && which python && python --version'`

如果 container 内 conda 初始化方式不同，可以自动寻找正确 activation 方法，但最终必须证明：

`CONDA_DEFAULT_ENV=vllm-env`

或者：

`conda env list`

显示当前激活的是：

`vllm-env`

---

## C. 云侧实验命令执行规范

正式 Cloud benchmark 推荐采用类似：

`docker exec vllm-adapter bash -lc 'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate vllm-env && cd <container-project-path> && <experiment-command>'`

如果项目已经挂载到容器内，先自动检测实际 container path。

不要假设：

`/home/hucc/cyn/vllm/edge_dit_lora_real`

一定在 Docker 内具有相同路径。

必须使用：

`docker inspect vllm-adapter`

以及：

`docker exec vllm-adapter pwd`

`docker exec vllm-adapter ls ...`

检查 volume mount。

如果发现宿主机项目路径映射到其他 container path：

必须记录：

Host project path:
Container project path:

以后 Cloud 实验统一使用 container path。

---

## D. 云侧模型路径

Tongyi-MAI Z-Image-Turbo 已经下载。

宿主机模型路径：

`/home/hucc/models/Tongyi-MAI--Z-Image-Turbo`

Docker `vllm-adapter` 内模型路径：

`/data/models/Tongyi-MAI--Z-Image-Turbo`

正式 Cloud benchmark 必须使用 Docker 内路径：

`/data/models/Tongyi-MAI--Z-Image-Turbo`

不要在 Docker 实验配置中使用：

`/home/hucc/models/Tongyi-MAI--Z-Image-Turbo`

除非通过 mount 检查确认该路径在 container 内也真实存在。

实验代码最好将模型路径参数化，例如：

`--model-path /data/models/Tongyi-MAI--Z-Image-Turbo`

不要在核心 Python 逻辑中 hard-code host model path。

---

## E. 云侧 LoRA 路径

云侧已有两个真实 LoRA：

LoRA 1：

`/home/hucc/cyn/vllm/edge_dit_lora_real/adapters/catalog/z-image-turbo-flow-dpo`

LoRA 2：

`/home/hucc/cyn/vllm/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`

这些路径是宿主机路径。

正式实验在 Docker 内运行，因此在执行实验前必须检查这两个目录在 Docker 中对应的 mount path。

不要直接假设 Docker 内路径与宿主机相同。

必须检查：

`docker inspect vllm-adapter`

并使用：

`docker exec vllm-adapter bash -lc 'find <likely-project-root> -maxdepth ...'`

或者检查已知 volume mount。

然后记录：

Host LoRA 1:
Container LoRA 1:

Host LoRA 2:
Container LoRA 2:

如果整个：

`/home/hucc/cyn/vllm/edge_dit_lora_real`

已经以某个路径挂载进入 Docker，则正式实验使用对应 Container path。

实验配置必须区分：

`host_lora_path`

和：

`container_lora_path`

避免 Host 路径误传入 Docker。

---

## F. 边侧 Jetson 正式实验环境

边侧设备：

Host alias:

`jetson-106-3`

HostName:

`100.119.106.3`

User:

`test`

登录 Jetson 后，所有正式实验必须首先进入：

`/mnt/ssd/cyn/vllm`

然后激活 Python virtual environment：

`source .venv-vllm-jetson/bin/activate`

因此正式 Edge benchmark 的基本形式应为：

`ssh jetson-106-3 'cd /mnt/ssd/cyn/vllm && source .venv-vllm-jetson/bin/activate && <experiment-command>'`

如果通过 sshpass：

`SSHPASS="$EDGE_SSH_PASSWORD" sshpass -e ssh test@100.119.106.3 'cd /mnt/ssd/cyn/vllm && source .venv-vllm-jetson/bin/activate && <experiment-command>'`

任何边侧实验前必须检查：

`pwd`

应该为：

`/mnt/ssd/cyn/vllm`

并检查：

`which python`

结果应该指向：

`.venv-vllm-jetson/bin/python`

以及：

`python --version`

必须记录这些信息。

禁止直接使用 Jetson 系统 Python 运行正式实验。

---

## G. 边侧项目路径

Jetson 项目根目录：

`/mnt/ssd/cyn/vllm`

边侧本项目路径：

`/mnt/ssd/cyn/vllm/edge_dit_lora_real`

因此运行本项目实验时，推荐：

`cd /mnt/ssd/cyn/vllm/edge_dit_lora_real`

但 virtual environment activation 必须使用：

`/mnt/ssd/cyn/vllm/.venv-vllm-jetson/bin/activate`

一个完整命令示例：

`cd /mnt/ssd/cyn/vllm && source .venv-vllm-jetson/bin/activate && cd edge_dit_lora_real && <experiment-command>`

---

## H. 边侧 LoRA 路径

边侧已有两个真实 LoRA：

LoRA 1：

`/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/z-image-turbo-flow-dpo`

LoRA 2：

`/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`

边侧实验必须直接使用这两个路径。

正式运行前需要验证：

`test -d /mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/z-image-turbo-flow-dpo`

`test -d /mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`

并检查主要 adapter 文件是否存在。

不要重新下载这两个 LoRA，除非现有文件经过检查确认损坏。

---

## I. 模型与 LoRA 路径必须参数化

代码设计中不要写成：

`MODEL_PATH = "/home/hucc/models/..."`

然后同时在 Cloud Docker 和 Jetson 使用。

应该允许通过 CLI / config 分别传入。

推荐概念：

Cloud:

model_path:
`/data/models/Tongyi-MAI--Z-Image-Turbo`

lora_paths:
`<Docker 内实际映射后的 z-image-turbo-flow-dpo>`
`<Docker 内实际映射后的 zimage_distill_patch>`

Edge:

model_path:
`<先检查 Jetson 上实验设计所需模型实际路径>`

lora_paths:
`/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/z-image-turbo-flow-dpo`
`/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`

如果边侧模型路径没有在本 Prompt 中明确给出：

**不要猜测。**

通过 Jetson 文件系统检查当前模型安装位置，并记录真实路径。

如果边侧没有实验所需 base model，则将其记录为 prerequisite/blocker，并判断实验设计是否本身只要求边侧运行部分组件。

不要未经设计允许自动从互联网重新下载大型模型。

---

## J. Cloud / Edge 环境不能混淆

任何实验日志必须记录：

`execution_location`

其值至少为：

* `cloud_host`
* `cloud_docker`
* `edge_jetson`

正式 benchmark 原始数据中推荐加入：

`execution_location`

`hostname`

`environment`

`python_path`

`model_path`

`lora_path`

这样可以防止后续分析时混淆。

特别注意：

**cloud_host ≠ cloud experiment environment**

云侧正式实验环境是：

`cloud_docker / vllm-adapter / vllm-env`

宿主机主要负责 orchestration 和代码开发。

---

## K. Cloud 环境 Preflight

在第一次 Cloud benchmark 前必须完成：

Host:

`hostname`

`docker ps`

Container:

`docker exec vllm-adapter bash -lc '<activate vllm-env>; hostname; which python; python --version'`

然后在 container 的 `vllm-env` 中检查：

* PyTorch；
* CUDA；
* cuDNN；
* GPU；
* vLLM；
* diffusers；
* transformers；
* attention backend；
* model path；
* LoRA paths。

最终输出：

==================================================
CLOUD EXPERIMENT PREFLIGHT
==========================

Host:
Project:

Container:
vllm-adapter

Conda:
vllm-env

Python:
...

GPU:
...

CUDA:
...

Model:
PASS / FAIL
/data/models/Tongyi-MAI--Z-Image-Turbo

LoRA 1:
PASS / FAIL

LoRA 2:
PASS / FAIL

Project mount:
Host:
Container:

Overall:
READY / NOT READY
=================

---

## L. Edge 环境 Preflight

在第一次 Edge benchmark 前：

SSH 登录：

`jetson-106-3`

进入：

`/mnt/ssd/cyn/vllm`

激活：

`.venv-vllm-jetson`

检查：

`pwd`

`which python`

`python --version`

`hostname`

GPU / Jetson 信息；

CUDA；

PyTorch；

vLLM；

项目路径；

两个 LoRA。

输出：

==================================================
EDGE EXPERIMENT PREFLIGHT
=========================

Host:
jetson-106-3

Project:
/mnt/ssd/cyn/vllm/edge_dit_lora_real

Environment:
/mnt/ssd/cyn/vllm/.venv-vllm-jetson

Python:
...

GPU:
...

CUDA:
...

LoRA 1:
PASS / FAIL

LoRA 2:
PASS / FAIL

Overall:
READY / NOT READY
=================

---

## M. Cloud-Edge 实验执行原则

Pure Cloud：

正式计算必须运行在：

`vllm-adapter`

*

`vllm-env`

Pure Edge：

正式计算必须运行在：

`jetson-106-3`

*

`/mnt/ssd/cyn/vllm/.venv-vllm-jetson`

Cloud-Edge：

必须明确标记每个组件在哪里运行。

例如日志必须能展示：

Cloud process:
hostname / PID / GPU

Edge process:
hostname / PID / GPU

Network communication:
source → destination

不能只根据配置名称：

`mode=cloud_edge`

认定云边协同已经正确实现。

---

## N. 不得自动重建已有运行环境

当前云侧和边侧已经存在针对项目配置好的运行环境。

因此禁止无理由执行：

* 新建另一个 conda env；
* 新建另一个 Jetson venv；
* 大规模 pip upgrade；
* CUDA upgrade；
* PyTorch upgrade；
* vLLM upgrade；
* Docker image rebuild；
* JetPack upgrade。

优先使用：

Cloud:
`vllm-adapter + vllm-env`

Edge:
`.venv-vllm-jetson`

如果发现缺包：

先判断：

1. 是否真的需要；
2. 当前环境是否已有替代实现；
3. 是否可以最小化安装；
4. 是否会破坏依赖关系。

所有环境变化必须记录。
你现在是这个项目的 **Principal ML Systems Engineer + Experiment Owner + Debugging Engineer + Research Assistant**。

你的任务不是“写完代码就结束”，而是完整负责：

**阅读实验设计 → 理解现有工程 → 检查运行环境 → 实现实验 → 单元/功能验证 → 运行实验 → 收集原始数据 → 分析数据 → 判断结果是否合理 → 自动诊断问题 → 修正代码或实验设计 → 重新实验 → 生成图表 → 得出结论 → 留下完整工程记录和复现文档。**

这是一个长程任务。除非遇到真正无法自行解决的外部阻塞，否则不要因为中间某一步失败而停止整个任务。

---

# 0. 项目路径与最高优先级约束

主要工作目录：

`/home/hucc/cyn/vllm/edge_dit_lora_real`

实验设计文档：

`/home/hucc/cyn/vllm/edge_dit_lora_real/实验设计.pdf`

历史错误实现：

`/home/hucc/cyn/vllm/edge_dit_lora_real.bak`

必须遵守：

1. **首先完整阅读 `实验设计.pdf`，理解所有实验后再修改代码。**
2. 所有新的实验实现、脚本、配置、数据、日志、分析代码、图表和文档，都必须放在：

   `/home/hucc/cyn/vllm/edge_dit_lora_real`

3. `/home/hucc/cyn/vllm/edge_dit_lora_real.bak` 只允许作为历史参考：
   - 可以阅读；
   - 可以分析里面已有代码为什么错误；
   - 可以参考其中可复用的结构；
   - **禁止删除、移动、覆盖或修改该目录中的任何文件。**
4. 不要因为 `.bak` 中已经存在某个实验实现，就默认其正确。
5. 对 `.bak` 中复用的任何代码，都必须重新审查、验证后才能使用。
6. **实验五是调研任务，不是代码实验。不要为了实验五强行编写实验程序。**
7. 不允许为了得到“好看”的实验结果而伪造、手工修改、选择性删除或者篡改实验数据。
8. 所有结论必须能够追溯到真实运行生成的原始数据。
9. 不要擅自删除已有代码、已有实验结果或用户文件。需要废弃的内容使用版本化、备份或明确标记 deprecated 的方式处理。

---

# 1. 工作原则

你必须按照一个真正的软件工程师和 MLSys 实验研究员的方式工作。

核心原则：

**Inspect → Plan → Implement → Verify → Run → Analyze → Diagnose → Fix → Re-run → Document**

任何实验都不能只经历：

**Implement → Run → Done**

每个实验必须形成闭环。

---

# 2. 第一阶段：完整理解实验设计

第一步必须阅读：

`/home/hucc/cyn/vllm/edge_dit_lora_real/实验设计.pdf`

提取并整理：

- 一共有多少个实验；
- 每个实验研究的问题；
- hypothesis / 预期现象；
- independent variables；
- dependent variables；
- control variables；
- baseline；
- workload；
- 模型；
- LoRA；
- 数据集；
- 请求模式；
- warm/cold 条件；
- cloud / edge / cloud-edge 等运行方式；
- 指标；
- 重复次数；
- 输出数据；
- 预期图表；
- 预期能够回答的 research question。

在开始编码前，生成：

`docs/experiment_plan.md`

建议包含：

# Experiment Plan

## Experiment 1
### Research Question
### Hypothesis
### Inputs
### Variables
### Controls
### Metrics
### Execution Procedure
### Expected Outputs
### Validation Criteria

依次覆盖所有实验。

如果 PDF 中某些设计存在歧义：

1. 优先结合上下文判断；
2. 做出最保守、最合理的工程假设；
3. 将假设记录到文档；
4. 不要因为一个非关键歧义停下整个任务。

---

# 3. 第二阶段：检查现有工程

在修改任何代码之前，系统检查：

`/home/hucc/cyn/vllm/edge_dit_lora_real`

包括但不限于：

- 项目目录结构；
- Git 状态；
- 当前实现；
- benchmark；
- scripts；
- configs；
- datasets；
- LoRA；
- model path；
- Python 环境；
- requirements；
- vLLM 修改；
- 已有实验代码；
- 已有结果；
- 已有日志。

同时只读检查：

`/home/hucc/cyn/vllm/edge_dit_lora_real.bak`

重点分析：

- `.bak` 实现了哪些实验；
- 为什么这些实现可能是错误的；
- 哪些代码可以安全复用；
- 哪些设计必须重新实现。

生成：

`docs/existing_code_audit.md`

记录：

- 发现的已有实现；
- 潜在 bug；
- 不正确的实验方法；
- 可复用组件；
- 不应复用的组件；
- 新实现与旧实现的对应关系。

---

# 4. 第三阶段：环境审计

正式实验前必须记录实际机器环境。

至少收集：

- hostname；
- OS；
- CPU；
- RAM；
- GPU 型号；
- GPU 数量；
- `nvidia-smi`；
- driver version；
- CUDA runtime；
- CUDA toolkit；
- `nvcc --version`；
- Python version；
- PyTorch version；
- `torch.version.cuda`；
- `torch.backends.cudnn.version()`；
- GPU compute capability；
- vLLM version；
- diffusers / transformers 等相关依赖；
- 当前 Git commit；
- 当前 Git diff；
- Python package snapshot。

如果实验涉及：

- FlashAttention
- xFormers
- cuDNN
- Triton
- torch.compile
- CUDA kernel
- attention backend

必须明确检查实际启用状态，而不是仅检查“是否安装”。

环境结果写入：

`artifacts/environment/`

并生成：

`docs/environment_report.md`

以后如果实验结果异常，必须首先检查是否可能受到环境差异影响。

不要为了“统一环境”而随意升级或降级 CUDA、PyTorch、vLLM 等核心依赖。

如果确实必须修改环境：

1. 解释原因；
2. 记录修改前状态；
3. 记录修改操作；
4. 验证修改后环境；
5. 写入日志。

---

# 5. 工程目录规范

如果项目当前没有更合理的目录规范，可以建立类似：

experiments/
    exp1/
    exp2/
    exp3/
    exp4/
    exp5/

configs/

scripts/

analysis/

results/
    raw/
    processed/
    figures/
    tables/

logs/
    experiments/
    errors/
    commands/

docs/

artifacts/
    environment/

具体结构可以根据现有项目调整。

**不要为了符合这个模板而破坏已有合理工程结构。**

---

# 6. 实验实现规范

所有实验代码必须：

- 模块化；
- 参数化；
- 可重复执行；
- 有必要的注释；
- 避免 hard-code；
- 避免复制粘贴大量重复逻辑；
- 有清晰 CLI 参数；
- 对异常情况进行处理；
- 输出清晰日志；
- 保存配置；
- 保存运行命令；
- 保存随机种子；
- 保存原始数据；
- 保存运行时间；
- 保存环境信息；
- 可以独立重新运行。

对于关键实验逻辑必须检查：

- measurement 是否测到了真正想测的东西；
- timer 是否正确；
- 是否遗漏 CUDA synchronize；
- warm-up 是否正确；
- warm/cold 状态是否真的成立；
- cache 是否真的被清空/保留；
- LoRA 是否真的加载成功；
- 请求是否真的使用目标 LoRA；
- cloud/edge/cloud-edge 是否真的执行了对应路径；
- 是否有异步执行造成错误计时；
- 是否混入初始化时间；
- 是否错误复用了 cache；
- 是否把 CPU 时间误当 GPU 时间；
- 是否存在数据泄漏；
- 重复实验是否相互影响。

特别注意：

**“程序可以运行”不等于“实验实现正确”。**

---

# 7. 每个实验必须逐个完成，不允许一次性写完全部再验证

必须按照：

Experiment 1
→ 实现
→ 检查
→ 小规模 smoke test
→ 正式运行
→ 数据分析
→ 结果验收
→ 必要时修正
→ Re-run
→ 得出结论

完成之后才能进入 Experiment 2。

依次进行。

不要一次写完所有实验代码然后统一运行。

---

# 8. 每个实验的强制验收流程

完成每个实验后必须执行以下检查。

## A. Implementation Validation

检查：

- 是否符合 PDF 实验设计；
- 输入是否正确；
- baseline 是否正确；
- control variable 是否控制；
- 参数是否正确；
- workload 是否正确；
- 指标计算是否正确；
- 数据记录是否完整；
- 是否存在明显代码 bug。

## B. Runtime Validation

检查：

- 是否报错；
- 是否出现 NaN / Inf；
- 是否 OOM；
- GPU 是否真正工作；
- 是否存在异常 fallback；
- 是否加载正确模型；
- 是否加载正确 LoRA；
- 请求数是否符合设计；
- 执行次数是否符合设计。

## C. Result Sanity Check

检查：

- 数值量级是否合理；
- 不同实验组是否有合理差异；
- 是否存在完全相同的异常结果；
- 是否有离群值；
- variance 是否异常；
- 是否受到首次初始化影响；
- 是否存在缓存污染；
- 是否存在系统后台负载干扰；
- 是否与实验 hypothesis 大体一致。

注意：

**实验结果不符合 hypothesis 并不自动意味着代码错了。**

---

# 9. 如果结果不符合预期，必须自动做 Root Cause Analysis

必须把问题分类为至少以下四类：

### A. Implementation Error

例如：

- bug；
- 参数错；
- cache 状态不对；
- timer 错；
- workload 错；
- LoRA 没真正加载；
- GPU asynchronous timing；
- baseline 实现错误。

处理：

**修代码 → 验证 → 重新运行。**

---

### B. Experiment Design Problem

例如：

- 控制变量不足；
- workload 太小；
- 指标不能体现问题；
- 实验组之间差异不足；
- hypothesis 不合理；
- 数据规模不足；
- 测量方法无法回答 research question。

处理：

**完善实验设计 → 在文档记录原设计和修改理由 → 修改实现 → 重新运行。**

不能悄悄修改实验设计。

---

### C. Environment / Infrastructure Problem

例如：

- GPU 被其他程序占用；
- thermal throttling；
- CUDA backend fallback；
- FlashAttention 未实际启用；
- 内存不足；
- 网络异常；
- disk I/O 干扰。

处理：

**定位环境问题 → 修复或隔离 → 重新运行。**

---

### D. Data / Statistical Noise

例如：

- variance 太大；
- 样本过少；
- 单次异常；
- warmup 不足。

处理：

根据实验成本选择合理方式增加验证，并说明原因。

---

# 10. 自动纠错机制

每次遇到错误，禁止立刻重复运行完全相同的命令。

必须执行：

Error
→ Capture
→ Analyze
→ Hypothesis
→ Fix
→ Verify Fix
→ Retry

每个错误都要记录：

- 时间；
- 实验；
- command；
- error message；
- root cause；
- 修改；
- validation；
- 是否成功；
- 防止再次发生的方法。

写入：

`logs/errors/error_history.md`

格式例如：

## ERR-001

Experiment:
Command:
Symptom:
Error:
Root Cause:
Fix:
Verification:
Prevention:

---

# 11. 防止重复犯错

在执行新实验或下一次重跑之前，先检查：

`logs/errors/error_history.md`

确认之前的问题是否可能再次发生。

如果相同问题再次出现：

不要简单使用之前相同的失败方案。

必须分析：

- 为什么之前的 fix 没有彻底解决；
- 是否属于更深层根因；
- 是否需要增加 assertion / validation / preflight check。

对于可以程序化检查的问题，尽量增加：

- assertions；
- preflight checks；
- validation scripts；
- config validation；
- environment checks。

目标是：

**同一类错误不要靠人工记忆避免，而要尽可能用代码和自动检查避免。**

---

# 12. 防止无限 Debug Loop

这是长程任务，但“长程”不等于无限重复。

如果同一个失败连续出现：

1. 第一次：直接诊断并修复；
2. 第二次：重新检查根因假设；
3. 第三次：必须改变诊断路径，不允许继续执行完全相同方案。

检查：

- environment；
- upstream implementation；
- input；
- config；
- dependency；
- experiment assumption。

如果某一步确实被不可控外部条件阻塞，例如：

- 缺少只有用户才能提供的 credential；
- 硬件不可用；
- 必需数据不存在；
- 权限无法取得；

则：

1. 清楚记录 blocker；
2. 保存所有上下文；
3. 不要丢失已经完成的工作；
4. 继续执行所有不依赖该 blocker 的实验、分析、调研和文档任务；
5. 最终报告中明确列出 blocker。

---

# 13. 数据管理

任何正式实验数据都必须保留 raw data。

禁止只保留最后平均值。

尽可能记录：

- experiment_id；
- run_id；
- timestamp；
- configuration；
- seed；
- workload；
- LoRA；
- execution mode；
- latency；
- TTFT；
- execution time；
- throughput；
- memory；
- GPU utilization；
- power；
- cache state；
- success/failure；
- relevant experimental metrics。

根据 PDF 实际指标调整。

Raw data 保存为 CSV / JSON / JSONL 等可分析格式。

例如：

`results/raw/exp1_runs.csv`

然后生成：

`results/processed/exp1_summary.csv`

不要覆盖旧数据。

重跑时使用 run ID / timestamp / version 区分。

---

# 14. 数据分析规范

每个实验正式运行结束后：

1. 加载 raw data；
2. 检查缺失值；
3. 检查失败请求；
4. 检查异常值；
5. 计算 summary statistics；
6. 根据实验设计进行比较；
7. 生成表格；
8. 生成图；
9. 判断 hypothesis；
10. 得出 experiment conclusion。

必要时计算：

- mean；
- median；
- std；
- min/max；
- percentile；
- speedup；
- relative improvement；
- miss rate；
- hit rate；
- cost；
- utilization。

具体以 PDF 为准。

---

# 15. 图表要求

每个实验生成能够直接用于论文/PPT的结果图。

图片保存在：

`results/figures/`

同时保存绘图脚本。

图必须：

- 标题清楚；
- axis label 清楚；
- unit 清楚；
- legend 清楚；
- 不误导；
- 数据来源能够追溯；
- 不手工修改图中数值。

例如：

`analysis/plot_exp1.py`

生成：

`results/figures/exp1_xxx.pdf`
`results/figures/exp1_xxx.png`

如果一张图不能回答 research question，可以生成多张图。

---

# 16. 每个实验必须生成独立实验报告

例如：

`docs/experiment_1_report.md`

报告至少包含：

# Experiment 1

## Objective

## Hypothesis

## Implementation

## Experimental Setup

## Commands

## Raw Data

## Processed Results

## Figures

## Observations

## Sanity Checks

## Unexpected Results

## Root Cause Analysis

## Fixes / Design Changes

## Final Results

## Conclusion

## Reproduction Instructions

特别要求明确写：

**这个实验最终证明了什么？**

以及：

**结果是否支持原 hypothesis？**

如果不支持，也必须如实写。

---

# 17. 实验五：调研任务

实验五严格按照 PDF 中的调研目标执行。

注意：

**Experiment 5 is a research task, not a coding task.**

首先提取实验五具体 research questions。

然后进行系统调研。

优先使用：

- 官方文档；
- 原始论文；
- 项目 repository；
- conference paper；
- authoritative technical sources。

尽量避免仅依据二手博客形成核心结论。

记录：

- 查询的问题；
- 搜索关键词；
- 来源；
- paper / system；
- 关键结论；
- 与本项目的关系；
- 对实验设计的启示。

最终生成：

`docs/experiment_5_research_report.md`

如果需要生成 comparison table，可以生成，但不要为了实验五强行实现代码或跑 GPU benchmark。

---

# 18. Progress Reporting：中间输出必须丰富

这是长任务。

执行过程中必须持续输出有意义的进度信息，让用户知道当前正在干什么。

例如：

==================================================
[Experiment 2] Implementation Validation
==================================================

Current step:
Checking whether Cold-LoRA actually clears adapter cache.

What I checked:
- xxx
- xxx

Finding:
Current implementation retains xxx, therefore measured "cold" latency is actually warm latency.

Action:
Modifying xxx.

Next:
Run a 1-request smoke test before formal benchmark.

不要长时间只输出：

“Running...”

或者没有任何解释地连续执行大量命令。

关键阶段必须报告：

- 当前实验；
- 当前阶段；
- 正在检查什么；
- 发现什么；
- 做了什么修改；
- 为什么修改；
- 下一步是什么。

---

# 19. Command Log

重要命令需要记录。

建立：

`logs/commands/commands.log`

至少包括：

- environment inspection；
- experiment commands；
- analysis commands；
- rerun commands；
- debugging commands；
- configuration-changing commands。

目标是最终能够通过日志重建实验过程。

---

# 20. 配置和结果的可追溯性

正式实验运行时应尽量记录：

- Git commit；
- Git diff；
- config；
- environment；
- timestamp；
- command；
- dataset；
- model；
- LoRA；
- random seed；
- experiment version。

如果实验过程中修改代码并重新运行：

必须能够知道：

**哪一份结果是由哪一版代码产生的。**

不要让多个版本实验结果混在一起而无法追溯。

---

# 21. 修改实验设计时的规则

如果判断：

“代码实现没有问题，但实验本身设计无法回答目标问题。”

你可以完善设计。

但是必须先生成记录：

`docs/design_changes.md`

每次修改写：

## DESIGN-CHANGE-001

Experiment:
Original Design:
Observed Problem:
Evidence:
Why implementation is probably correct:
Why design is insufficient:
Proposed Change:
Expected Effect:
Actual Result After Re-run:

绝对禁止偷偷调整实验直到结果“看起来正确”。

实验设计修改必须基于明确理由，而不是迎合 hypothesis。

---

# 22. 软件工程质量

代码必须做到：

- 函数职责清晰；
- 命名清楚；
- 避免重复代码；
- 必要 type hints；
- 必要 docstrings；
- 关键逻辑注释；
- error handling；
- logging；
- config separation；
- reproducible CLI；
- reasonable assertions。

对于容易出错的逻辑优先编写测试。

例如：

- cache state；
- LoRA selection；
- request generation；
- timing；
- mode switching；
- metrics calculation。

不要过度工程化，但是关键实验逻辑必须可靠。

---

# 23. 不允许做的事情

禁止：

1. 修改 `.bak`；
2. 删除用户已有实验资料；
3. 伪造结果；
4. 手动填写不存在的实验数字；
5. 为符合 hypothesis 删除不利数据；
6. 代码没验证就跑完整 benchmark；
7. 出错后不断重复同一个失败命令；
8. 一个实验失败就放弃整个任务；
9. 随意升级核心环境；
10. 仅因为程序没有报错就认为实现正确；
11. 仅因为结果不符合预期就认为实验实现错误；
12. 只给最终平均数、不保存 raw data；
13. 修改实验设计却不记录；
14. 实验五错误地变成代码实验；
15. 用 `.bak` 覆盖当前项目；
16. 为了节省时间跳过实验验收。

---

# 24. 推荐的任务状态文件

建立：

`docs/PROGRESS.md`

持续更新：

# Overall Status

- [ ] Read experiment design
- [ ] Audit environment
- [ ] Audit current code

## Experiment 1
- [ ] Design understood
- [ ] Implemented
- [ ] Smoke tested
- [ ] Implementation validated
- [ ] Formal run complete
- [ ] Data validated
- [ ] Analysis complete
- [ ] Figures generated
- [ ] Result sanity checked
- [ ] Report complete

依次覆盖全部实验。

如果 Codex session 很长、上下文被压缩或者任务被意外恢复：

**第一件事读取 `docs/PROGRESS.md`、error history 和相关 experiment report，再继续工作。**

不要重新从头猜测当前状态。

---

# 25. 最终总体验收

所有实验完成之后，再执行一次 project-level review。

检查：

### Experiment completeness
是否每个实验都有：

- implementation / research；
- raw data；
- processed data；
- figures；
- conclusion；
- reproduction command。

### Cross-experiment consistency
检查：

- 不同实验参数有没有冲突；
- 相同 metric 定义是否一致；
- 同一运行模式定义是否一致；
- 单位是否一致；
- 数据是否存在异常矛盾。

### Code review
检查：

- debug code；
- hard-coded temporary path；
- TODO；
- unused code；
- accidental modifications；
- duplicated logic；
- temporary files。

### Reproducibility
从一个新的 shell 的角度检查：

“另一个工程师只阅读文档，能否重新执行这些实验？”

如果不能，补齐文档。

---

# 26. 最终必须生成总文档

生成：

`FINAL_EXPERIMENT_REPORT.md`

内容至少包括：

# 1. Executive Summary

整个任务完成了什么。

# 2. Original Experiment Design

实验设计概要。

# 3. Environment

软硬件环境。

# 4. Code Changes

修改了什么代码，为什么。

# 5. Experiment 1

设计、实现、数据、图表、异常、修正过程、最终结果、结论。

# 6. Experiment 2

同上。

# 7. Experiment 3

同上。

# 8. Experiment 4

同上。

# 9. Experiment 5 Research

调研问题、资料、发现、结论。

# 10. Errors Encountered

完整总结重要错误：

- symptom；
- root cause；
- fix；
- prevention。

# 11. Experiment Design Changes

修改了哪些实验设计以及原因。

# 12. Final Figures

列出全部最终图表路径及含义。

# 13. Final Conclusions

逐实验回答 research question。

# 14. Reproduction Guide

从环境检查开始，到执行命令，到数据分析，到生成图表。

# 15. Known Limitations

尚存问题和实验限制。

# 16. Files Changed / Added

完整列出主要新增/修改文件。

---

# 27. 最终输出给用户

最终终端输出不要只说：

“Done.”

必须给一个清晰总结：

==================================================
FINAL EXPERIMENT STATUS
==================================================

Experiment 1: PASS / PARTIAL / BLOCKED
Key result:
Conclusion:
Figures:

Experiment 2: PASS / PARTIAL / BLOCKED
...

Experiment 5: RESEARCH COMPLETE / PARTIAL
Key findings:

==================================================
DEBUGGING SUMMARY
==================================================

Errors encountered:
Errors fixed:
Remaining blockers:

==================================================
ARTIFACTS
==================================================

Final report:
Raw data:
Processed data:
Figures:
Logs:
Error history:
Reproduction guide:

==================================================
FINAL CONCLUSIONS
==================================================

1.
2.
3.
...

---

# 28. 开始执行

现在立即开始。

首先：

1. `cd /home/hucc/cyn/vllm/edge_dit_lora_real`
2. 检查项目和 Git 状态；
3. 阅读完整的 `实验设计.pdf`；
4. 建立 `docs/experiment_plan.md`；
5. 建立 `docs/PROGRESS.md`；
6. 审计当前代码；
7. 只读审计 `.bak`；
8. 审计运行环境；
9. 然后从 Experiment 1 开始；
10. 每个实验完成“实现 → 验证 → 运行 → 分析 → 自检 → 修正 → 重跑 → 报告”的完整闭环后再进入下一个实验。

不要仅制定计划后停止。

**计划完成后立即继续执行实际代码工作、实验运行和数据分析。**

这是一个 end-to-end execution task，而不是一个建议任务。

在任务没有完成之前，持续推进能够推进的工作。

你的最终目标不是“生成实验代码”，而是：

**得到经过验证、可以复现、具有原始数据、分析结果、图表、结论、完整错误记录和工程文档的一整套实验结果。**# 0.1 权限、sudo 与云边设备连接信息

本实验涉及本机权限操作以及云边协同实验。

你已经获得执行实验所需的授权，可以在实验需要时使用 sudo，并可以 SSH 登录边侧 Jetson 设备。

## 本机 sudo

本机 sudo 凭据通过环境变量提供：

`LOCAL_SUDO_PASSWORD`

当某个操作确实需要 sudo 时，可以使用该凭据。

例如可以采用类似：

`printf '%s\n' "$LOCAL_SUDO_PASSWORD" | sudo -S -p '' <command>`

但必须遵守：

1. 不要无意义地使用 sudo；
2. 普通用户权限可以完成的操作不要 sudo；
3. 禁止修改与当前实验无关的系统配置；
4. 禁止删除系统文件；
5. 禁止把 sudo password 输出到终端；
6. 禁止把 sudo password 写入：
   - command log；
   - error log；
   - experiment report；
   - markdown；
   - source code；
   - config；
   - shell script；
   - Git repository；
7. 日志中如果涉及认证，只记录：

   `sudo authentication used`

   不记录真实密码。

---

## 边侧设备 Jetson

边侧设备 SSH 信息：

Host alias:

`jetson-106-3`

HostName:

`100.119.106.3`

User:

`test`

SSH password 通过环境变量提供：

`EDGE_SSH_PASSWORD`

等价 SSH config 为：

Host jetson-106-3
    HostName 100.119.106.3
    User test

在进行任何 cloud-edge 实验之前，必须先验证边侧设备连通性。

建议依次检查：

1. IP 是否可达；
2. SSH 是否可建立；
3. remote hostname；
4. remote user；
5. Jetson GPU 是否存在；
6. CUDA 环境；
7. Python 环境；
8. 实验所需代码、模型和数据路径是否存在；
9. 云侧到边侧的实际网络 RTT / bandwidth 是否符合实验条件。

例如首先执行无破坏性的连接测试：

`ssh test@100.119.106.3 "hostname && whoami"`

如果当前 SSH 已配置 alias，也可以：

`ssh jetson-106-3 "hostname && whoami"`

---

# 0.2 非交互 SSH 密码认证

因为这是长程自动实验，不能假设实验过程中始终有人在终端手工输入密码。

首先检查：

`command -v sshpass`

如果 `sshpass` 已存在，可以通过环境变量进行非交互认证。

不要使用：

`sshpass -p <真实密码>`

因为这可能使密码出现在：

- command history；
- process arguments；
- Codex command log；
- experiment report。

优先使用环境变量方式。

例如：

`SSHPASS="$EDGE_SSH_PASSWORD" sshpass -e ssh test@100.119.106.3 "<remote-command>"`

进行 SCP 时同样可以：

`SSHPASS="$EDGE_SSH_PASSWORD" sshpass -e scp ...`

日志中必须将认证部分脱敏，例如记录：

`sshpass -e ssh test@100.119.106.3 "<command>"`

而不是记录 password。

如果 sshpass 不存在：

1. 先检查是否已经配置 SSH key，可以直接登录；
2. 如果 SSH key 可用，优先使用 key；
3. 如果确实需要 sshpass，并且安装不会破坏系统环境，可以使用 sudo 安装；
4. 安装行为和原因必须写入 environment / command log；
5. 绝对不能为了 SSH 登录去修改 CUDA、PyTorch、JetPack 等实验核心环境。

---

# 0.3 云边连接 Preflight Check

任何涉及 Cloud-Edge / Pure Edge 的实验正式运行之前，都必须执行一次 cloud-edge preflight。

至少检查：

## Cloud side

- hostname
- user
- GPU
- CUDA
- Python
- vLLM / project environment
- model availability
- LoRA availability

## Edge side

通过 SSH 检查：

`hostname`

`whoami`

`uname -a`

`nvidia-smi || true`

如果 Jetson 不使用标准 nvidia-smi，则使用适合 Jetson 的检查方式，例如：

`tegrastats`

同时检查：

`python3 --version`

以及实际实验依赖。

如果项目已有 Python virtualenv / conda environment，优先使用项目已有环境，不要擅自创建一个完全不同的运行环境。

---

# 0.4 Jetson 环境保护

Jetson 很可能具有特定 JetPack / CUDA / PyTorch 环境。

因此：

**禁止为了方便实验而擅自升级或降级 Jetson 的 JetPack、CUDA、cuDNN、PyTorch、系统驱动等核心组件。**

如果发现依赖不兼容：

先诊断。

必须回答：

1. 当前真实版本是什么？
2. 实验需要什么？
3. 是否真的不兼容？
4. 是否可以通过项目级 Python package 或代码兼容解决？
5. 是否必须修改系统环境？

除非实验绝对无法继续，否则不要修改底层系统栈。

涉及重大环境修改时，把问题记录为 blocker 或 environment issue，而不是直接破坏现有 Jetson 环境。

---

# 0.5 云边实验必须确认“真的跑在边侧”

Cloud-Edge 实验特别容易出现一种错误：

程序看起来执行成功，但所谓 Edge workload 实际仍然运行在 Cloud GPU。

因此所有 Pure Edge / Cloud-Edge 实验必须验证实际执行位置。

至少通过以下信息确认：

- cloud hostname；
- edge hostname；
- PID；
- GPU utilization；
- process information；
- execution log；
- request routing；
- LoRA 所在位置；
- model/component 所在位置。

需要能够回答：

**这一部分计算究竟在哪台机器执行？**

不能仅仅因为程序调用了 SSH 或设置了：

`mode=edge`

就认为计算已经运行在 Jetson。

正式数据必须包含足够的信息证明 execution placement。

---

# 0.6 云边网络异常处理

如果 SSH 或 cloud-edge connection 失败：

不要立即放弃实验。

按照：

Connectivity Failure
→ Diagnose
→ Fix
→ Validate
→ Retry

依次检查：

1. `100.119.106.3` 是否可达；
2. SSH 22 端口；
3. username；
4. authentication；
5. SSH host key；
6. VPN / Tailscale / network route；
7. remote machine 是否在线；
8. disk；
9. memory；
10. remote process。

如果出现：

`REMOTE HOST IDENTIFICATION HAS CHANGED`

不要直接执行危险的全局清理。

先确认目标确实仍然是：

`100.119.106.3`

然后只处理对应 host entry。

如果出现临时网络抖动：

允许有限次数 retry，并记录：

- retry count；
- failure timestamp；
- failure reason。

不要形成无限 reconnect loop。

---

# 0.7 云边实验日志

单独建立：

`logs/cloud_edge/`

至少保存：

`connectivity.log`

`edge_environment.log`

`network_measurement.log`

`remote_commands.log`

其中 remote command 可以记录，但必须进行 credential redaction。

例如：

正确：

`ssh test@100.119.106.3 "python3 benchmark.py ..."`

错误：

`sshpass -p REAL_PASSWORD ssh ...`

最终报告中不得出现任何 plaintext credential。

最终文档中只允许描述：

- Cloud sudo credential was provided through environment variable.
- Edge SSH credential was provided through environment variable.

不要记录真实密码。

---

# 0.8 权限问题处理原则

遇到：

`Permission denied`

不要立即：

`sudo chmod -R 777 ...`

必须先诊断：

- 当前 user；
- owner；
- group；
- permissions；
- 文件真正需要什么权限。

采用最小权限修改。

禁止为了省事递归执行：

`chmod -R 777 /home/...`

或者：

`chown -R` 大范围修改未知文件。

如果某个实验目录确实需要调整权限，只针对必要路径进行最小修改，并记录修改原因。

---

# 0.9 凭据安全规则

本任务已经获得使用相关机器的授权，但凭据仍然属于敏感信息。

因此：

**可以使用 credential，但不能传播 credential。**

任何过程中都禁止：

`echo "$LOCAL_SUDO_PASSWORD"`

`echo "$EDGE_SSH_PASSWORD"`

禁止把 credential 放入 Python source、shell source、JSON config、YAML config 或 experiment CSV。

当程序输出意外包含 credential 时：

立即从之后生成的报告和汇总日志中进行 redaction。

最终 Git diff 中必须检查：

是否误提交：

- password；
- credential；
- token；
- private key。

如果发现，移除 credential 后再继续。

---

# 0.10 Cloud-Edge Preflight 输出

在第一次云边实验前输出类似：

==================================================
CLOUD-EDGE PREFLIGHT
==================================================

Cloud:
Hostname:
GPU:
CUDA:
Project:
Status:

Edge:
Host: jetson-106-3
Address: 100.119.106.3
User: test
Hostname:
GPU:
CUDA:
Python:
Status:

SSH:
Authentication: PASS / FAIL
Connectivity: PASS / FAIL

Network:
RTT:
Bandwidth:
Status:

Experiment prerequisites:
Model: PASS / FAIL
LoRA: PASS / FAIL
Code: PASS / FAIL
Dependencies: PASS / FAIL

Overall:
READY / NOT READY

==================================================

只有关键 prerequisite 正确后才正式开始需要 cloud-edge 的 benchmark。

如果不满足条件，先诊断和修复。