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
