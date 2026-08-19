**Checkpoint**

当前没有完成 1–5 全部闭环，但已经把初始化、环境取证、Exp1 脚手架和真实 smoke 跑起来了，状态已落盘到 [PROGRESS.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/PROGRESS.md) 和 [environment_report.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/environment_report.md)。

**Status**

- Experiment 1: `PARTIAL`
- Experiment 2: `BLOCKED`
- Experiment 3: `BLOCKED`
- Experiment 4: `BLOCKED`
- Experiment 5: `BLOCKED`

**Most Important Findings**

- 2026-08-09 的正式 Cloud 环境已确认是 `vllm-adapter` + `vllm-env`，项目 mount 为 `/workspace/edge_dit_lora_real`，模型 mount 为 `/data/models/Tongyi-MAI--Z-Image-Turbo`。
- 两个真实 adapter 不对称：`zimage_distill_patch` 是标准 `lora_A/lora_B`，但 `z-image-turbo-flow-dpo` 实际是 `LoKr`，不是普通 LoRA。这已经记录在 [design_changes.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/design_changes.md)。
- Cloud 真实 runtime 有两个 blocker。第一，`vllm_omni.entrypoints.openai.api_server` 因缺少 `vllm.entrypoints.scale_out` 无法导入。第二，直接 `Omni(model=...)` 虽能启动并加载模型，但 worker 初始化被一个错误的静态 LoRA 路径 `/mnt/ssd/cyn/...` 污染，导致 orchestrator 失败。这些已记录在 [error_history.md](/home/hucc/cyn/vllm/edge_dit_lora_real/logs/errors/error_history.md)。
- 真实单卡 Cloud 初始化时，attention backend 已观测到是 `CUDNN_ATTN`。
- Exp1 smoke 已生成真实 raw/processed 数据。adapter load 标定显示：
  - `flow-dpo` payload 约 `169.7 MB`，H2D 约 `65 ms`
  - `distill_patch` payload 约 `317.6 MB`，H2D 约 `105 ms`

**Implemented**

已新增并落盘：

- [prepare_adapter_catalog.py](/home/hucc/cyn/vllm/edge_dit_lora_real/scripts/prepare_adapter_catalog.py)
- [measure_adapter_load.py](/home/hucc/cyn/vllm/edge_dit_lora_real/scripts/measure_adapter_load.py)
- [run_experiment1.py](/home/hucc/cyn/vllm/edge_dit_lora_real/scripts/run_experiment1.py)
- [plot_experiment1.py](/home/hucc/cyn/vllm/edge_dit_lora_real/analysis/plot_experiment1.py)
- [measure_single_request_baseline.py](/home/hucc/cyn/vllm/edge_dit_lora_real/scripts/measure_single_request_baseline.py)

文档与日志：

- [experiment_plan.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/experiment_plan.md)
- [existing_code_audit.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/existing_code_audit.md)
- [environment_report.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/environment_report.md)
- [PROGRESS.md](/home/hucc/cyn/vllm/edge_dit_lora_real/docs/PROGRESS.md)
- [error_history.md](/home/hucc/cyn/vllm/edge_dit_lora_real/logs/errors/error_history.md)

**Artifacts**

当前已生成：

- [lora_manifest.json](/home/hucc/cyn/vllm/edge_dit_lora_real/results/processed/lora_manifest.json)
- [adapter_load_measurements.json](/home/hucc/cyn/vllm/edge_dit_lora_real/results/processed/adapter_load_measurements.json)
- [experiment1_summary.json](/home/hucc/cyn/vllm/edge_dit_lora_real/results/processed/experiment1_summary.json)
- [Exp1 raw dir](/home/hucc/cyn/vllm/edge_dit_lora_real/results/raw/exp1)

**Why Not Complete Yet**

主要不是代码没写出来，而是正式运行环境存在真实 blocker：

- Jetson 认证链路还没打通。
- Cloud `vllm_omni` 在线入口损坏。
- Cloud 直接离线 `Omni` 路径被错误的静态 LoRA Edge 路径污染，导致无法完成真实单请求 baseline，因此 Exp2–4 的正式执行暂时被卡住。

下一步应先修 Cloud static LoRA path contamination，然后重跑 `measure_single_request_baseline.py`，把 Exp1 的 `warm_single_request` 从真实测量值锚定，再做 Exp1 正式 sweep 和出图。