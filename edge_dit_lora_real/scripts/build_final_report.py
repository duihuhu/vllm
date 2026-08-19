#!/usr/bin/env python3
"""Generate the evidence-bounded final experiment report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--experiment6", type=Path, required=True)
    parser.add_argument("--internal-latency", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    environment = json.loads(args.environment.read_text(encoding="utf-8"))
    json.loads(args.experiment6.read_text(encoding="utf-8"))
    internal = json.loads(args.internal_latency.read_text(encoding="utf-8"))
    cloud = environment["cloud"]
    edge = environment["edge"]
    network = internal["network_baseline"]
    small_rpc = internal["small_payload_framed_rpc_baseline"]
    rpc = internal["large_tensor_payload_aware_rpc"]
    scenarios = internal["latency_scenarios"]
    smoke = internal["runtime_signature_evidence"]
    input_tensor = smoke["input_tensor"]
    scenario_a_latency = scenarios["scenario_a_assumed"][
        "edge_added_latency_ms_per_rpc"
    ]
    scenario_b_latency = scenarios["scenario_b_assumed"][
        "edge_added_latency_ms_per_rpc"
    ]
    measured_scenario = scenarios["measured_large_tensor_payload_aware_rpc"]
    scenario_table = "\n".join(
        (
            "| Scenario A assumption | `[Estimated]` | 0.200 | "
            f"{scenario_a_latency:.3f} | fixed communication assumption |",
            "| Scenario B assumption | `[Estimated]` | 2.000 | "
            f"{scenario_b_latency:.3f} | fixed communication assumption |",
            "| Small-payload framed RPC | `[Measured]` | N/A | "
            f"{small_rpc['comparison_mean_full_framed_rpc_ms']:.3f} | "
            "1 B/64 B/1 KiB application RPC baseline |",
            "| 60 MiB round-trip tensor RPC | `[Measured]` | N/A | "
            f"{rpc['full_rpc_mean_ms']:.3f} | payload-aware full RPC |",
        )
    )

    transport_lines = []
    for row in internal["full_worker_transport"]:
        payload_mib = row["payload_bytes"] / 1024 / 1024
        transport_lines.append(
            f"| {payload_mib:.0f} MiB | {row['success_count']}/"
            f"{row['measured_run_count']} | {row['mean_elapsed_ms']:.3f} | "
            f"{row['p95_elapsed_ms']:.3f} | "
            f"{row['mean_payload_goodput_mbps']:.3f} |"
        )
    transport_table = "\n".join(transport_lines)

    text = f"""# Z-Image-Turbo Multi-LoRA Cloud–Edge Serving Final Report

更新时间：2026-08-13。除非明确标记为 `[Estimated]`、`[Theoretical]` 或
`[Simulated]`，本文数字均为 `[Measured]`。

## Executive Conclusion

- `[Measured]` 31 个真实 rank-32 LoRA GPU slots 相比 1 个 slot 增加
  `5,812,174,848 B` allocated HBM；在 batch=5 时，Offload-Equivalent 相比
  All-Cloud 减少约 `6,431,129,600 B` peak HBM。
- `[Measured]` 释放 HBM 没有增加稳定实际 batch：
  `B_max_all_cloud = 5`，`B_max_offload_equivalent = 5`，slot gain 为 `0`。
- `[Measured]` 真实 1024×1024 forward 捕获到一个远程 LoRA activation：
  `{input_tensor['shape']}`，BF16，单向
  `{input_tensor['bytes']:,} B`。单模块有界 smoke 成功，但不是完整
  238-module offload。
- `[Measured]` 内网 ICMP RTT 均值为
  `{network['icmp_rtt']['mean_ms']:.3f} ms`，到 Edge SSH 端口的 TCP connect
  均值为 `{network['tcp_connect_to_edge_ssh']['mean_ms']:.3f} ms`。
- `[Measured]` 小载荷完整 framed RPC 基线均值为
  `{small_rpc['comparison_mean_full_framed_rpc_ms']:.3f} ms`，P95 为
  `{small_rpc['comparison_p95_full_framed_rpc_ms']:.3f} ms`。
- `[Measured]` 对同一模块和 `4096×3840` shape 的 10 次串行 profile RPC，
  约 60 MiB 往返载荷的完整 RPC 均值为 `{rpc['full_rpc_mean_ms']:.3f} ms`，
  P95 为 `{rpc['full_rpc_p95_ms']:.3f} ms`；Edge GEMM 仅
  `{rpc['edge_gemm_mean_ms']:.3f} ms`。
- 更正：此前把约 `5.59 s` 标成固定 `T_comm` 是命名错误。该值包含大载荷
  codec、SSH 传输、framing、等待和 Edge 服务，不能代表内网基础时延。
- `[Estimated]` 计划场景 A/B 的单 RPC edge-added latency 分别为
  `{scenario_a_latency:.3f} ms` 和 `{scenario_b_latency:.3f} ms`；当前实测
  路径分别慢约
  `{measured_scenario['ratio_vs_scenario_a_edge_added']:.1f}×`
  和
  `{measured_scenario['ratio_vs_scenario_b_edge_added']:.1f}×`。
- 结论：当前配置同时满足“容量收益为 0”与“真实通信代价远高于假设”。
  因此不支持 Cloud–Edge serving 净收益；按既定 Phase gate，不继续完整
  238-module E2E。

## Environment

- `[Measured]` Cloud container/environment：`vllm-adapter` /
  `{cloud['environment']}`，Python `{cloud['python_path']}`。
- `[Measured]` Cloud 可见 `{cloud['gpu_count']}` 张 RTX 5090；模型路径
  `{cloud['model_path']}`，存在状态 `{cloud['model_exists']}`。
- `[Measured]` Edge host `{edge['hostname']}`，项目 `{edge['project_path']}`，
  GPU `{edge['gpus'][0]['name']}`。
- `[Measured]` Cloud 入口为 `xuliangliang@10.195.42.78:2227`；Edge 声明入口
  为 `jetson@10.204.109.116:80`，但 `jetson` 账号不可验证。实际可用账号是
  `test`，正式数据路径为 Cloud Docker → host gateway → SSH tunnel → Edge
  localhost worker。
- 环境持续出现 vLLM `0.2.4.dev...` 与 vLLM-Omni `0.26.1.dev...` major/minor
  mismatch warning；结果保留，但这是复现风险。

## Experiment 1 — HBM Characterization

真实 238-module、rank-32 adapter 的 batch=1 常驻曲线：

| GPU slots | allocated after preload (B) | batch=1 peak (B) |
| ---: | ---: | ---: |
| 1 | 20,813,393,408 | 21,444,578,304 |
| 2 | 21,038,427,648 | 21,669,219,328 |
| 8 | 22,158,339,584 | 22,789,917,696 |
| 16 | 23,677,988,352 | 24,309,566,464 |
| 24 | 25,290,567,168 | 25,923,062,784 |
| 31 | 26,625,568,256 | 27,257,539,584 |

`[Measured] M_LoRA` 从 slot 1 到 slot 31 的 allocated 增量为
`5,812,174,848 B`。这些 slots 已真实 preload，但正常 diffusion forward
仍使用 slot 0，不能声称实现了 per-request 多 adapter routing。

## Experiment 2 — HBM to B_max

条件：1024×1024、8 denoise steps、2 warmup + 5 measured，并由真实 DiT
telemetry 验证 actual batch。

| Mode | Resident GPU LoRA | Stable B_max | Batch 6 | Batch 8 |
| --- | ---: | ---: | --- | --- |
| All-Cloud | 31 | 5 | engine failure | CUDA OOM |
| Offload-Equivalent memory-only | 0 | 5 | worker/engine death | NOT RUN |

- `[Measured]` All-Cloud batch=5 peak：`29,794,350,080 B`，throughput
  `0.3442 images/s`。
- `[Measured]` Offload batch=5 peak：`23,363,220,480 B`，throughput
  `0.4003 images/s`。
- `[Measured]` peak HBM 降低 `6,431,129,600 B`，但 `ΔB_measured = 0`。
- All-Cloud batch=8 明确申请 `640 MiB` 时 CUDA OOM；Offload batch=6 只有
  worker/engine death，保留为框架/环境稳定性边界，不重标为 OOM。

## Experiments 3–5 — Phase Gate

由于 `B_max` 未提升，既定计划要求暂停后续容量收益链条：

- `C_peak`：`NOT MEASURED`。
- DP4 / TP2DP2 / TP4：`NOT MEASURED`。
- warm/cold 全矩阵：`NOT MEASURED`。
- 这些缺失项是 Phase gate 的结果，不用估算或历史模拟替代。

## Experiment 6 — Internal-IP Real Latency

### Path and Validation

- Cloud advertised SSH endpoint：`xuliangliang@10.195.42.78:2227`。
- Edge advertised SSH endpoint：`jetson@10.204.109.116:80`；账号不可验证。
- Edge verified SSH endpoint：`test@10.204.109.116:80`。
- Cloud Docker endpoints：`172.17.0.1:19262` 和 `172.17.0.1:19263`。
- Edge workers：`127.0.0.1:9262` 和 `127.0.0.1:9263`。
- `10.204.109.116:80` 不是裸 worker 端口；测量包含 SSH 加密、
  端口转发、
  Python framing/codec 与 TCP 行为。
- `[Measured]` 10/10 串行 profile RPC 成功，无 OOM、worker crash、request
  failure 或 instrumentation error。

### Network and Small-RPC Baselines

- `[Measured]` ICMP：20/20，0% loss，mean
  `{network['icmp_rtt']['mean_ms']:.3f} ms`。
- `[Measured]` TCP connect：30 次，mean
  `{network['tcp_connect_to_edge_ssh']['mean_ms']:.3f} ms`，P95
  `{network['tcp_connect_to_edge_ssh']['p95_ms']:.3f} ms`。
- `[Measured]` 1 B/64 B/1 KiB framed RPC 共
  `{small_rpc['comparison_sample_count']}` 次，mean
  `{small_rpc['comparison_mean_full_framed_rpc_ms']:.3f} ms`，P95
  `{small_rpc['comparison_p95_full_framed_rpc_ms']:.3f} ms`。

### Runtime Signature and Bounded Smoke

- `[Measured]` 请求：1024×1024、actual batch=1、1 inference step。
- `[Measured]` module：`{smoke['module_name']}`。
- `[Measured]` tensor：`{smoke['input_tensor']['tensor_signature']}`，单向
  `{smoke['input_tensor']['bytes']:,} B`，返回 residual 同 shape/bytes。
- `[Measured]` 远程调用次数：`{smoke['measured_remote_calls']}`；
  provider
  round trip `{smoke['provider_roundtrip_ms']:.3f} ms`，完整 hook invocation
  `{smoke['invocation_elapsed_ms']:.3f} ms`。
- 这是一个真实模块的有界 E2E smoke，不是 238 个模块或完整 LoRA
  request。

### Scenario Comparison

| Case | Provenance | Assumed T_comm (ms) | Observed/derived total (ms) | Meaning |
| --- | --- | ---: | ---: | --- |
{scenario_table}

Profile RPC 使用 FP16 wire tensor；runtime smoke 捕获的是同 shape 的 BF16
activation。该差异已保留，未将两者伪装为完全相同精度。

### Full-Worker Framed Transport

| Payload | Success | Mean elapsed (ms) | P95 elapsed (ms) | Send goodput (Mbps) |
| ---: | ---: | ---: | ---: | ---: |
{transport_table}

所有 1/4/16/30 MiB 测量均为 Docker `vllm-env` 到真实 Edge worker，每个大小
1 warmup + 3 measured，12/12 measured runs 成功。

## Final Decision

- `[Measured]` Slot gain：`0`。
- `[Measured]` 内网基础 RTT 是毫秒级，不是 `5.589 s`。
- `[Measured]` 当前约 60 MiB 往返 activation 的完整 RPC：约
  `{rpc['full_rpc_mean_ms'] / 1000:.3f} s/RPC`；这不是固定 `T_comm`。
- `[Estimated]` 计划假设：`0.200 ms/RPC` 或 `2.000 ms/RPC`。
- 完整 full-request RPC count：`NOT MEASURED`；不能用单模块 smoke
  外推完整请求。
- 即使只看一个远程模块，当前通信已占秒级；叠加零容量收益后
  没有 break-even
  空间。
- 因此当前结论为：**核心假设在测试配置下被否定；完整
  Cloud–Edge E2E 不执行。**

## Remaining Improvements

1. 实现 per-request 多 adapter GPU-slot routing 后，再评估 mixed Multi-LoRA。
2. 将 Edge worker 从串行服务改为有界并发或批量 GEMM；重测排队与吞吐。
3. 开放 Edge worker 内网 TCP 端口后，对比裸 TCP 与 SSH tunnel；当前外部只能
   访问 SSH `:80`，不能直连 `:9262/:9263`。
4. 对全部真实 runtime tensor signatures 和多分辨率逐项 benchmark。
5. 对齐 vLLM 与 vLLM-Omni 版本后重跑稳定性边界。

## Primary Artifacts

- Environment：`results/summary/environment.json`。
- HBM/B_max 交接与原始路径：`docs/codex_experiment_handoff_20260812.md`。
- Runtime smoke：`{smoke['source']}`。
- Serial profile RPC：`{rpc['source']}`。
- Internal-IP summary：`results/summary/internal_ip_measured_latency_20260812.json`。
- Network baseline：`results/internal_ip_recheck_20260813/network_baseline.json`。
- Small framed RPC：`results/measured_20260813/network/`
  `internal_ip_small_frame_docker_20260813T022904Z/`。
- Transport：`results/measured_20260812/network/`
  `internal_ssh_full_worker_docker_20260812T112805Z/`。
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
