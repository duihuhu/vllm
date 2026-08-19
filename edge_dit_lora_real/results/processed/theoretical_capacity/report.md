# Z-Image-Turbo LoRA 容量、云边卸载与收益分析

## 核心答案

- [实测] 本地只有 **2 个独立真实 LoRA**，不能把 30/100/300/1000 个逻辑 ID 称作真实 LoRA。
- [实测] median/p95 驻留为 **232.58/295.79 MiB**。
- [估算] 单张 5090 可缓存 median/p95 **31/24 个**。
- [估算] 两 LoRA 卸载净释放 **0.376 GiB**，多 1 个 median cache 位，但多 0 个 1024 请求槽位。
- [现有summary+估算] fused Remote-LoRA 为 **136.05 GiB/request**，9 Gbps 下约 **130.16 s**，不满足 60 s SLO。
- [估算] 固定 600 秒 4 卡计费均为 **0.666667 GPU-hour**，不能声称节省租赁费。

## 表 A：真实 LoRA 清单

| LoRA 名称 | rank | target modules | 文件 MiB | BF16 tensor MiB | 实测驻留 MiB | 数据来源 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| z-image-turbo-flow-dpo | LoKr | 240 | 161.83 | 161.75 | 162.34 | measured |
| zimage_distill_patch | 32 | 238 | 302.87 | 151.41 | 302.81 | measured |

## 表 B：缓存容量

| 设备/放置方式 | 可用池 GiB | median | p95 | 理论/校准 | 限制 |
| --- | ---: | ---: | ---: | --- | --- |
| rtx5090_single | 7.13 | 31 | 24 | measured | 独立显存/统一内存保留 |
| rtx5090_cluster_replicated | 7.13 | 31 | 24 | measured | 独立显存/统一内存保留 |
| rtx5090_cluster_sharded | 7.13 | 124 | 96 | measured | 独立显存/统一内存保留 |
| jetson_adapter_only | 47.60 | 209 | 164 | assumed | 独立显存/统一内存保留 |
| jetson_full_model | 29.60 | 130 | 102 | estimated | 独立显存/统一内存保留 |

## 表 C：服务和吞吐

| 模式 | C_max | P50 s | P95 s | req/s | 600 s 完成数 | 相对纯云增量 | 瓶颈 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| pure_cloud | 8 | 3.066 | 3.066 | 1.30451 | 782 | +0 | cloud compute |
| hybrid_remote_lora_naive | 0 | 159.410 | 159.410 | 0.00648 | 3 | -779 | network |
| hybrid_remote_lora_fused | 0 | 133.226 | 133.226 | 0.00770 | 4 | -778 | network |
| hybrid_whole_request_routing | NOT MEASURED | 60.004 | 60.004 | 1.32117 | 792 | +10 | edge full-model blocked |

## 表 D：Remote-LoRA 通信

| 实现 | 每请求 GiB | RPC 数 | 序列化+RTT s | RTT 计入 | 网络上限 req/s | 是否可行 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| hybrid_remote_lora_naive | 161.56 | 2142 | 156.35 | 是 | 0.006485 | 否 |
| hybrid_remote_lora_fused | 136.05 | 306 | 130.16 | 是 | 0.007701 | 否 |

## 表 E：10 请求成本与能耗

| 模式 | active GPU-h | occupied GPU-h | billable GPU-h | Jetson h | 能耗 kWh | 弹性费用 ¥ | 固定费用 ¥ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pure_cloud | 0.008517 | 0.008517 | 0.666667 | 0.000000 | 0.005877 | 0.0681 | 5.3333 |
| hybrid_remote_lora_naive | 0.007478 | 0.442806 | 0.666667 | 0.001034 | 0.305598 | 3.5430 | 5.3339 |
| hybrid_remote_lora_fused | 0.007478 | 0.370073 | 0.666667 | 0.001034 | 0.255412 | 2.9611 | 5.3339 |
| hybrid_whole_request_routing | 0.008517 | 0.008517 | 0.666667 | 0.000000 | 0.005877 | 0.0681 | 5.3333 |

## 表 F：显存释放与用途

| 模式 | gross GiB | net GiB | cache-first 多 LoRA | concurrency-first 多请求槽位 | balanced 收益 | quality-first |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| two-real-LoRA offload | 0.454 | 0.376 | 1 | 0 | 0 cache + 0 request | blocked by memory calibration |

## 表 G：收益空间定位

| 收益来源 | Pure-Cloud | Hybrid | 绝对变化 | 百分比 | 是否正收益 | 主要限制 | 数据来源 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| cache hit@1000 | 0.45196 | 0.59786 | +0.14591 | +32.28% | 是 | capacity | mixed |
| cold miss@1000 | 154 | 113 | -41 | -26.62% | 是 | capacity | mixed |
| concurrency slots | 0 | 0 | +0 | +0.00% | 否 | VRAM | mixed |
| completed 600s | 782 | 4 | -778 | -99.49% | 否 | network | mixed |
| P95 s | 3.0663 | 133.23 | +130.16 | +4244.87% | 否 | network | mixed |
| GPU-hour | 0.0085175 | 0.37007 | +0.36156 | +4244.87% | 否 | sync wait | mixed |
| J/request | 2115.7 | 91948 | +89833 | +4245.92% | 否 | sync wait | mixed |
| cost/request | 0.006814 | 0.29611 | +0.2893 | +4245.63% | 否 | sync wait | mixed |

## 表 H：请求能力矩阵摘要

| 模式 | 可执行请求 | 最高可行分辨率/batch | 可满足的 SLO | 不可执行请求 | 限制原因 |
| --- | --- | --- | --- | --- | --- |
| pure_cloud | warm/no LoRA | sensitivity matrix | ≤60 s rows | stacked multi-LoRA/OOM rows | framework or VRAM |
| Hybrid-Remote-LoRA | none under 60 s at 1024 | n/a | no | full requests | network |
| Whole-request routing | sensitivity only | blocked | unknown | validated edge full-model requests | framework/runtime blocked |

## 表 I：技术点清单

详见 `technical_points.md`，共 18 项，每项含脚本和结果证据。

## 直接结论

1. 本地确认 2 个独立真实 LoRA；median 驻留 232.58 MiB，p95 295.79 MiB。
2. 单张 5090 理论缓存 median/p95 为 31/24 个。
3. 4 卡复制仍是 31 个不同 LoRA，分片为 124 个。
4. Jetson adapter-only/full-model 敏感性容量为 209/130 个 median LoRA。
5. 两真实 LoRA 卸载 gross 0.454 GiB、net 0.376 GiB，只增加 1 个 cache 位和 0 个 1024 请求槽位。
6. Fused Remote-LoRA 每请求 136.05 GiB，9 Gbps 下通信下界 130.16 s。
7. 实测当前链路下 fused 通信需约 384.4 小时/请求，因此不可行。
8. 固定 4 卡、600 秒计费时所有模式均为 0.666667 GPU-hour，不存在租赁 GPU-hour 节省。
9. Whole-request routing 仅在 Jetson 完整模型可运行时可能增加吞吐，目前只能作为 30/60/120/240 秒敏感性结论。
10. 当前主要收益空间是扩大 LoRA catalog cache，而不是增加并发、降低延迟或节省成本能耗。

## 实测、估算与阻塞

- 实测/现有 summary：两个真实 LoRA、GPU resident bytes、加载时间、1024 请求 breakdown、hook 通信字节、真实单模块 Jetson RPC、真实 TCP goodput。
- 实测校准：正式 Docker/Conda 环境已测完整模型常驻显存及 512/768/1024 峰值增量。
- 估算：Jetson LoRA runtime 保留量、Jetson 完整模型容量、功耗上界、whole-request routing。
- 阻塞：Jetson 完整 Z-Image 模型、Jetson tegrastats 积分及 DP4/TP2DP2/TP4 serving 验证；实际可用 Python 路径已按用户确认接受。
