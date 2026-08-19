# 内网 IP Cloud–Edge 实测延迟更正结论（2026-08-13）

## 直接结论

是的，原报告把 `5590.633 ms/RPC` 写成固定或纯 `T_comm` 是不正确的命名。
这不表示实验没有经过内网：链路确实使用了 Cloud 侧
`10.195.42.78` 到 Edge 侧 `10.204.109.116:80` 的内部路径，但
`5590.633 ms` 测量的是一次约 60 MiB 往返载荷的**完整应用 RPC**，不是内网
基础 RTT。

重新分层后的真实数据如下：

| Measurement | Provenance | Mean | P95 | Meaning |
| --- | --- | ---: | ---: | --- |
| ICMP RTT | `[Measured]` | 1.868 ms | N/A | 无应用 payload 的 L3 往返 |
| TCP connect to Edge SSH `:80` | `[Measured]` | 3.007 ms | 3.361 ms | TCP 三次握手 |
| 1 B/64 B/1 KiB framed RPC | `[Measured]` | 6.727 ms | 7.104 ms | 小载荷完整应用 RPC |
| 60 MiB round-trip tensor RPC | `[Measured]` | 5590.633 ms | 5644.223 ms | 大载荷、codec、SSH、Edge 服务的完整 RPC |

因此，**内网自身是毫秒级**；秒级结果来自约 30 MiB activation 上行和约
30 MiB residual 下行，以及 Cloud codec、SSH forwarding、framing、等待、Edge
decode/GEMM/encode 和同步开销。

## 端点与真实路径

- Cloud 声明 SSH endpoint：`xuliangliang@10.195.42.78:2227`。
- Edge 声明 SSH endpoint：`jetson@10.204.109.116:80`。
- `jetson` 账号无法用已有凭据验证，且通过可用 Edge 登录未发现该账号。
- 实际可用 Edge 账号：`test@10.204.109.116:80`。
- Edge 登录观测到 SSH client address 为 `10.195.42.78`，证明通信从用户指定的
  Cloud 内网入口发起。
- `10.204.109.116:9262` 和 `:9263` 当前不能从 Cloud 直接访问，因此真实 worker
  数据面使用 SSH port forwarding 到 Edge localhost worker。

```text
Cloud Docker 172.17.0.1:19262 / 19263
  -> Cloud host SSH tunnel
  -> 10.195.42.78 -> 10.204.109.116:80
  -> Edge 127.0.0.1:9262 / 9263
```

此路径是内网 SSH 隧道上的 TCP framed RPC。它不是裸 worker TCP，因此应用 RPC
包含 SSH 加密和转发开销。

## 大张量 RPC 的正确解释

10 次串行 profile RPC 均成功，请求使用真实 forward 捕获的模块与 shape：

- module：`noise_refiner.0.attention.to_out.0`；
- shape：`4096 × 3840`；
- wire precision：FP16；
- mean round-trip framed bytes：`62,915,082.3 B`；
- full RPC mean：`5590.633 ms`；
- full RPC P95：`5644.223 ms`；
- Edge GEMM mean：`2.002 ms`；
- Edge decode + GEMM + encode mean：`23.929 ms`；
- full RPC minus Edge service：`5566.704 ms`。

最后一项包含 Cloud codec、SSH payload transfer、framing、response wait 和同步，
仍然是 payload-aware overhead，不能改名为纯网络 RTT 或固定 `T_comm`。

## 与既定场景的关系

计划中的两个值仍是敏感性分析假设，不是这条真实链路的测量结果：

| Case | Provenance | Assumed T_comm | Derived edge-added |
| --- | --- | ---: | ---: |
| Scenario A | `[Estimated]` | 0.200 ms/RPC | 2.202 ms/RPC |
| Scenario B | `[Estimated]` | 2.000 ms/RPC | 4.002 ms/RPC |

真实测量不能压缩成一个与 payload 无关的 `T_comm`。应使用实验计划给出的分解：

```text
T_comm = serialization + RTT + payload/effective_bandwidth
       + deserialization + synchronization
```

## 实验决策是否变化

更正命名不改变容量 gate：

- `[Measured] B_max_all_cloud = 5`；
- `[Measured] B_max_offload_equivalent = 5`；
- `[Measured] slot gain = 0`。

大 activation offload 仍不实用，但原因应表述为**大 payload 传输和协议栈开销**，
而不是“内网 RTT 为 5.59 秒”。由于容量收益为零，按既定计划仍不执行完整
238-module Cloud–Edge E2E。

## 自检与原始结果

- ICMP：20 packets，0% loss。
- TCP connect：30 samples。
- 小帧 RPC：每个 payload 5 warmups + 30 measured，全部成功。
- 大张量 RPC：10/10 成功，无 OOM、worker crash、request failure 或
  instrumentation error。
- 网络基线：`results/internal_ip_recheck_20260813/network_baseline.json`。
- 小帧 RPC：`results/measured_20260813/network/`
  `internal_ip_small_frame_docker_20260813T022904Z/`。
- 大张量 RPC：`results/raw/final_real/20260812T114115Z/measurements.json`。
- 机器可读汇总：`results/summary/internal_ip_measured_latency_20260812.json`。
- Experiment 6 summary：`results/summary/experiment6_real_rpc_20260812.json`。
- 最终报告：`results/summary/final_report.md`。
