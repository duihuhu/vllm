# Gate 1 Network Floor Summary（2026-06-30）

这份 summary 把真实 qkv smoke 和 5090->Jetson 网络 RTT 放在一起看。结论是：当前 Gate 1 卡在网络/协议 floor，不是 LoRA compute。

## Key Numbers

| item | value |
|---|---:|
| Gate 1 threshold | 40.00 ms |
| 5090 -> Jetson overlay ping avg | 57.44 ms |
| qkv smoke mean residual | 57.54 ms |
| qkv smoke p95 residual | 57.71 ms |
| qkv compute mean | 0.49 ms |
| p95 - ping avg | 0.28 ms |
| p95 gap to 40 ms gate | 17.71 ms |
| compute / p95 | 0.85% |

## LAN Probe

| direction | target | result |
|---|---|---|
| 5090 -> Jetson LAN | 192.168.1.103:9210 | ping 0/3, tcp timeout |
| Jetson -> 5090 LAN | 192.168.31.55:22 | ping 0/3, tcp timeout |

## Conclusion

The measured qkv smoke p95 residual is essentially the same as the 5090->Jetson overlay ping RTT. Compute is below 1 ms. On the current 100.119.* path, Gate 1 <40 ms cannot be proven by kernel optimization alone; it needs a lower-latency network path or serving-level overlap/hiding.
