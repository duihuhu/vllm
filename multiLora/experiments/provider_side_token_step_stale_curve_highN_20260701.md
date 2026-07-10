# Provider-side Token-step Stale Curve（2026-07-01）

## 目的

在可控 token-step benchmark 中直接调用 `EdgeLoRAResidualProvider`，验证 N=1/2/4/8 对真实 Jetson provider RPC 和 TPOT proxy 的影响。

## 配置

| item | value |
|---|---|
| host | 100.119.106.3 |
| port | 9210 |
| steps | 64 |
| rows | 1 |
| in_features | 1024 |
| out_features | 4096 |
| rank | 24 |
| wire_dtype | int8 |
| codec_backend | torch_cuda |

## 结果

| N | real calls | reuse calls | reuse ratio | step mean | step p95 | real step p95 | reuse step p95 | provider RTT p95 | compute mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 56 | 0.875 | 67.70 ms | 59.19 ms | 2561.69 ms | 0.21 ms | 59.19 ms | 0.47 ms |
| 16 | 4 | 60 | 0.938 | 4.74 ms | 50.36 ms | 107.66 ms | 0.20 ms | 58.15 ms | 0.47 ms |
| 32 | 2 | 62 | 0.969 | 2.88 ms | 0.20 ms | 113.12 ms | 0.17 ms | 57.80 ms | 0.45 ms |

## 读法

- `step p95` 是这个 token-step benchmark 的 TPOT proxy。
- `real calls` 是真正发到 Jetson worker 的 socket RPC。
- `reuse calls` 是 provider-side cached residual 复用，理论上不付远程 RTT。
- 这个实验比 OpenAI serving smoke 更接近 token-path TPOT，但仍是 controlled provider benchmark，不包含完整 vLLM scheduler/quality。
