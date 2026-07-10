# Provider-side Token-step Stale Curve（2026-07-01）

## 目的

在可控 token-step benchmark 中直接调用 `EdgeLoRAResidualProvider`，验证 N=1/2/4/8 对真实 Jetson provider RPC 和 TPOT proxy 的影响。

## 配置

| item | value |
|---|---|
| host | 100.119.106.3 |
| port | 9210 |
| steps | 32 |
| rows | 1 |
| in_features | 1024 |
| out_features | 4096 |
| rank | 24 |
| wire_dtype | int8 |
| codec_backend | torch_cuda |

## 结果

| N | real calls | reuse calls | reuse ratio | step mean | step p95 | real step p95 | reuse step p95 | provider RTT p95 | compute mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 0 | 0.000 | 178.56 ms | 59.86 ms | 59.86 ms | 0.00 ms | 58.18 ms | 0.45 ms |
| 2 | 16 | 16 | 0.500 | 31.52 ms | 59.56 ms | 73.76 ms | 0.25 ms | 58.17 ms | 0.47 ms |
| 4 | 8 | 24 | 0.750 | 16.75 ms | 59.52 ms | 96.47 ms | 0.25 ms | 58.09 ms | 0.47 ms |
| 8 | 4 | 28 | 0.875 | 9.32 ms | 59.26 ms | 107.65 ms | 0.23 ms | 58.02 ms | 0.44 ms |

## 读法

- `step p95` 是这个 token-step benchmark 的 TPOT proxy。
- `real calls` 是真正发到 Jetson worker 的 socket RPC。
- `reuse calls` 是 provider-side cached residual 复用，理论上不付远程 RTT。
- 这个实验比 OpenAI serving smoke 更接近 token-path TPOT，但仍是 controlled provider benchmark，不包含完整 vLLM scheduler/quality。
