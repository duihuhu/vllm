# Gate 2 Serving Overlap / Batch Scheduler Target（2026-06-30）

## 结论

当前真实 qkv provider p95 residual 是 57.71 ms，几乎等于 5090->Jetson overlay ping 57.44 ms；compute mean 只有 0.49 ms。因此这 57 ms 不能主要靠 CUDA kernel 继续压，而要靠 serving overlap/batch scheduler 把它从 critical path 里隐藏掉。

## 需要隐藏多少

| effective residual target | need hidden | hidden fraction | visible fraction | projected e2e wins | projected TPOT wins |
|---:|---:|---:|---:|---:|---:|
| 40.00 ms | 17.71 ms | 30.7% | 69.3% | 16/48 | 3/48 |
| 20.00 ms | 37.71 ms | 65.3% | 34.7% | 47/48 | 15/48 |
| 10.00 ms | 47.71 ms | 82.7% | 17.3% | 48/48 | 19/48 |

## Scheduler 设计

核心模型是：`visible_wait_ms = max(0, provider_ready_ms - need_time_ms)`。也就是说，provider 原始 RTT 可以仍然是 57 ms，只要它在 request queue、prefill、前一 token decode 或其他 request batch 执行期间提前完成，真正进入 TTFT/TPOT 的就只有剩余等待。

- request 进入 serving queue 或 adapter/cache decision 可用时就异步发 provider prefetch。
- decode 阶段提前发下一 token/layer/module 的 residual future，而不是等 layer 阻塞时才发。
- 按 `(adapter, module, precision, shape)` 合并 compatible provider calls。
- 对每个 request/provider call 维护 future cache；ready 时可见等待为 0，未 ready 时只等尾巴。

## 验收字段

后续 measured overlap trace 至少要记录：

- `provider_start_ms`
- `provider_ready_ms`
- `need_time_ms`
- `provider_wait_ms`
- `provider_raw_roundtrip_ms`
- `provider_hidden_ms`
- `provider_hidden_fraction`
- `provider_batch_size`
- `adapter_id`
- `module_name`
- `token_index`

Gate 2 pass condition：`p95(provider_wait_ms) <= 20 ms`。

`multi_adapter_request_rate_benchmark.py` 已新增 `--edge-overlap-ttft-lead-ms` / `--edge-overlap-tpot-lead-ms`，用于在实验层把 raw provider residual 与 visible residual wait 分开记录。

## 与旧 grouped/coalesced 目标的关系

| anchor | raw RTT | target | required hidden |
|---|---:|---:|---:|
| b8_grouped_mean | 71.45 ms | 20.00 ms | 72.0% |
| b8_grouped_mean | 71.45 ms | 10.00 ms | 86.0% |
| b16_grouped_p95 | 131.26 ms | 20.00 ms | 84.8% |
| b16_grouped_p95 | 131.26 ms | 10.00 ms | 92.4% |

## Sources

- `multiLora/experiments/gate1_network_floor_summary_20260630.json`
- `multiLora/experiments/residual_gate_sensitivity_20260630.json`
- `multiLora/experiments/e2e_residual_budget_a50a100_20260630.json`
- `multiLora/experiments/coalesced_overlap_target_20260630.json`
- `multiLora/experiments/multi_adapter_request_rate_benchmark.py`
