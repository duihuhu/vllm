# Adapter-routed bucket cache TPOT 修复记录

日期：2026-07-01

## 背景

上一轮 adapter-routed provider/cache 已经允许同一 serving step 混合多个 LoRA
adapter，并在 provider 内按 token row 的 adapter identity 拆分请求。但高并发
`animals3` mixed workload 暴露两个问题：

- 多 adapter route 串行 RPC 时，TTFT 和 TPOT tail 被 provider roundtrip 放大。
- adapter->port 分流后虽然避免了同一个 Jetson worker 上的并发 socket timeout，
  但 warmed 复跑仍出现 p95 TPOT 378.71 ms、p99 TPOT 459.85 ms。

trace 显示 port-map 生效，但 cache 复用不足：

- meow/oink/woof 分别路由到 9210/9212/9213。
- cold trace 中 `stale_residual_reused=0`。
- warmed trace 中仍有多个 `shape_device_dtype_mismatch`。

## 修正

代码修正了两个点：

1. `VLLM_EDGE_LORA_ROUTE_PARALLELISM` 默认值从 `4` 改成 `1`。
   这样没有 adapter->port map 时不会默认并发打同一个 Jetson worker。需要并行
   route 的实验必须显式设置该环境变量。
2. scheduler prewarm 请求存在时，foreground provider request 仍按 row bucket
   发起，而不是绕过 bucket 只请求 exact shape。
   这样第一次 miss 会写入稳定的 128-row bucket cache，后续 17/20/46/110
   等不同 row shape 可以复用同一 bucket。

新增单测：

- `test_edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm`

远端 5090 targeted pytest：

```text
tests/lora/test_layers.py -k
  'edge_lora_provider_routes_mixed_adapter_rows or
   edge_lora_provider_routes_mixed_adapter_rows_in_parallel or
   edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm or
   edge_lora_provider_config_includes_codec_backend'

4 passed, 283 deselected
```

## 实验结果

实验配置：

- 5090 GPU3：Qwen3-0.6B OpenAI server，port 8016。
- Jetson：9210/9212/9213/9214 四个 qkv worker。
- workload：animals3 hot-cold，3 adapters，36 requests，request-rate 12，
  max-tokens 24。
- provider：layer0 qkv only，INT8 wire dtype，stale N=8，async refresh enabled，
  row bucket size 128。

| run | completed | mean TTFT | p95 TTFT | mean TPOT | p95 TPOT | p99 TPOT | throughput | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pre-fix routed portmap warmed | 36/36 | 9105.60 ms | 11065.29 ms | 61.71 ms | 378.71 ms | 459.85 ms | 3.09 req/s | 0.0 |
| bucketfix cold | 36/36 | 14411.93 ms | 15461.45 ms | 8.09 ms | 8.27 ms | 8.34 ms | 2.29 req/s | 0.0 |
| bucketfix warmed | 36/36 | 33.48 ms | 48.86 ms | 4.22 ms | 5.34 ms | 5.53 ms | 13.50 req/s | 1.0 |

## Trace 证据

bucketfix cold：

- trace rows：6
- routed rows：2
- nested reuse：1
- nonzero provider RTT：5
- 仍有 cold adapter bucket seed，因此 TTFT 很高。

bucketfix warmed：

- trace rows：65
- routed rows：21
- top-level reuse rows：44
- nested reuse rows：40
- nonzero provider RTT：0

这证明修复后的稳定 decode 阶段已经完全走 bucket/stale cache，不再同步等待
Jetson provider。

## 当前结论

- 本轮修复直接解决了 mixed-adapter warmed TPOT tail：p95 TPOT 从 378.71 ms
  降到 5.34 ms。
- adapter-routed + row bucket cache 的稳定态 TPOT 已经接近 single-adapter
  warmed 路径。
- cold TTFT 仍然很高，原因不是 decode TPOT，而是首次为多个 adapter 建立
  128-row bucket cache 时仍需要真实 provider roundtrip，并且请求会排队。

## 下一步

1. 把目标从 TPOT tail 转到 cold/admission TTFT：
   - 在请求进入 decode 前预热 hot adapter bucket；
   - prewarm 限速或低优先级，避免和 foreground 抢 Jetson；
   - 对 cold adapter admission 做排队或分批。
2. 补齐 oink/woof 的真实 edge qkv export，再把该实验从“系统性能压力测试”
   扩展为“性能 + 质量”同轮实验。
3. 若继续优化 TPOT，应优先做 grouped/fused encode 或 worker-side fused
   multi-adapter execution；但当前 warmed TPOT 已不是最主要瓶颈。

## Artifacts

- `openai_8016_bucketfix_portmap_mix_r12_t24_req36_20260701.json`
- `openai_8016_bucketfix_portmap_mix_warmed_r12_t24_req36_20260701.json`
- `openai_edge_8016_bucketfix_portmap_trace_20260701.jsonl`
