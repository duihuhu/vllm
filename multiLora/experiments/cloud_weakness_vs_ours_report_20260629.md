# Our vs All-cloud 最终目标与当前证据（2026-06-29）

## 1. 最终目标

最终目标不是证明 Jetson 比 5090 算得快，而是证明：

> 通过 partial placement、mixed precision wire、adapter cache、multi-request batching 和 scheduler，hybrid edge-owned LoRA 可以在多 adapter serving 场景中逼近甚至超过 all-cloud 的端到端性能，同时保留 edge-owned adapter 的隐私和部署优势。

这里需要区分两个 all-cloud baseline：

| baseline | 含义 | 用途 |
|---|---|---|
| all-cloud unlimited hot cache | 所有 adapter 都常驻 5090/云端显存 | 理想性能上界，our 应尽量逼近 |
| all-cloud cache-limited LRU | 云端只能缓存部分 adapter，miss 时要加载/传输 adapter | 真实多租户、多 adapter 弱点场景，our 应争取超过 |

因此最终 claim 不能写成“our 在所有情况下都比 cloud 快”。更准确的写法是：

1. 当 cloud 已经拥有无限 hot adapter cache 时，它仍然是 raw latency 上界。
2. 当 adapter 数量变多、云端 adapter cache 受限、请求出现 hot/cold switching 时，all-cloud 会付出 adapter residency、load/transfer、显存和隐私暴露成本。
3. our 把 adapter ownership/cache 留在 edge，只把 base model 放在 cloud；如果 scheduler 能把 remote LoRA cost 压到一次 grouped RTT 附近，就能在 cache-limited all-cloud 场景下取得更好的 p95 tail、SLO 和 cloud memory/privacy Pareto。

## 2. 当前 proxy 实验怎么测

新增脚本：

`cloud_weakness_vs_ours_scheduler_sim.py`

新增 suite runner：

`run_cloud_weakness_vs_ours_suite.py`

它固定运行 current measured / optimized target、cloud miss 100 ms / 500 ms / measured PEFT load、`cloud_workers=4` 的对照组合，并输出统一的 JSON 与 markdown summary。这个 runner 现在仍调用 trace-level proxy，但 scenario matrix 和 summary schema 后续可以直接复用于真实 vLLM request-rate benchmark。

新增真实 serving benchmark client：

`multi_adapter_request_rate_benchmark.py`

它面向 OpenAI-compatible `/v1/completions` streaming 服务，生成 Zipf 多 adapter 请求和 Poisson arrivals，并统计 TTFT、TPOT、throughput、SLO、p95/p99、adapter load/unload cost、cloud adapter memory estimate 和 privacy exposure。`all_cloud_cache_limited` 模式会用 vLLM 的 `/v1/load_lora_adapter` 与 `/v1/unload_lora_adapter` 端点维护 client-side LRU，从而让 cloud baseline 真正经历 adapter miss/load/eviction。

真实 serving suite wrapper：

`run_real_serving_cloud_weakness_suite.py`

它按 adapter_count 和 request_rate 矩阵生成/执行 `all_cloud_hot`、`all_cloud_cache_limited`、`ours_edge_owned` 三类 benchmark，并汇总 our vs hot-cache cloud、our vs cache-limited cloud 的 p95/SLO/memory/privacy delta。

实验 workload：

| 维度 | 设置 |
|---|---|
| adapter 数量 | 10 / 50 / 100 |
| popularity | Zipf alpha=1.2 |
| arrival rate | 2 / 4 / 8 / 16 req/s |
| cloud cache | 8 个 LoRA slots |
| edge cache | 128 个 LoRA slots，hot prefetch |
| adapter size | 512 MB |
| cloud workers | 重点看 4 workers 的保守设置 |
| metrics | TTFT、TPOT、p95/p99、SLO、cache hit、cloud adapter memory、privacy exposure |

对比对象：

| policy | 说明 |
|---|---|
| `all_cloud_unlimited_hot_cache` | 云端所有 adapter 已热缓存，作为理想上界 |
| `all_cloud_cache_limited_lru` | 云端只能缓存 8 个 adapter，miss 加 adapter load cost |
| `ours_edge_owned_current_measured` | 使用当前真实 block-cost scheduler proxy 的 measured remote cost |
| `ours_edge_owned_optimized_target` | 使用 grouped/fused CUDA replay 的目标 remote RTT，代表下一阶段优化后目标 |

## 3. 当前结果

重点看更保守的 `cloud_workers=4`：

| 场景 | p95 TTFT vs cache-limited cloud | p95 wins | SLO wins | p95 TTFT vs hot-cache cloud | 结论 |
|---|---:|---:|---:|---:|---|
| current measured, cloud miss 100 ms | +62.66 ms | 0/12 | 0/12 | +162.66 ms | 当前原型还不够 |
| current measured, cloud miss 500 ms | -337.34 ms | 12/12 | 7/12 | +162.66 ms | cloud miss 较重时已有 tail 优势 |
| optimized target, cloud miss 100 ms | -28.55 ms | 12/12 | 3/12 | +71.45 ms | 优化目标能在强 cloud 下改善 p95，但 SLO 不是全胜 |
| optimized target, cloud miss 500 ms | -428.55 ms | 12/12 | 12/12 | +71.45 ms | 多 adapter/cache-limited 场景下优势明确 |

解释：

- `+` 表示 our 更慢，`-` 表示 our 更快。
- hot-cache cloud 没有 adapter miss，所以 our 仍然比它多一个 remote LoRA RTT；optimized target 大约落后 71.45 ms。
- cache-limited cloud 有 adapter miss/load tail；当 miss cost 是 100 ms 的保守估计时，optimized target 已经能在 12/12 场景中降低 p95 TTFT，但 SLO 只赢 3/12。
- 当 cloud miss cost 到 500 ms 或接近实测 PEFT load 量级时，optimized target 的 p95 和 SLO 都稳定优于 cache-limited cloud。
- current measured 还不能支撑最终性能 claim；它说明必须继续做 fused codec、persistent worker、grouped/fused encode、multi-connection 和 request-rate serving path。

## 4. 当前可以 claim 什么

可以 claim：

1. all-cloud hot-cache 是 raw latency upper bound，our 的目标是逼近它。
2. 在多 adapter、cloud cache 受限、hot/cold switching 的真实弱点场景中，cache-limited all-cloud 会出现 adapter load tail。
3. scheduler 如果把 edge-owned LoRA remote cost 压到 grouped/fused RTT 量级，可以在 p95 TTFT 上超过 cache-limited all-cloud，同时降低 cloud adapter memory 和 adapter privacy exposure。
4. 当前 measured 原型还不够强；它只在 cloud miss/load 较重时超过 cache-limited all-cloud。

不能 claim：

1. 不能说当前系统已经生产级地超过 all-cloud。
2. 不能拿 cache-limited cloud 去替代 hot-cache cloud 上界；两个 baseline 都必须保留。
3. 不能只用 proxy simulation 做最终结论；还需要真实 vLLM request-rate/concurrency benchmark。

## 5. 下一步实验目标

| 优先级 | 任务 | 目的 |
|---|---|---|
| P0 | persistent multi-connection CUDA worker + grouped/fused encode | 把 current measured 推近 optimized target |
| P1 | vLLM request-rate/concurrency sweep | 真实验证 TTFT/p95/p99/SLO/throughput |
| P2 | cache-limited all-cloud vLLM baseline | 让 cloud baseline 真实经历多 adapter load/eviction |
| P3 | our edge cache/prefetch/admission | 证明 edge-owned adapter cache 可以避开 cloud residency 压力 |
| P4 | adapter count 10/50/100 + Zipf/hot-cold switching | 证明目标场景不是单 adapter microbenchmark |
| P5 | memory/cost/privacy metrics | 支撑性能之外的部署优势 |

一句话总结：

> 现在的证据已经把最终目标收敛为：不是在 single-hot-adapter 上打败理想 cloud，而是在多 adapter/cache-limited/privacy-sensitive serving 中，通过 scheduler 把 our 推到接近 hot-cache cloud、并超过 cache-limited cloud。

## 6. 可复现实验入口

当前 proxy suite 命令：

```bash
.venv/bin/python multiLora/experiments/run_cloud_weakness_vs_ours_suite.py \
  --repo multiLora/experiments \
  --output-dir multiLora/experiments \
  --date 20260629
```

输出：

- `cloud_weakness_suite_*_20260629.json`：每个 case 的完整 scenario 结果。
- `cloud_weakness_vs_ours_suite_summary_20260629.json`：机器可读汇总。
- `cloud_weakness_vs_ours_suite_summary_20260629.md`：论文/汇报可读表格。

真实 serving benchmark client 示例：

```bash
.venv/bin/python multiLora/experiments/multi_adapter_request_rate_benchmark.py \
  --base-url http://localhost:8000 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --mode all_cloud_cache_limited \
  --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json \
  --adapter-count 50 \
  --alias-adapters \
  --prompts multiLora/experiments/animal_noise_prompts_meow.jsonl \
  --requests 5000 \
  --request-rate 8 \
  --cloud-cache-slots 8 \
  --output multiLora/experiments/real_serving_cloud_cache_limited_a50_r8.json
```

三类真实服务应该用同一个 workload 参数跑：

| mode | 作用 |
|---|---|
| `all_cloud_hot` | 预加载所有 adapter，作为 hot-cache cloud 上界 |
| `all_cloud_cache_limited` | client-side LRU load/unload adapter，模拟 cloud cache 受限 |
| `ours_edge_owned` | 请求打到 our hybrid 服务，adapter 不作为云端常驻对象 |

真实 all-cloud server 应启用动态 LoRA：

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
vllm serve /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --enable-lora \
  --max-loras 100 \
  --max-lora-rank 64 \
  --served-model-name /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
```

备注：`real_serving_lora_manifest_qwen3_0p6b_animals.json` 先用 3 个真实 animal LoRA path 配合 alias 扩展成 10/50/100 logical adapters，用来测试动态 load/unload、Zipf 和 request-rate 链路；最终论文实验应换成真实 10/50/100 个不同 adapter。

真实 serving suite dry-run：

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py \
  --base-url http://localhost:8000 \
  --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json \
  --prompts multiLora/experiments/animal_noise_prompts_meow.jsonl \
  --adapter-counts 10 50 100 \
  --request-rates 2 4 8 16 \
  --cloud-cache-slots 8 \
  --alias-adapters \
  --dry-run
```
