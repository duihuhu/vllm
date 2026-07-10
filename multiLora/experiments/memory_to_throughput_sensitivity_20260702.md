# Memory to Throughput Sensitivity（2026-07-02）

## Question

相比 all-cloud hot-cache，ours 把云侧 adapter 常驻显存释放出来。这部分显存怎样才能转化成吞吐收益？

## Measured Memory Gap

| mode | cloud total memory | cloud adapter memory | throughput | SLO-goodput | p95 e2e |
|---|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 11.45 GiB | 5.00 GiB | 57.25 req/s | 57.25 req/s | 268.85 ms |
| all-cloud cache-limited | 7.45 GiB | 1.00 GiB | 51.06 req/s | 42.28 req/s | 475.40 ms |
| ours edge-owned | 6.45 GiB | 0.00 GiB | 58.33 req/s | 58.33 req/s | 379.38 ms |

在 r64/t32 结果中，ours 相比 hot-cache cloud 释放 5.00 GiB 云侧显存；相比 cache-limited cloud 释放 1.00 GiB。
当前 benchmark 的估算口径是每个 resident LoRA 约 0.50 GiB，因此 hot-cache cloud 的 adapter 显存会随 resident LoRA 数量近似线性增长。

## KV Capacity Conversion

Qwen3-0.6B config: 28 layers, 8 KV heads, head_dim=128, BF16 KV。KV cache 每 token 约为：

```text
layers * 2(K,V) * num_kv_heads * head_dim * dtype_bytes
= 28 * 2 * 8 * 128 * 2 = 114688 bytes = 112.00 KiB/token
```

| freed memory source | extra KV tokens |
|---|---:|
| vs hot-cache cloud | 46,811 tokens |
| vs cache-limited cloud | 9,362 tokens |

| sequence length | extra seqs vs hot-cache | extra seqs vs cache-limited |
|---:|---:|---:|
| 64 | 731 | 146 |
| 128 | 365 | 73 |
| 256 | 182 | 36 |
| 512 | 91 | 18 |
| 1024 | 45 | 9 |
| 2048 | 22 | 4 |

## Scaling with LoRA Count

是的，LoRA 数量越多，这部分显存收益通常越大。原因是：真正的 all-cloud hot-cache 需要在云侧常驻每个 active/resident LoRA，而 ours 把 adapter ownership 放到 edge，云侧这部分 adapter memory 基本不随 LoRA catalog 增大。

| resident LoRAs | hot-cache cloud adapter memory | cloud memory saved by ours | extra KV tokens | extra 512-token seqs | extra 1024-token seqs |
|---:|---:|---:|---:|---:|---:|
| 10 | 5.00 GiB | 5.00 GiB | 46,811 | 91 | 45 |
| 50 | 25.00 GiB | 25.00 GiB | 234,057 | 457 | 228 |
| 100 | 50.00 GiB | 50.00 GiB | 468,114 | 914 | 457 |
| 200 | 100.00 GiB | 100.00 GiB | 936,229 | 1828 | 914 |
| 500 | 250.00 GiB | 250.00 GiB | 2,340,571 | 4571 | 2285 |

注意：这张 scaling table 使用当前 benchmark 的 `adapter_mb=512` 估算。真实 LoRA footprint 取决于 rank、target modules、dtype、vLLM LoRA slot/metadata 开销，以及是否真的需要全部 hot-cache。如果真实 LoRA 更大或更多 active tenants 同时在线，斜率会更陡；如果 LoRA 更小或 cloud 只缓存少量 hot adapters，斜率会降低。

所以这个收益不是固定的 5 GiB，而是和 cloud 侧要 hot-cache 的 LoRA 数量相关。10 个 LoRA 是 5 GiB 级别；100 个 LoRA 就是 50 GiB 级别，已经超过单张 32 GiB 5090 能承受的 hot-cache 范围。这正是 ours 在 large-catalog / many-tenant 场景中的扩展性论点。

## How It Becomes Throughput

释放显存本身不会自动变成 throughput。它必须通过以下路径进入 serving scheduler：

1. **分配给 KV cache**：重启/reprofile vLLM，提高 `--gpu-memory-utilization`，或显式设置 `--kv-cache-memory-bytes`，让 freed memory 变成更多 KV blocks。
2. **提高 admission 上限**：增大 `--max-num-seqs` / `--max-num-batched-tokens`，否则 KV blocks 多了也不会进入更大的 batch。
3. **构造 KV/admission-limited workload**：长 prompt、长 output、多并发、多租户请求，才能让额外 KV 容量变成更高 throughput。
4. **用 SLO-goodput 计量**：更大 batch 可能提高 raw throughput，但也可能拉高 TTFT/e2e；因此应比较满足 SLO 的 throughput。

## Important Boundary

当前 8016 server 启动参数是 `--max-model-len 512 --gpu-memory-utilization 0.35`，且没有显式 `--max-num-seqs` / `--max-num-batched-tokens`。因此 hot-cache 到 ours 的 5 GiB 云侧显存节省，在当前已经启动的 server 中不会自动增加 KV cache；必须重启并重新 profile 才可能转化成吞吐收益。

如果 workload 已经是 decode compute limited，而不是 KV/admission limited，额外显存也不会显著提高 throughput；它只会增加可承载的上下文长度、并发请求数或 adapter owners。

## Measured Follow-up

已经补充了 measured sweep：

- `memory_to_throughput_measured_20260702.md`
- `memory_to_throughput_measured_20260702.json`

结果显示：将 cloud LoRA memory 从 5.00 GiB 降到 0.00 GiB，并重启/reprofile 到 high-KV 配置后，GPU KV tokens 从 68,848 增至 171,488，约 2.49x。r96/t128 压力下，hot-cache low-KV 的 SLO-goodput 为 26.29 req/s，而 high-KV proxy 为 58.87 req/s，提升 123.97%。这说明显存收益确实可以转成 KV/admission-limited workload 下的 SLO-goodput，但前提是启动时显式把显存交给 KV cache 和 scheduler。

注意：这组 measured sweep 的 high-KV proxy 是 cloud-side memory benefit proxy；完整 Jetson provider path 在 8017 上仍因 provider timeout 没有通过 prewarm gate，需要单独修复后再做端到端复跑。

## Boundary

Analytical capacity model over measured r64/t32 serving results. It converts cloud adapter memory savings into possible KV-cache token capacity for Qwen3-0.6B. It does not prove throughput gains unless the server is reprofiled/restarted so the freed memory is actually allocated to KV cache and the workload is KV/admission limited rather than compute limited.
