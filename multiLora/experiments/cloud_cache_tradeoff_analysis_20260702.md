# Cloud Cache Tradeoff Analysis（2026-07-02）

## Core Correction

这里需要把概念说清楚：hot-cache 不是减少云侧显存使用，而是为了避免 adapter cold load，把更多 LoRA 常驻在云侧，因此增加 cloud adapter memory，占用本来可以给 KV cache、admission、batching 的显存。cache-limited 则相反：常驻更少 LoRA，cloud adapter memory 更低，但会出现 adapter miss/load/evict 的 cold tail。

## Three-Way Tradeoff

| mode | cloud adapter memory | cold path | benefit | cost | when it wins |
|---|---|---|---|---|---|
| all-cloud hot-cache | high, grows with resident LoRA count | none/low | 避免 adapter cold miss，TTFT 更稳 | 挤占 KV/admission/batch 显存，large catalog 下需要更多 GPU | cold load 很贵且 LoRA working set 能放下 |
| all-cloud cache-limited | low, bounded by cache slots | high on miss | 保留更多 KV/admission headroom | miss 时有 load/evict tail，TTFT/SLO 可能掉 | output 较长、cold load 被摊薄，或 hot-cache 显存压力更严重 |
| ours edge-owned | cloud side near zero; edge holds adapters | edge provider/residual path | 云侧显存留给 base + KV/admission，同时 adapter 隐私留在 edge | provider residual/cache 必须足够快或可 overlap | large LoRA catalog、多租户、cloud adapter memory 或 cloud cold miss 成为瓶颈 |

## Current Measured Decomposition

| rate | hot-cache extra adapter memory vs cache-limited | hot-cache extra adapter memory vs ours | cache p95 cold load | cache load events | cache hit rate | hot SLO-goodput | cache SLO-goodput | ours/high-KV SLO-goodput | SLO-goodput winner | hot/cache/ours p95 TPOT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 32 | 4.00 GiB | 5.00 GiB | 170.54 ms | 30 | 0.53 | 24.45 req/s | 25.57 req/s | 28.60 req/s | ours/high-KV proxy | 8.53/7.01/4.84 ms |
| 64 | 4.00 GiB | 5.00 GiB | 127.00 ms | 74 | 0.42 | 43.30 req/s | 46.08 req/s | 44.73 req/s | cache-limited | 9.85/5.97/9.43 ms |
| 96 | 4.00 GiB | 5.00 GiB | 171.04 ms | 131 | 0.32 | 38.74 req/s | 65.66 req/s | 58.87 req/s | cache-limited | 13.52/6.49/12.68 ms |

## How to Compare Fairly

不要只问某个模式是否“更快”。这三个模式解决的是不同瓶颈，应该按四个轴拆开比较：

1. **memory axis**：cloud adapter memory 占多少？剩多少 KV tokens / max admitted seqs / batch headroom？
2. **cold axis**：adapter miss/load/evict 发生多少次？p95 load path 多大？它主要打到 TTFT 还是 e2e？
3. **decode axis**：当 output 变长后，TPOT 是否主导？如果 TPOT 主导，cold load 可能被摊薄，cache-limited 会变强。
4. **scale axis**：LoRA working set 从 10 增到 50/100 时，hot-cache 的 adapter memory 线性增长；cache-limited 的 cold miss 增多；ours 的云侧 adapter memory 仍接近 0，但 provider/cache 压力增大。

因此对比表应该固定硬件和 workload，然后同时报告：

- cloud adapter memory / cloud total memory / KV tokens；
- cache slots、resident LoRA、load events、hit rate、p95 load path；
- TTFT、TPOT、e2e、throughput、SLO-goodput；
- adapter privacy exposure 和单位硬件成本。

## Interpreting Current Results

当前 r96/t128 中，cache-limited 有 131 次 load events，p95 cold load 171.04 ms，但它只常驻 2 个 LoRA，cloud adapter memory 为 1.00 GiB，TPOT 也只有 6.49 ms。因此它的 SLO-goodput 达到 65.66 req/s，高于 high-KV proxy 的 58.87 req/s。

这不否定之前 ours 超过 cache-limited 的结果。之前的 r64/t32 属于短输出、cold miss tail 占比更大的场景，cache-limited 的 SLO-goodput 为 42.28 req/s，ours 为 58.33 req/s。换到 t128 后，decode/TPOT 和 KV/admission 的影响变大，cache-limited 的低 adapter-memory 优势显现。

## Ours vs Cache-Limited: How the Extra 1 GiB Becomes Throughput

相对 cache-limited，ours 不是省 5 GiB，而是省 cloud cache slots 对应的 adapter memory。当前 slots=2、adapter_mb=512 的口径下，cache-limited 云侧 adapter memory 为 1.00 GiB，ours 为 0.00 GiB，所以差额是 1.00 GiB。

对 Qwen3-0.6B BF16 KV，KV cache 每 token 约 114,688 bytes。因此 1.00 GiB 约等于 9,362 个额外 KV tokens：

| sequence length | extra sequences from 1 GiB |
|---:|---:|
| 128 | 73 |
| 256 | 36 |
| 512 | 18 |
| 1024 | 9 |

这部分容量转成吞吐需要三个条件同时成立：

1. vLLM 启动/profile 时真的把这 1 GiB 分给 KV cache，例如提高 `gpu_memory_utilization` 或设置 `kv_cache_memory_bytes`。
2. scheduler admission 允许使用更多 KV，例如提高 `max_num_seqs` / `max_num_batched_tokens`。
3. 当前 workload 的瓶颈确实是 KV/admission，而不是 decode compute、TPOT kernel、网络或 provider residual。

当前 r64/r96、t128 中，cache-limited 的 p95 TPOT 只有 5.97/6.49 ms，而 high-KV proxy 是 9.43/12.68 ms。这说明这轮 high-KV proxy 的主要短板不是少了 1 GiB KV，而是 decode/TPOT 路径更慢；所以 ours 相比 cache-limited 省下的 1 GiB 没有直接转成更高吞吐。

要让这 1 GiB 体现出来，需要设计 cache-limited 已经被 KV/admission 卡住的实验：更长 prompt、更高并发、更多同时 active sequences，或者固定 TPOT 路径后只改变 KV/admission budget。那时 ours 比 cache-limited 多出来的 9,362 KV tokens 才会表现为更高 admitted sequences、更低 queueing、更高 SLO-goodput。

## Correct Claim

当前应写成：ours/edge-owned adapter 的目标不是只打败某一个固定 cache-limited 配置，而是在 hot-cache 的 memory pressure 和 cache-limited 的 cold tail 之间取得 Pareto 改善。它应该在云侧 adapter memory 接近 0 的同时，通过 edge prewarm/cache/fallback/overlap 把 cold path 控制住，并把释放的显存转成 KV/admission/SLO-goodput。

实验上，最终要证明的是：随着 LoRA working set 增大，hot-cache 被 adapter memory 挤压，cache-limited 的 miss/load tail 增加，而 ours 可以在 cloud memory、cold tail、SLO-goodput 和 privacy 上形成更好的 综合 tradeoff。

## 2026-07-03 Admission/TPOT Ablation Update

补跑 `admission_tpot_ablation_20260703.md` 后，结论需要再收紧一层：更多 cloud KV/admission 不是自动等于更高吞吐。base-only Qwen3-0.6B、同一 GPU0/8019、固定 `max_model_len=512` 下，KV tokens 从约 87.7K 增到约 190.3K：

| rate | best low/high-KV observation |
|---:|---|
| 64 | high-KV profile 把 throughput 从 46.61 提到 50.42/51.45 req/s，说明中等压力下 freed memory 可以转成吞吐。 |
| 96 | high-KV profile 的 p95 TPOT 从 15.16 ms 升到 19.69/19.96 ms，SLO-goodput 从 34.54 降到 28.77/30.60 req/s，说明过高 admission 会把瓶颈推到 decode/scheduler tail。 |

因此现在的公平比较要求是：先固定同一个 decode/admission profile，再比较 all-cloud hot-cache、all-cloud cache-limited 和 ours；否则容易把不同 vLLM 启动参数带来的 TPOT 差异误读成部署模式本身的差异。

## 2026-07-03 Ours TPOT Stage Update

补充 `ours_tpot_to_cache_limited_stage_20260703.md` 后，短输出 t32 场景下的阶段目标已经更清楚：

| case | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud adapter memory |
|---|---:|---:|---:|---:|---:|---:|
| ours r32/t32 gated | 46.97 ms | 6.11 ms | 229.75 ms | 31.56 req/s | 1.00 | 0.00 GiB |
| cache-limited r32/t32 | 376.33 ms | 7.57 ms | 500.86 ms | 29.01 req/s | 0.73 | 1.00 GiB |
| ours r64/t32 warm-cache | 73.14 ms | 8.60 ms | 312.07 ms | 58.47 req/s | 1.00 | 0.00 GiB |
| cache-limited r64/t32 previous | 353.86 ms | 7.26 ms | 475.40 ms | 51.06 req/s | 0.83 | 1.00 GiB |

这说明在 provider 端口可用、prewarm/cache ready 的 t32 场景下，ours 的 decode TPOT 已经接近 cache-limited cloud，同时保留 cloud adapter memory 0 GiB 和 edge-owned adapter 的隐私边界。一次无效复跑得到 p95 TPOT 64.50 ms，但 trace 显示 9210/9212/9213 provider 端口关闭，77 次 `ConnectionRefusedError` fallback，因此不能作为部署模式比较结论。

随后补做了完整 Jetson-provider ours 的 t128 同场复跑，替换掉之前 high-KV proxy 口径：

| case | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud adapter memory |
|---|---:|---:|---:|---:|---:|---:|
| ours r32/t128, bucket=32, stale=8 | 94.88 ms | 8.47 ms | 1129.81 ms | 25.86 req/s | 1.00 | 0.00 GiB |
| cache-limited r32/t128, same 8016 | 356.96 ms | 3.97 ms | 770.88 ms | 25.07 req/s | 0.77 | 1.00 GiB |
| ours r32/t128, bucket=128, stale=8 | 71.99 ms | 6.77 ms | 905.89 ms | 26.54 req/s | 1.00 | 0.00 GiB |
| cache-limited r32/t128, same bucket=128 8016 | 232.47 ms | 3.84 ms | 564.09 ms | 25.74 req/s | 0.88 | 1.00 GiB |
| ours r32/t128, bucket=128, stale=128 | 59.23 ms | 4.67 ms | 620.53 ms | 27.60 req/s | 1.00 | 0.00 GiB |

这个复跑说明 t128 里 ours 一开始差，是因为 32-row bucket 与 stale refresh 频率过高让每 token 的本地 residual/reuse/routing 路径变重，而不是 Jetson provider 每 token 网络往返。把 bucket 提到 128 后 bounded large-shape miss 消失，p95 TPOT 从 8.47 ms 降到 6.77 ms；再把 stale refresh interval 从 8 提到 128，p95 TPOT 降到 4.67 ms，已经接近 cache-limited 的 3.84 ms。此时 ours 仍保留 cloud adapter memory 0.00 GiB、privacy exposure 0.0、SLO 1.00，并且 p95 TTFT 明显低于 cache-limited。

剩余差距来自每步 decode 仍有 row routing、cache lookup、cached residual slice/copy/add 的本地路径。后续代码目标应转向 fused cached residual application 或更轻量的 routed residual scatter，而不是继续把 provider 网络当成主要瓶颈。

### Quality Caveat

补做 `bucket=128, stale=128` 的 copy quality smoke 后，需要收紧结论：

| case | target hit | p95 TPOT | p95 e2e | cloud adapter memory |
|---|---:|---:|---:|---:|
| all-cloud hot | 15/30 | 3.88 ms | 86.46 ms | 5.00 GiB |
| ours stale=1 | 0/10 | 389.99 ms | 7644.51 ms | 0.00 GiB |
| ours stale=8 | 0/30 | 4.33 ms | 90.67 ms | 0.00 GiB |
| ours stale=128 | 0/30 | 4.18 ms | 99.22 ms | 0.00 GiB |

因此当前不能宣称 `stale=128` quality-safe。它相对 `stale=8` 没有进一步降低 target hit，但当前 qkv-only edge residual path 相对 all-cloud hot 明显质量失败。后续实验目标应拆开：先恢复 edge-owned partial residual 的输出质量，再评估 stale interval 对质量/性能的 tradeoff。

## Artifacts

- `multiLora/experiments/full_cloud_memory_comparison_20260702.json`
- `multiLora/experiments/cloud_cache_tradeoff_analysis_20260702.json`
- `multiLora/experiments/admission_tpot_ablation_20260703.md`
- `multiLora/experiments/admission_tpot_ablation_20260703.json`
- `multiLora/experiments/ours_tpot_to_cache_limited_stage_20260703.md`
- `multiLora/experiments/ours_tpot_to_cache_limited_stage_20260703.json`
