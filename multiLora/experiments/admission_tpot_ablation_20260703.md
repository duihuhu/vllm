# Admission / TPOT Ablation（2026-07-03）

## Goal

验证“更多云侧显存/KV/admission 是否一定转成更高 req/s”。这组实验避免 LoRA load/unload，全部走 base-only Qwen3-0.6B，并在同一 GPU0、同一 8019 端口上分别启动 low/mid/high 三个 profile。

## Profiles

| profile | gpu util | max model len | max seqs | max batched tokens | KV memory | KV tokens | max concurrency log |
|---|---:|---:|---:|---:|---:|---:|---:|
| low-kv/default-admission | 0.35 | 512 | default | default | 9.37 GiB | 87,712 | 171.31x @ 512 tokens |
| high-kv/mid-admission | 0.70 | 512 | 128 | 4096 | 20.34 GiB | 190,384 | 371.84x @ 512 tokens |
| high-kv/high-admission | 0.70 | 512 | 256 | 8192 | 20.32 GiB | 190,240 | 371.56x @ 512 tokens |

## Results

| rate | profile | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | gen tokens/s | SLO | SLO-goodput |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | low-kv/default-admission | 128/128 | 306.98 ms | 16.17 ms | 1516.94 ms | 46.61 req/s | 5966.58 tok/s | 1.00 | 46.61 req/s |
| 96 | low-kv/default-admission | 192/192 | 1019.17 ms | 15.16 ms | 1810.11 ms | 56.20 req/s | 7193.67 tok/s | 0.61 | 34.54 req/s |
| 64 | high-kv/mid-admission | 128/128 | 344.81 ms | 18.16 ms | 1261.65 ms | 51.45 req/s | 6585.17 tok/s | 1.00 | 51.45 req/s |
| 96 | high-kv/mid-admission | 192/192 | 1025.36 ms | 19.69 ms | 1939.29 ms | 55.23 req/s | 7069.48 tok/s | 0.52 | 28.77 req/s |
| 64 | high-kv/high-admission | 128/128 | 308.27 ms | 13.85 ms | 1228.58 ms | 50.42 req/s | 6453.32 tok/s | 1.00 | 50.42 req/s |
| 96 | high-kv/high-admission | 192/192 | 939.67 ms | 19.96 ms | 1913.52 ms | 58.74 req/s | 7519.27 tok/s | 0.52 | 30.60 req/s |

## Delta: candidate profile minus low profile

| rate | comparison | extra KV tokens | throughput delta | gen tokens/s delta | SLO-goodput delta | p95 TTFT delta | p95 TPOT delta | p95 e2e delta |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | high-kv/mid-admission minus low-kv/default-admission | 102,672 | 4.83 req/s | 618.59 tok/s | 4.83 req/s | 37.83 ms | 1.99 ms | -255.29 ms |
| 64 | high-kv/high-admission minus low-kv/default-admission | 102,528 | 3.80 req/s | 486.74 tok/s | 3.80 req/s | 1.29 ms | -2.32 ms | -288.36 ms |
| 96 | high-kv/mid-admission minus low-kv/default-admission | 102,672 | -0.97 req/s | -124.19 tok/s | -5.77 req/s | 6.19 ms | 4.53 ms | 129.18 ms |
| 96 | high-kv/high-admission minus low-kv/default-admission | 102,528 | 2.54 req/s | 325.59 tok/s | -3.94 req/s | -79.50 ms | 4.80 ms | 103.41 ms |

## Interpretation

KV tokens 从 87,712 增到 190,240，理论上 admission headroom 增加。在 r64 下确实有收益：throughput 从 46.61 增到 50.42/51.45 req/s，说明中等压力下多出来的 KV/admission 可以转成更多完成请求。

但在 r96 下，mid/high profile 的 p95 TPOT 从 15.16 增到 19.69/19.96 ms，SLO-goodput 从 34.54 降到 28.77/30.60 req/s。也就是说，更高 admission 让更多请求进入 decode 后，decode/scheduler TPOT 成为瓶颈，额外 KV 没有继续转成 SLO 内吞吐。

因此，用户提出的直觉“显存更多、并发更高，理论上 req/s 应更高”只在 KV/admission-limited 区间成立。当前 r64 可以受益，r96 已经越过 sweet spot，进入 decode/TPOT-limited 区间。

## Next

下一步应固定同一个 decode/admission profile 复跑 LoRA hot-cache、cache-limited 和 ours，避免把不同 vLLM 启动参数造成的 TPOT 差异误认为部署方式本身的差异。随后再继续扫更长 prompt / 更长 output / 更多 active LoRA，找出 ours 的云侧显存收益何时转成 SLO-goodput。

## Artifacts

- `multiLora/experiments/admission_tpot_ablation_20260703.json`
- `multiLora/experiments/openai_8019_admission_high_base_r64_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_high_base_r96_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_high_base_server_20260703.log`
- `multiLora/experiments/openai_8019_admission_low_base_r64_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_low_base_r96_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_low_base_server_20260703.log`
- `multiLora/experiments/openai_8019_admission_mid_base_r64_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_mid_base_r96_t128_20260703.json`
- `multiLora/experiments/openai_8019_admission_mid_base_server_20260703.log`
