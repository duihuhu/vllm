# Hot/Cold Provider-Gap Proof

## Scope

这张表把真实 hot/cold 100-adapter serving 结果和 provider-gap grouped residual anchor 合在一起。它回答的是：如果把原来乐观的 71.45 ms grouped residual 换成真实 edge request-rate gap 推出来的更保守 214.35/347.69 ms residual，our 是否仍能在 hot/cold all-cloud 弱点场景中赢。

| workload | value |
|---|---|
| adapters | 100 |
| request rate | 10 req/s |
| requests | 80 |
| cloud cache slots | 8 |

## Baselines

| mode | p95 TTFT | p99 TTFT | SLO | cloud LoRAs | cloud memory | privacy |
|---|---:|---:|---:|---:|---:|---:|
| all-cloud hot-cache | 749.92 ms | 857.45 ms | 0.512 | 100 | 3.56 GiB | 1.0 |
| all-cloud cache-limited | 480.75 ms | 538.80 ms | 0.463 | 8 | 2.12 GiB | 1.0 |

## Provider-Gap Rows

| mode | residual | p95 TTFT | p99 TTFT | vs cache-limited p95 | vs hot p95 | cloud memory saved | edge LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours provider-gap prefetch mean | 214.35 ms | 260.90 ms | 268.31 ms | -219.84 ms | -489.02 ms | 0.12 GiB | 100 | 0.0 |
| ours provider-gap prefetch p95 | 347.69 ms | 394.24 ms | 401.65 ms | -86.50 ms | -355.68 ms | 0.12 GiB | 100 | 0.0 |
| ours provider-gap edge-cache-limited mean | 214.35 ms | 286.12 ms | 288.36 ms | -194.62 ms | -463.80 ms | 0.12 GiB | 8 | 0.0 |
| ours provider-gap edge-cache-limited p95 | 347.69 ms | 419.46 ms | 421.70 ms | -61.28 ms | -330.46 ms | 0.12 GiB | 8 | 0.0 |

## Reading

- provider-gap mean/p95 residual 下，prefetch 和 edge-cache-limited 四行都仍然低于 cache-limited cloud 的 p95 TTFT 480.75 ms。
- 这些行也低于该 hot/cold 实验里的 all-cloud hot-cache p95 TTFT 749.92 ms；但这不应被写成普遍超过 hot-cache cloud，因为 hot-cache 在该真实 hot/cold run 中自身 tail 较大。
- cloud-side adapter privacy exposure 从 1.0 降到 0.0；cloud memory 相对 cache-limited cloud 节省 0.125 GiB，相对 hot-cache cloud 节省更多。
- SLO 不 claim：这些 projection 的 p95 TTFT 已超过 200 ms，说明 provider-gap anchor 仍需要 serving-level overlap/batching 才能补上 SLO。

## Boundary

This is a measured-cost projection over the existing hot/cold serving artifact, not a production real-residual request-rate run.
