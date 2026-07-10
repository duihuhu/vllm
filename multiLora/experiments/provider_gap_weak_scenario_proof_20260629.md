# Provider-Gap Anchored Weak-Scenario Proof

## Scope

这张表把真实 edge request-rate bridge 的 provider gap 分析接入 all-cloud 弱点场景 suite。它比旧的 `optimized_target` 更保守：remote cost 来自真实 edge path 的 grouped/fused 投影，而不是只用单次 b8 grouped RTT。

| dimension | value |
|---|---|
| adapter counts | [10, 50, 100] |
| arrival rates | [2.0, 4.0, 8.0, 16.0] req/s |
| requests/scenario | 5000 |
| cloud cache slots | 8 |
| edge cache slots | 128 |

## Provider Gap Anchor

| metric | value |
|---|---:|
| edge - local p95 TTFT gap | 3363.68 ms |
| max formal batch provider RTT | 3313.47 ms |
| max formal batch compute | 6.42 ms |
| provider RTT / edge-local gap | 0.985x |
| grouped projected provider, mean anchor | 214.35 ms |
| grouped projected provider, p95 anchor | 347.69 ms |

## Weak-Scenario Result

| case | p95 delta vs cache-limited cloud | p95 wins | SLO wins | delta vs hot cloud | memory saved | privacy delta | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| provider gap grouped mean cloudload100 | 114.35 ms | 0/12 | 0/12 | 214.35 ms | 4.00 GiB | -1.0 | 100 ms cloud miss 下，provider-gap grouped target 仍不能超过 cache-limited cloud；这说明 grouped/fused provider 本身不是最终答案。 |
| provider gap grouped mean cloudload500 | -285.65 ms | 12/12 | 0/12 | 214.35 ms | 4.00 GiB | -1.0 | 500 ms cloud miss 下，provider-gap grouped target 在 12/12 场景取得 p95 wins，但 SLO 仍未赢，说明还需要 serving-level overlap/batching。 |
| provider gap grouped p95 cloudload100 | 247.69 ms | 0/12 | 0/12 | 347.69 ms | 4.00 GiB | -1.0 | 100 ms cloud miss 下，provider-gap grouped target 仍不能超过 cache-limited cloud；这说明 grouped/fused provider 本身不是最终答案。 |
| provider gap grouped p95 cloudload500 | -152.31 ms | 12/12 | 0/12 | 347.69 ms | 4.00 GiB | -1.0 | 500 ms cloud miss 下，provider-gap grouped target 在 12/12 场景取得 p95 wins，但 SLO 仍未赢，说明还需要 serving-level overlap/batching。 |

## Reading

- 保守 provider-gap anchor 下，cloud miss=100 ms 时 ours 还不能赢，说明只做 grouped provider 不足以完成最终目标。
- cloud miss=500 ms 时，mean/p95 两档 provider-gap grouped target 都取得 12/12 p95 wins，说明在 all-cloud adapter load tail 足够重的场景中，edge-owned adapter + grouped scheduler 可以超过 cache-limited cloud。
- SLO wins 仍为 0/12，因为 projected TTFT 仍高于 200 ms SLO；下一步要靠 serving-level overlap、batching、prefetch 和更深的 fused resident worker。
- 所有 provider-gap rows 都保持 cloud memory saved=4.00 GiB、privacy delta=-1.0，即 adapter 不进入云侧。

## Takeaway

Provider-gap grouped targets are conservative because they are anchored to the real edge request-rate bridge gap. They do not beat cache-limited cloud when cloud adapter miss cost is only 100 ms, but they beat p95 latency in 12/12 scenarios when cloud miss cost is 500 ms while preserving zero cloud-side adapter exposure. SLO still needs serving-level overlap/batching.
