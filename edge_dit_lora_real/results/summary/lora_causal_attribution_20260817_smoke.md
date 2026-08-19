# LoRA Causal Attribution

[Measured] Each row is a controlled execution path. Non-normal paths are diagnostic and intentionally do not produce a complete LoRA output.

| Case | Reps | Wall ms | Denoise CUDA ms | Base GEMM ms | Route ms | Unique ms | Input gather ms | A ms | B ms | Residual ms | Writeback ms | Inactive split B | Alloc retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1 | 2590.765 | 2156.191 | 1648.360 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 216312320.000 | 0.000 |
| route_only | 1 | 5994.634 | 3142.637 | 1729.424 | 103.318 | 211.722 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 216312320.000 | 0.000 |
| route_gather | 1 | 4495.267 | 3792.717 | 1725.761 | 92.243 | 192.107 | 212.250 | 0.000 | 0.000 | 0.000 | 0.000 | 216312320.000 | 0.000 |
| compute_no_writeback | 1 | 6579.181 | 5632.806 | 1724.613 | 109.376 | 217.003 | 219.944 | 147.013 | 109.338 | 131.469 | 0.000 | 216312320.000 | 0.000 |
| warm | 1 | 7118.260 | 6114.210 | 1744.277 | 125.187 | 235.484 | 221.488 | 159.279 | 113.648 | 134.054 | 268.393 | 216312320.000 | 0.000 |
| warm_host_cached | 1 | 7001.752 | 5973.649 | 1750.468 | 125.437 | 21.543 | 243.303 | 165.343 | 115.368 | 134.343 | 268.059 | 216312320.000 | 0.000 |

## Interpretation Rules

- `base → route_only` isolates routing preparation and device-to-host slot dedup effects.
- `route_only → route_gather` adds row-mask and indexed gather activity.
- `route_gather → compute_no_writeback` adds LoRA A/B GEMM, output gather, and residual add.
- `compute_no_writeback → warm` adds indexed writeback and propagation of residualized activations into later layers.
- `warm → warm_host_cached` tests whether `torch.unique(...).tolist()` synchronization causes measurable overhead.
- Nonzero allocator retries or increasing inactive split bytes are required before attributing any measured slowdown to allocator fragmentation.

## Artifacts

- Per-replicate rows: `lora_causal_attribution_20260817_smoke_replicates.csv`.
- Aggregated JSON: `lora_causal_attribution_20260817_smoke.json`.
- When `--torch-profiler-trace` is enabled, Chrome traces and operator memory rows are in each run's telemetry directory.
