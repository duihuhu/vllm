# OpenAI Production Base/Cloud/Edge Contrast

## Result

| mode | p95 TTFT | p99 TTFT | p95 TPOT | throughput | SLO | cloud LoRAs | privacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_only | 150.09 | 151.07 | 60.19 | 3.433 | 1.000 | 1 | 1.0 |
| all_cloud_hot_lora | 266.47 | 271.00 | 96.50 | 2.847 | 0.000 | 1 | 1.0 |
| our_edge_residual | 7054.18 | 7057.71 | 1570.98 | 0.450 | 0.000 | 0 | 0.0 |

## Gap

- Edge residual p95 TTFT is 6787.70 ms slower than all-cloud hot-cache LoRA.
- Edge residual p95 TTFT ratio is 26.47x vs all-cloud hot-cache LoRA.
- Edge residual p95 TPOT is 1474.48 ms slower than all-cloud hot-cache LoRA.

## Interpretation

This production contrast proves the current edge-residual OpenAI path is functional but not yet close to all-cloud hot-cache. The next performance proof must reduce provider roundtrip with grouped/fused execution and serving-level overlap before scaling to the full 10/50/100 adapter matrix.

## Boundary

Single-adapter, 4-request calibration on 8011. This does not replace the all-cloud weakness proof matrix; it tells us how far the current production residual path is from the cloud baseline.

