# Base Model vs Warm-LoRA Resource Matrix (2026-08-16)

[Measured] All-Cloud, single GPU, fresh engine per cell; 8 denoise steps; one warmup and one measured burst.
Base-clean submits only base-model requests with no resident LoRA. Warm-LoRA preloads one resident GPU LoRA and submits only LoRA requests.

## Matrix Results

| State | Resolution | Requested B | Actual B max | Success | Peak HBM (GiB) | Pre-measure HBM (GiB) | Request increment (GiB) | Denoise CUDA (ms) | Burst wall (ms) | Throughput (image/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 512x512 | 1 | 1 | yes | 19.802 | 19.206 | 0.596 | 670.635 | 878.916 | 1.138 |
| warm | 512x512 | 1 | 1 | yes | 19.980 | 19.384 | 0.596 | 2065.941 | 2247.453 | 0.445 |
| base | 512x512 | 2 | 2 | yes | 19.807 | 19.209 | 0.598 | 1077.699 | 1410.155 | 1.418 |
| warm | 512x512 | 2 | 2 | yes | 19.985 | 19.387 | 0.598 | 2596.253 | 2909.216 | 0.687 |
| base | 512x512 | 4 | 4 | yes | 19.817 | 19.215 | 0.602 | 1948.696 | 2523.979 | 1.585 |
| warm | 512x512 | 4 | 4 | yes | 20.185 | 19.393 | 0.792 | 3514.081 | 4075.653 | 0.981 |
| base | 768x768 | 1 | 1 | yes | 20.546 | 19.207 | 1.339 | 1235.752 | 1474.985 | 0.678 |
| warm | 768x768 | 1 | 1 | yes | 20.723 | 19.385 | 1.339 | 2798.795 | 3068.731 | 0.326 |
| base | 768x768 | 2 | 2 | yes | 20.555 | 19.211 | 1.344 | 2365.228 | 2835.127 | 0.705 |
| warm | 768x768 | 2 | 2 | yes | 20.732 | 19.388 | 1.344 | 4130.147 | 4581.919 | 0.436 |
| base | 768x768 | 4 | 4 | yes | 20.569 | 19.218 | 1.351 | 4654.159 | 5445.310 | 0.735 |
| warm | 768x768 | 4 | 4 | yes | 21.146 | 19.396 | 1.751 | 6800.639 | 7642.930 | 0.523 |
| base | 1024x1024 | 1 | 1 | yes | 21.586 | 19.208 | 2.378 | 2150.284 | 2512.307 | 0.398 |
| warm | 1024x1024 | 1 | 1 | yes | 21.764 | 19.385 | 2.378 | 3809.959 | 4183.518 | 0.239 |
| base | 1024x1024 | 2 | 2 | yes | 21.598 | 19.213 | 2.386 | 4321.865 | 4976.866 | 0.402 |
| warm | 1024x1024 | 2 | 2 | yes | 21.776 | 19.390 | 2.386 | 6468.792 | 7145.279 | 0.280 |
| base | 1024x1024 | 4 | 4 | yes | 21.621 | 19.221 | 2.400 | 8737.631 | 9874.209 | 0.405 |
| warm | 1024x1024 | 4 | 4 | yes | 22.495 | 19.399 | 3.096 | 12025.166 | 13283.038 | 0.301 |

## Warm-LoRA Minus Base

| Resolution | Requested B | Actual batch matched | HBM delta (GiB) | HBM ratio | Denoise CUDA delta (ms) | Denoise ratio | Burst wall delta (ms) | Burst wall ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512x512 | 1 | yes | 0.178 | 1.009 | 1395.306 | 3.081 | 1368.537 | 2.557 |
| 512x512 | 2 | yes | 0.178 | 1.009 | 1518.555 | 2.409 | 1499.061 | 2.063 |
| 512x512 | 4 | yes | 0.368 | 1.019 | 1565.384 | 1.803 | 1551.674 | 1.615 |
| 768x768 | 1 | yes | 0.178 | 1.009 | 1563.044 | 2.265 | 1593.746 | 2.081 |
| 768x768 | 2 | yes | 0.178 | 1.009 | 1764.919 | 1.746 | 1746.792 | 1.616 |
| 768x768 | 4 | yes | 0.577 | 1.028 | 2146.479 | 1.461 | 2197.620 | 1.404 |
| 1024x1024 | 1 | yes | 0.178 | 1.008 | 1659.675 | 1.772 | 1671.210 | 1.665 |
| 1024x1024 | 2 | yes | 0.178 | 1.008 | 2146.927 | 1.497 | 2168.413 | 1.436 |
| 1024x1024 | 4 | yes | 0.874 | 1.040 | 3287.534 | 1.376 | 3408.828 | 1.345 |

## Interpretation

- HBM comparison includes both resident LoRA storage and request-time LoRA tensors, because the requested comparison is Base Model versus Warm-LoRA.
- Denoise CUDA time is the sum of measured `dit_step_end.denoise_cuda_event_ms` events for the measured burst; it is not a theoretical FLOP estimate.
- A valid scaling point requires both states to complete and the actual batch to reach the requested batch. Missing or failed cells remain NOT MEASURED.
- These results isolate local All-Cloud resource effects; they do not measure Edge RPC or communication latency.

## Raw Data

- `lora_vs_base_resource_matrix_20260816.csv`
- `lora_vs_base_resource_deltas_20260816.csv`
- `lora_vs_base_hbm_20260816.png`
- `lora_vs_base_compute_20260816.png`
