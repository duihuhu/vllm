# Single-Request Base / Warm-LoRA / Cold-LoRA Comparison

`[Measured, single GPU, C=1, B=1]` Fresh vLLM-Omni engine per replicate; GPU2, TP=1, DP=1, 1024x1024, eight denoise steps, one measured request, 5 independent replicates per state.

| State | Mean wall (ms) | Median wall (ms) | Mean CUDA denoise (ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap in/out |
|---|---:|---:|---:|---:|---:|---:|
| Base-only | 2467.822 | 2471.018 | 2124.163 | 343.658 | 21.586 | 0.0 / 0.0 |
| Warm-LoRA | 4147.825 | 4110.668 | 3791.764 | 356.061 | 21.973 | 0.0 / 0.0 |
| Cold-LoRA | 4792.529 | 4323.446 | 3783.954 | 1008.576 | 21.973 | 1.0 / 1.0 |

## Interpretation

- Warm-LoRA minus Base-only wall time: **1680.003 ms (68.08%)**. CUDA denoise increases by **1667.600 ms** and non-denoise request time by **12.403 ms**. Most of the observed Warm overhead is therefore LoRA residual/routing work inside the DiT steps, not loading.
- Cold-LoRA minus Warm-LoRA wall time: **644.705 ms (15.54%)**. With matched-shape warmup and alternating order, the measured total wall-time penalty is positive.
- After separating CUDA denoise, Cold adds **652.515 ms** of non-denoise request time. The independently instrumented swap-in mean is **665.177 ms**; the difference is only **-12.663 ms**. This is direct evidence of request-path LoRA memory-management cost.
- `cache_add` and `gpu_preload` occur before the measured request and are reported separately; they are not added to request wall latency.
- CUDA Event denoise time measures synchronized GPU work for the eight DiT steps. `wall - CUDA denoise` also contains scheduler, VAE/output, Python and request-lifecycle overhead, so it is not a pure memory-management timer.

## Replicates

| State | Rep | Wall (ms) | CUDA denoise (ms) | Non-denoise (ms) | Swap in/out | Swap-in telemetry (ms) | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Base-only | 0 | 2471.018 | 2117.207 | 353.812 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_base_20260816T113054Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 0 | 4085.924 | 3739.995 | 345.929 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_warm_20260816T113054Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 0 | 5139.221 | 3789.866 | 1349.355 | 1 / 1 | 1007.919 | `results/raw/c_peak/single_req_shape_cold_20260816T113054Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Base-only | 1 | 2480.077 | 2126.631 | 353.446 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_base_20260816T113054Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 1 | 4110.668 | 3783.185 | 327.483 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_warm_20260816T113054Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 1 | 4323.446 | 3768.612 | 554.834 | 1 / 1 | 220.412 | `results/raw/c_peak/single_req_shape_cold_20260816T113054Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Base-only | 2 | 2450.395 | 2124.976 | 325.419 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_base_20260816T113054Z_rep2/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 2 | 4266.136 | 3901.280 | 364.855 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_warm_20260816T113054Z_rep2/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 2 | 5883.036 | 3786.483 | 2096.552 | 1 / 1 | 1706.641 | `results/raw/c_peak/single_req_shape_cold_20260816T113054Z_rep2/all_cloud/client_1_batch_1/result.json` |
| Base-only | 3 | 2500.515 | 2125.734 | 374.781 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_base_20260816T113054Z_rep3/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 3 | 4199.529 | 3832.762 | 366.767 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_warm_20260816T113054Z_rep3/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 3 | 4310.228 | 3768.601 | 541.627 | 1 / 1 | 216.763 | `results/raw/c_peak/single_req_shape_cold_20260816T113054Z_rep3/all_cloud/client_1_batch_1/result.json` |
| Base-only | 4 | 2437.104 | 2126.269 | 310.834 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_base_20260816T113054Z_rep4/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 4 | 4076.867 | 3701.596 | 375.271 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_shape_warm_20260816T113054Z_rep4/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 4 | 4306.715 | 3806.206 | 500.509 | 1 / 1 | 174.152 | `results/raw/c_peak/single_req_shape_cold_20260816T113054Z_rep4/all_cloud/client_1_batch_1/result.json` |

Experiment stamp: `20260816T113054Z`.
