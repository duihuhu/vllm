# Single-Request Base / Warm-LoRA / Cold-LoRA Comparison

`[Measured, single GPU, C=1, B=1]` Fresh vLLM-Omni engine per replicate; GPU2, TP=1, DP=1, 1024x1024, eight denoise steps, one measured request, 3 independent replicates per state.

| State | Mean wall (ms) | Median wall (ms) | Mean CUDA denoise (ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap in/out |
|---|---:|---:|---:|---:|---:|---:|
| Base-only | 3839.192 | 4008.857 | 3379.894 | 459.298 | 21.586 | 0.0 / 0.0 |
| Warm-LoRA | 6051.082 | 6228.670 | 5403.494 | 647.588 | 21.973 | 0.0 / 0.0 |
| Cold-LoRA | 6012.549 | 5898.533 | 4995.242 | 1017.307 | 21.973 | 1.0 / 1.0 |

## Interpretation

- Warm-LoRA minus Base-only wall time: **2211.890 ms (57.61%)**. CUDA denoise increases by **2023.600 ms** and non-denoise request time by **188.291 ms**. Most of the observed Warm overhead is therefore LoRA residual/routing work inside the DiT steps, not loading.
- Cold-LoRA minus Warm-LoRA wall time: **-38.533 ms (-0.64%)**. This raw total is not a detectable cold penalty because fresh-engine CUDA denoise time shifted by **-408.252 ms** in the opposite direction.
- After separating CUDA denoise, Cold adds **369.719 ms** of non-denoise request time. The independently instrumented swap-in mean is **366.374 ms**; the difference is only **3.345 ms**. This is direct evidence of request-path LoRA memory-management cost.
- `cache_add` and `gpu_preload` occur before the measured request and are reported separately; they are not added to request wall latency.
- CUDA Event denoise time measures synchronized GPU work for the eight DiT steps. `wall - CUDA denoise` also contains scheduler, VAE/output, Python and request-lifecycle overhead, so it is not a pure memory-management timer.

## Replicates

| State | Rep | Wall (ms) | CUDA denoise (ms) | Non-denoise (ms) | Swap in/out | Swap-in telemetry (ms) | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Base-only | 0 | 4008.857 | 3570.241 | 438.616 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_base_20260816T105014Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 0 | 6531.525 | 5445.806 | 1085.720 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_warm_20260816T105014Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 0 | 6241.871 | 4823.671 | 1418.200 | 1 / 1 | 439.460 | `results/raw/c_peak/single_req_valid_cold_20260816T105014Z_rep0/all_cloud/client_1_batch_1/result.json` |
| Base-only | 1 | 4045.555 | 3533.988 | 511.567 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_base_20260816T105014Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 1 | 6228.670 | 5810.030 | 418.641 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_warm_20260816T105014Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 1 | 5897.243 | 5182.554 | 714.689 | 1 / 1 | 241.801 | `results/raw/c_peak/single_req_valid_cold_20260816T105014Z_rep1/all_cloud/client_1_batch_1/result.json` |
| Base-only | 2 | 3463.163 | 3035.454 | 427.709 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_base_20260816T105014Z_rep2/all_cloud/client_1_batch_1/result.json` |
| Warm-LoRA | 2 | 5393.050 | 4954.646 | 438.404 | 0 / 0 | 0.000 | `results/raw/c_peak/single_req_valid_warm_20260816T105014Z_rep2/all_cloud/client_1_batch_1/result.json` |
| Cold-LoRA | 2 | 5898.533 | 4979.501 | 919.032 | 1 / 1 | 417.860 | `results/raw/c_peak/single_req_valid_cold_20260816T105014Z_rep2/all_cloud/client_1_batch_1/result.json` |

Experiment stamp: `20260816T105014Z`.
