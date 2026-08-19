# Two-Claim Evidence Summary — 2026-08-16

All values in this file are copied or derived from successful raw `result.json` files. Derived metrics use `throughput = 32 / burst_latency` where applicable.

## Claim 1 — HBM reduction and throughput

### Multi-GPU matched TP2DP2 point

| Placement | Peak HBM (GiB) | 32-request burst (s) | Throughput (image/s) | Swap-in/out | Replicates |
|---|---:|---:|---:|---:|---:|
| All-Cloud | 16.8207 | 313.241 | 0.10216 | 468 / 468 | 5 |
| Offload-Equivalent (`memory_only`) | 16.0066 | 125.515 | 0.25495 | 0 / 0 | 1 |

- HBM reduction: **0.814 GiB (4.84%)**.
- Throughput ratio: **2.50x**; relative increase **149.56%**.
- This is a measured memory-only capacity-isolation result, not a real Cloud-Edge RPC result. The Offload-Equivalent path also removes Cloud LoRA residual work and swap.

### Single-GPU Bmax corroboration

| Placement | B=5 peak HBM (GiB) | B=5 throughput (image/s) | B=6 outcome |
|---|---:|---:|---|
| All-Cloud | 27.351 | 0.2945 | CUDA OOM |
| Offload-Equivalent (`memory_only`) | 21.759 | 0.4003 | Worker/Engine failure |

The Bmax evidence shows lower HBM and higher B=5 throughput, but does not establish a higher stable Bmax: both paths have no valid B=6 completion.

## Claim 2 — Avoided LoRA loading and latency

### Single-GPU single-request compute/loading decomposition — corrected

`[Measured, single GPU, C=1, B=1]` GPU2, TP=1, DP=1, 1024x1024,
eight denoise steps, one same-shape warmup plus one measured request per fresh
vLLM-Omni engine and five independent replicates per state. The previous
`warmup-runs=0`, fixed-order result is retained as superseded audit data and is
not used here.

| State | Mean wall (ms) | Mean CUDA denoise (ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap-in/out |
|---|---:|---:|---:|---:|---:|
| Base-only | 2467.822 | 2124.163 | 343.658 | 21.586 | 0 / 0 |
| Warm-LoRA | 4147.825 | 3791.764 | 356.061 | 21.973 | 0 / 0 |
| GPU-Cold LoRA | 4792.529 | 3783.954 | 1008.576 | 21.973 | 1 / 1 |

- Warm minus Base wall time is **1680.003 ms (68.08%)**. CUDA denoise accounts
  for **1667.600 ms** of that increase, so the dominant cost is LoRA residual
  computation/routing during the eight DiT steps rather than loading.
- Corrected Cold minus Warm mean wall time is **+644.705 ms (15.54%)** and the
  median difference is **+212.778 ms (5.18%)**; all five paired Cold runs are
  slower. CUDA denoise differs by only `-7.810 ms`.
- After subtracting synchronized CUDA denoise time, Cold adds **652.515 ms**.
  The independently instrumented GPU-slot swap-in mean is **665.177 ms**, a
  difference of `12.663 ms`. This directly confirms a positive cold loading
  penalty in the request path.
- LoRA `cache_add` and initial GPU preloading happen before the request timer and
  are reported separately in the detailed CSV/JSON; they are not counted as
  request latency.

### Multi-GPU TP2DP2 Warm/Cold point

| State | Burst latency (s) | Throughput (image/s) | Swap-in/out | Replicates |
|---|---:|---:|---:|---:|
| Warm-LoRA | 158.656 | 0.20169 | 0 / 0 | 1 |
| Cold-LoRA | 169.916 | 0.18833 | 8 / 8 | 1 |

- Cold minus Warm latency: **11.260 s (7.10%)**.
- Throughput loss in Cold state: **6.63%**.
- This is real All-Cloud TP2DP2 service execution with actual GPU slot swap telemetry.

## Source files

- Claim 1 multi-GPU All-Cloud: `results/raw/c_peak/exp4_full_tp2dp2_20260815T135339Z_tp2dp2_all_cloud_final_selected_b5_c32/all_cloud/client_32_batch_5/result.json`
- Claim 1 multi-GPU Offload-Equivalent: `results/raw/c_peak/exp4_reduced_tp2dp2_offload_b5_c32_20260816T025418Z/offload_equivalent/client_32_batch_5/result.json`
- Claim 1 single-GPU Bmax All-Cloud: `results/raw/batch_gate/bmax_mixed_n31_k5_b5_strict_20260813T061000Z/all_cloud/client_5_batch_5/result.json`
- Claim 1 single-GPU Bmax Offload-Equivalent: `results/raw/batch_gate/bmax_offload_memory_only_20260812T100143Z/offload_equivalent/batch_5/result.json`
- Claim 2 TP2DP2 Warm: `results/raw/c_peak/exp5_reduced_tp2dp2_20260816T025418Z_tp2dp2_warm_lora_measured_00/all_cloud/client_32_batch_4/result.json`
- Claim 2 TP2DP2 Cold: `results/raw/c_peak/exp5_reduced_tp2dp2_20260816T025418Z_tp2dp2_cold_lora_measured_00/all_cloud/client_32_batch_4/result.json`
- Claim 2 single-request detail: `results/summary/single_request_base_warm_cold_20260816.md`
- Claim 2 single-request raw stamp: `results/raw/c_peak/single_req_valid_{base,warm,cold}_20260816T105014Z_rep{0,1,2}/all_cloud/client_1_batch_1/result.json`
- Corrected single-request detail: `results/summary/single_request_shape_warmup_20260816.md`
- Corrected single-request raw stamp: `results/raw/c_peak/single_req_shape_{base,warm,cold}_20260816T113054Z_rep{0,1,2,3,4}/all_cloud/client_1_batch_1/result.json`

## Figures

- HBM/throughput: `results/summary/claim1_hbm_throughput_evidence_20260816.png`
- Warm/cold latency/throughput: `results/summary/claim2_lora_loading_latency_evidence_20260816.png`
- Single-request compute/loading decomposition: `results/summary/single_request_base_warm_cold_latency_20260816.png`
- Corrected single-request decomposition: `results/summary/single_request_shape_warmup_latency_20260816.png`
