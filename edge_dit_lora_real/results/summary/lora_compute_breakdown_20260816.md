# LoRA Compute Breakdown: Base vs Warm-LoRA

## Purpose

This experiment re-measures the unusually large Warm-LoRA denoise increment
reported on August 16, 2026. It separates Base GEMM, LoRA A GEMM, LoRA B GEMM,
residual addition, routing/indexing, and complete transformer-block time.

## Correctness Fix Applied Before Measurement

[Measured implementation finding] The first profiling smoke exposed a real
non-mixed scheduling bug: a Base-only request with a resident, preloaded adapter
could fall back to LoRA GPU slot 0 because no explicit batch-slot mapping was
installed. That invalid smoke is retained under
`results/raw/c_peak/lora_compute_breakdown_20260816_smoke_*` and is **not** used
below.

The fix is fail-closed:

- no mapping defaults to `(None,)`, never slot 0;
- Base-only explicitly maps every LoRA wrapper to `(None,)`;
- single-adapter Warm-LoRA explicitly maps wrappers to `(0,)`.

The valid post-fix smoke confirms Base emits no `lora_a_gemm`, `lora_b_gemm`, or
`lora_residual_add` interval, while Warm emits all three.

## Configuration

- [Measured] Docker `vllm-adapter`, Conda `vllm-env`, GPU0.
- [Measured] Z-Image-Turbo, TP=1, DP=1, B=1, C=1.
- [Measured] 1024x1024, eight denoise steps, one same-shape warm-up, one measured
  request per fresh engine.
- [Measured] Three fresh-engine repetitions for low-perturbation total timing.
- Base and Warm both register and preload the same rank-32, 238-module adapter.
  Only Warm activates slot 0; Base sends `lora_request=None`.

## Is Base GEMM Parallel with LoRA A/B?

No. [Measured implementation / code inspection] The current diffusion path uses
direct PyTorch operations on the same CUDA stream:

1. `base_layer.quant_method.apply(...)` queues the Base GEMM;
2. `selected_x @ A.T` queues LoRA A;
3. `lora_hidden @ B.T` queues LoRA B, which depends on A;
4. the residual add and indexed writeback depend on B.

There are no separate streams or overlap primitives around those operations.
Thus Base, A, B, residual add, and writeback are serialized in the current
implementation. A and B cannot be parallel because B consumes A's output.

## Low-Perturbation Total Timing

This pass records only Base GEMM, full block, and `lora_total`. It avoids per
atomic-operation event pairs, but it still is a profiling run; use the earlier
non-profiled 1.668 s Warm-minus-Base CUDA difference as the serving-latency
reference, not this row's 2.304 s difference.

| State | Denoise CUDA ms, mean of 3 | Base GEMM ms | Full LoRA path ms |
| --- | ---: | ---: | ---: |
| Base-only | 2152.474 | 1650.234 | 0.000 |
| Warm-LoRA | 4456.275 | 1743.370 | 1312.641 |
| Warm minus Base | 2303.800 | 93.136 | 1312.641 |

`lora_total` accounts for 56.98% of the low-perturbation Warm-minus-Base CUDA
difference. The remainder includes changed block execution, CPU submission gaps,
and the remaining event instrumentation. It must not be interpreted as a new
production serving latency.

## Fine-Grained CUDA Breakdown

One post-fix high-granularity trace records every LoRA application separately.
It contains 1,904 A/B/residual/gather/writeback events and 1,088 per-module
routing/total events for the eight denoise steps. The trace is deliberately not
used for end-to-end latency because the extra CUDA Event creation itself perturbs
submission timing. It is used for operation attribution.

| Warm-LoRA operation | CUDA ms/request | Share of atomic LoRA path |
| --- | ---: | ---: |
| LoRA A GEMM | 149.738 | 9.82% |
| LoRA B GEMM | 107.959 | 7.08% |
| **A+B GEMMs** | **257.697** | **16.91%** |
| Residual add | 132.454 | 8.69% |
| Row mask | 75.046 | 4.92% |
| Input gather | 210.828 | 13.83% |
| Output gather | 244.984 | 16.07% |
| Routing prepare | 117.043 | 7.68% |
| Slot `unique` | 222.555 | 14.60% |
| Indexed writeback | 263.721 | 17.30% |
| **Atomic LoRA path** | **1524.328** | **100.00%** |

## Interpretation

- [Measured] The large LoRA overhead is **not** explained primarily by LoRA
  matrix FLOPs: A+B GEMMs are about 257.697 ms in the fine trace, 16.91% of the
  atomic LoRA path.
- [Measured] Non-GEMM routing/indexing/memory operations total 1,134.177 ms
  (74.40%): repeated `unique`, boolean-mask gathers, output gathers, and indexed
  writeback dominate.
- [Measured] Residual addition is non-trivial (132.454 ms, 8.69%), but it is
  smaller than either output gather or writeback.
- [Measured implementation fact] A 1024x1024 request reaches 136 wrapped linear
  applications per denoise step and 1,088 across eight steps. A small per-call
  overhead is therefore amplified substantially.
- [Conclusion] The previous approximately 1.67 s non-profiled CUDA increase is
  credible as **current implementation overhead**, but it is not an inherent
  cost of rank-32 LoRA GEMMs. The principal optimization targets are fused or
  batched LoRA application, avoiding per-wrapper `unique`/mask/indexing, and
  eliminating gather-plus-indexed-writeback intermediates. Simply parallelizing
  A and B is invalid because of their data dependency; Base/LoRA overlap would
  require a redesigned multi-stream implementation and careful output
  synchronization.

## Per-Module and Per-Block Results

The complete runtime-derived matrix/module/block data are intentionally kept as
CSV rather than truncated into a report table:

- Low-perturbation per block: `results/summary/lora_compute_breakdown_20260816_low_by_block.csv`
- Low-perturbation per module: `results/summary/lora_compute_breakdown_20260816_low_by_module.csv`
- Fine per block: `results/summary/lora_compute_breakdown_20260816_smoke2_by_block.csv`
- Fine per module and operation: `results/summary/lora_compute_breakdown_20260816_smoke2_by_module.csv`
- Fine raw CUDA Event rows, including shapes and slot/slice identity: `results/summary/lora_compute_breakdown_20260816_smoke2_events.csv`

## Raw Results

- Low-perturbation result manifests: `results/raw/c_peak/lora_compute_breakdown_20260816_low_*`
- Low-perturbation command status: `results/raw/lora_compute_breakdown_20260816_low_command_status.tsv`
- Fine valid smoke manifests: `results/raw/c_peak/lora_compute_breakdown_20260816_smoke2_*`
- Fine valid summary: `results/summary/lora_compute_breakdown_20260816_smoke2.md`
