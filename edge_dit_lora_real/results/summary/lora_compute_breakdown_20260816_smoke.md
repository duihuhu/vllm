# LoRA Compute Breakdown (CUDA Event)

## Scope

- [Measured] GPU single-request control: TP=1, DP=1, B=1, C=1, 1024x1024, 8 denoise steps.
- Base-only and Warm-LoRA both preload the same resident adapter and therefore execute the same LoRA wrapper modules; Base sends `lora_request=None`, Warm activates slot 0.
- Each interval uses CUDA Events on the existing denoise compute stream. No per-operation `synchronize()` is called; all events resolve after the runner's existing per-step synchronization.
- `lora_total` encloses its sub-operations, so it must not be added to the atomic rows. Its remainder is reported as unattributed dispatch/Python/event gap.

## Validation

- Replicates requested: 1 per state.
- Validation failures: 1.
- base rep0: unexpected active LoRA operations

## Request-Level CUDA Time

| State | Denoise CUDA (ms) | Base GEMM (ms) | LoRA total (ms) | Atomic LoRA (ms) | LoRA unattributed (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 5738.156 | 1733.264 | 2909.014 | 1536.709 | 1372.305 |
| warm | 6251.353 | 1743.484 | 3308.708 | 1711.037 | 1597.671 |

- Warm minus Base denoise CUDA: 513.198 ms.
- Warm LoRA-path share of Warm-minus-Base: 644.72%.

## Operation Breakdown (Warm)

| Operation | Mean CUDA per request (ms) | Events/request | Mean/event (ms) |
| --- | ---: | ---: | ---: |
| base_gemm | 1743.484 | 1352 | 1.290 |
| lora_a_gemm | 157.110 | 1904 | 0.083 |
| lora_b_gemm | 117.062 | 1904 | 0.061 |
| lora_input_gather | 239.862 | 1904 | 0.126 |
| lora_output_gather | 279.894 | 1904 | 0.147 |
| lora_residual_add | 135.959 | 1904 | 0.071 |
| lora_routing_prepare | 136.607 | 1088 | 0.126 |
| lora_row_mask | 81.894 | 1904 | 0.043 |
| lora_slot_unique | 269.783 | 1088 | 0.248 |
| lora_total | 3308.708 | 1088 | 3.041 |
| lora_writeback | 292.867 | 1904 | 0.154 |
| transformer_block | 6194.678 | 272 | 22.775 |

## Highest-Cost Warm LoRA Modules

| Module | Mean LoRA total per request (ms) | Events/request |
| --- | ---: | ---: |
| transformer.layers.11.attention.to_qkv | 1124.432 | 8 |
| transformer.layers.23.attention.to_qkv | 43.007 | 8 |
| transformer.noise_refiner.0.attention.to_qkv | 41.866 | 8 |
| transformer.layers.6.attention.to_qkv | 29.784 | 8 |
| transformer.noise_refiner.1.attention.to_qkv | 28.475 | 8 |
| transformer.layers.14.feed_forward.w13 | 28.110 | 8 |
| transformer.layers.2.attention.to_qkv | 24.509 | 8 |
| transformer.layers.7.attention.to_qkv | 24.373 | 8 |
| transformer.layers.5.attention.to_qkv | 24.107 | 8 |
| transformer.layers.24.attention.to_qkv | 24.014 | 8 |
| transformer.layers.22.attention.to_qkv | 23.994 | 8 |
| transformer.layers.21.attention.to_qkv | 23.755 | 8 |
| transformer.layers.20.attention.to_qkv | 23.705 | 8 |
| transformer.layers.26.attention.to_qkv | 23.703 | 8 |
| transformer.layers.28.attention.to_qkv | 23.655 | 8 |
| transformer.layers.19.attention.to_qkv | 23.618 | 8 |
| transformer.layers.27.attention.to_qkv | 23.585 | 8 |
| transformer.layers.25.attention.to_qkv | 23.521 | 8 |
| transformer.layers.0.attention.to_qkv | 23.088 | 8 |
| transformer.layers.17.attention.to_qkv | 22.993 | 8 |

## Raw Outputs

- `results/summary/lora_compute_breakdown_20260816_smoke_replicates.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke_events.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke_by_operation.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke_by_module.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke_by_block.csv`
