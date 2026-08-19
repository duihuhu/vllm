# LoRA Compute Breakdown (CUDA Event)

## Scope

- [Measured] GPU single-request control: TP=1, DP=1, B=1, C=1, 1024x1024, 8 denoise steps.
- Base-only and Warm-LoRA both preload the same resident adapter and therefore execute the same LoRA wrapper modules; Base sends `lora_request=None`, Warm activates slot 0.
- Each interval uses CUDA Events on the existing denoise compute stream. No per-operation `synchronize()` is called; all events resolve after the runner's existing per-step synchronization.
- `lora_total` encloses its sub-operations, so it must not be added to the atomic rows. Its remainder is reported as unattributed dispatch/Python/event gap.

## Validation

- Replicates requested: 1 per state.
- Validation failures: 0.
- None.

## Request-Level CUDA Time

| State | Denoise CUDA (ms) | Base GEMM (ms) | LoRA total (ms) | Atomic LoRA (ms) | LoRA unattributed (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 2144.149 | 1647.335 | 0.000 | 0.000 | 0.000 |
| warm | 5896.917 | 1737.241 | 1923.671 | 1524.328 | 399.343 |

- Warm minus Base denoise CUDA: 3752.768 ms.
- Warm LoRA-path share of Warm-minus-Base: 51.26%.

## Operation Breakdown (Warm)

| Operation | Mean CUDA per request (ms) | Events/request | Mean/event (ms) |
| --- | ---: | ---: | ---: |
| base_gemm | 1737.241 | 1352 | 1.285 |
| lora_a_gemm | 149.738 | 1904 | 0.079 |
| lora_b_gemm | 107.959 | 1904 | 0.057 |
| lora_input_gather | 210.828 | 1904 | 0.111 |
| lora_output_gather | 244.984 | 1904 | 0.129 |
| lora_residual_add | 132.454 | 1904 | 0.070 |
| lora_routing_prepare | 117.043 | 1088 | 0.108 |
| lora_row_mask | 75.046 | 1904 | 0.039 |
| lora_slot_unique | 222.555 | 1088 | 0.205 |
| lora_total | 1923.671 | 1088 | 1.768 |
| lora_writeback | 263.721 | 1904 | 0.139 |
| transformer_block | 5847.501 | 272 | 21.498 |

## Highest-Cost Warm LoRA Modules

| Module | Mean LoRA total per request (ms) | Events/request |
| --- | ---: | ---: |
| transformer.noise_refiner.1.attention.to_qkv | 24.621 | 8 |
| transformer.layers.28.attention.to_qkv | 23.467 | 8 |
| transformer.layers.0.attention.to_qkv | 22.008 | 8 |
| transformer.noise_refiner.0.attention.to_qkv | 21.975 | 8 |
| transformer.layers.29.attention.to_qkv | 21.813 | 8 |
| transformer.layers.3.attention.to_qkv | 21.765 | 8 |
| transformer.layers.1.attention.to_qkv | 21.621 | 8 |
| transformer.layers.5.attention.to_qkv | 21.434 | 8 |
| transformer.layers.7.attention.to_qkv | 21.273 | 8 |
| transformer.layers.2.attention.to_qkv | 21.217 | 8 |
| transformer.layers.4.attention.to_qkv | 21.008 | 8 |
| transformer.layers.8.attention.to_qkv | 20.900 | 8 |
| transformer.noise_refiner.0.feed_forward.w13 | 20.743 | 8 |
| transformer.layers.22.attention.to_qkv | 20.634 | 8 |
| transformer.layers.26.attention.to_qkv | 20.051 | 8 |
| transformer.layers.11.attention.to_qkv | 20.040 | 8 |
| transformer.layers.10.attention.to_qkv | 19.988 | 8 |
| transformer.layers.14.attention.to_qkv | 19.980 | 8 |
| transformer.context_refiner.0.attention.to_qkv | 19.954 | 8 |
| transformer.layers.27.attention.to_qkv | 19.933 | 8 |

## Raw Outputs

- `results/summary/lora_compute_breakdown_20260816_smoke2_replicates.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke2_events.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke2_by_operation.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke2_by_module.csv`
- `results/summary/lora_compute_breakdown_20260816_smoke2_by_block.csv`
