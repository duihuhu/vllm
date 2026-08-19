# LoRA Compute Breakdown (CUDA Event)

## Scope

- [Measured] GPU single-request control: TP=1, DP=1, B=1, C=1, 1024x1024, 8 denoise steps.
- Base-only and Warm-LoRA both preload the same resident adapter and therefore execute the same LoRA wrapper modules; Base sends `lora_request=None`, Warm activates slot 0.
- Each interval uses CUDA Events on the existing denoise compute stream. No per-operation `synchronize()` is called; all events resolve after the runner's existing per-step synchronization.
- `lora_total` encloses its sub-operations, so it must not be added to the atomic rows. Its remainder is reported as unattributed dispatch/Python/event gap.

## Validation

- Replicates requested: 3 per state.
- Validation failures: 0.
- None.

## Request-Level CUDA Time

| State | Denoise CUDA (ms) | Base GEMM (ms) | LoRA total (ms) | Atomic LoRA (ms) | LoRA unattributed (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 2152.474 | 1650.234 | 0.000 | 0.000 | 0.000 |
| warm | 4456.275 | 1743.370 | 1312.641 | 0.000 | 1312.641 |

- Warm minus Base denoise CUDA: 2303.800 ms.
- Warm LoRA-path share of Warm-minus-Base: 56.98%.

## Operation Breakdown (Warm)

| Operation | Mean CUDA per request (ms) | Events/request | Mean/event (ms) |
| --- | ---: | ---: | ---: |
| base_gemm | 1743.370 | 1352 | 1.289 |
| lora_total | 1312.641 | 1088 | 1.206 |
| transformer_block | 4405.565 | 272 | 16.197 |

## Highest-Cost Warm LoRA Modules

| Module | Mean LoRA total per request (ms) | Events/request |
| --- | ---: | ---: |
| transformer.layers.19.feed_forward.w13 | 14.958 | 8 |
| transformer.layers.2.feed_forward.w13 | 14.735 | 8 |
| transformer.layers.1.feed_forward.w13 | 14.714 | 8 |
| transformer.layers.0.feed_forward.w13 | 14.709 | 8 |
| transformer.layers.6.feed_forward.w13 | 14.702 | 8 |
| transformer.noise_refiner.0.feed_forward.w13 | 14.682 | 8 |
| transformer.layers.7.feed_forward.w13 | 14.652 | 8 |
| transformer.layers.8.feed_forward.w13 | 14.648 | 8 |
| transformer.layers.29.feed_forward.w13 | 14.632 | 8 |
| transformer.layers.3.feed_forward.w13 | 14.629 | 8 |
| transformer.noise_refiner.1.feed_forward.w13 | 14.622 | 8 |
| transformer.layers.5.feed_forward.w13 | 14.621 | 8 |
| transformer.layers.9.feed_forward.w13 | 14.589 | 8 |
| transformer.layers.4.feed_forward.w13 | 14.568 | 8 |
| transformer.layers.18.feed_forward.w13 | 14.507 | 8 |
| transformer.layers.15.feed_forward.w13 | 14.489 | 8 |
| transformer.layers.27.feed_forward.w13 | 14.486 | 8 |
| transformer.layers.16.feed_forward.w13 | 14.482 | 8 |
| transformer.layers.26.feed_forward.w13 | 14.479 | 8 |
| transformer.layers.23.feed_forward.w13 | 14.474 | 8 |

## Raw Outputs

- `results/summary/lora_compute_breakdown_20260816_low_replicates.csv`
- `results/summary/lora_compute_breakdown_20260816_low_events.csv`
- `results/summary/lora_compute_breakdown_20260816_low_by_operation.csv`
- `results/summary/lora_compute_breakdown_20260816_low_by_module.csv`
- `results/summary/lora_compute_breakdown_20260816_low_by_block.csv`
