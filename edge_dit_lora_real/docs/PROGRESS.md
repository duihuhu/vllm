# Progress

Date: 2026-08-10

## Current Status

- Stage: final real LoRA-component measurement completed
- Current experiment: six-data collection and analysis complete

## Completed

- Confirmed the formal cloud environment: `vllm-adapter`, `vllm-env`, and a
  single selected RTX 5090.
- Authenticated to the Jetson, activated the required environment, and
  verified CUDA device `Orin`.
- Preserved the adapter-format finding: `zimage_distill_patch` is standard
  A/B LoRA; `z-image-turbo-flow-dpo` is LoKr and is excluded from the residual
  RPC implementation.
- Added a real TCP profile worker and a cloud measurement runner.
- Loaded ten separate edge catalog identities backed by real standard-LoRA
  weights and verified the edge worker on port `9263`.
- Recorded real cloud-GPU residency, real TCP bytes, cloud/edge stage timings,
  ten-way concurrent access, component capacity, and ten-request GPU-hour/cost
  figures.
- Generated the raw, processed, table, and Markdown report artifacts.

## Scope

- The final request is a real standard-LoRA residual RPC, not a simulated
  network transfer.
- The capacity and cost figures cover the LoRA residual component only. They
  do not claim full Z-Image end-to-end admission or cost savings.
- The current synchronous path is network dominated; a future full-image
  experiment needs an asynchronous or batched provider.

## Artifacts

- `result/raw/final_real/20260810T031717Z/measurements.json`
- `result/processed/final_real_measurements.json`
- `result/tables/six_required_data_summary.json`
- `docs/final_real_measurement_report.md`
