# Design Changes

## 2026-08-09: Real Adapter Format Mismatch

- Original Design:
  - Two real LoRA adapters are treated as standard LoRA payloads that can be
    uniformly used in cache and remote-residual experiments.
- Problem:
  - `z-image-turbo-flow-dpo` is stored as `LoKr`-style weights
    (`lokr_w1/lokr_w2/alpha`) rather than standard `lora_A/lora_B`.
- Evidence:
  - Direct safetensors key inspection in the official cloud container.
- Change:
  - Treat `zimage_distill_patch` as the primary real standard-LoRA artifact for
    Experiments 2-4 unless `flow-dpo` gains a verified compatibility path.
  - Keep `flow-dpo` in the adapter audit and Experiment 1 catalog analysis, but
    do not assume it can be used in A/B residual benchmarking without
    verification.
- Reason:
  - Avoid silently mis-implementing the experiment by forcing a non-LoRA format
    through a LoRA-specific runtime.
- Result after re-run:
  - Pending.
