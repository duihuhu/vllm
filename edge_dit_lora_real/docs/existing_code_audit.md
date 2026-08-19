# Existing Code Audit

Date: 2026-08-09

## Current Repository State

The working directory `edge_dit_lora_real` currently contains:

- `adapters/catalog/`
- `logs/`
- prompt / instruction markdown files
- `实验设计.pdf`

It does not yet contain a full experiment implementation for the PDF-defined
Experiment 1-5 workflow.

## Read-only `.bak` Audit

Reference directory:

- `/home/hucc/cyn/vllm/edge_dit_lora_real.bak`

### What Exists In `.bak`

- Utility scripts for adapter loading and synthetic adapter generation
- A persistent edge worker for remote residual computation
- Several older experiments and simulations:
  - provider smoke
  - runtime residual smoke
  - remote communication probes
  - scheduler/cost simulation
  - E2E baseline simulation

### What Is Reusable

- `dit_lora_common.py`
  - Useful for adapter inspection and synthetic adapter generation
- `edge_dit_lora_worker.py`
  - Useful as a remote residual worker baseline
- `edge_exp_common.py`
  - Useful for local/edge provider smoke and worker startup
- `exp11_multi_adapter_scheduler_sim.py`
  - Useful as a reference for Zipf trace simulation and LRU accounting

### Why `.bak` Cannot Be Reused Blindly

- Experiment numbering does not match the new PDF.
- Several scripts are motivation probes or cost-anchored simulations rather
  than the exact Experiments 1-4 required now.
- The old work assumes standard LoRA A/B paths more often than the current
  `flow-dpo` adapter actually supports.
- Old artifacts/results are explicitly not trusted by the task definition.

## Main Gaps Against The PDF

### Experiment 1

- Missing a clean requests/manifest pipeline tied to the PDF fields.
- Missing formal raw-data outputs for:
  - concurrent distinct LoRAs
  - hit/miss rate
  - eviction count
  - load latency
  - HBM / CPU usage
  - throughput and latency summaries

### Experiment 2

- Missing a dedicated warm/cold/no-LoRA stage-by-stage profile script aligned
  to Z-Image-Turbo serving flow.
- Missing a controlled decomposition that explicitly reports:
  - lookup
  - disk->CPU
  - deserialize
  - CPU->GPU activation
  - text encoder
  - base DiT compute
  - LoRA compute
  - VAE decode
  - total JCT

### Experiment 3

- Missing a single canonical activation-communication measurement script for:
  - naive per-layer transfer
  - deduplicated lower bound
  - network sweep bookkeeping

### Experiment 4

- Missing a formal "replay experiment 1 trace" cost/energy runner and
  associated processed analysis.

### Experiment 5

- Missing the research report and source-backed evidence set.

## Key Technical Risk Found Early

- `z-image-turbo-flow-dpo` is not standard LoRA A/B; it is LoKr-structured.
- `zimage_distill_patch` is standard LoRA A/B.
- Any cloud-edge residual experiment that requires A/B factorization cannot
  simply treat the two real adapters symmetrically.

## Initial Implementation Direction

- Build a new experiment framework inside this repo.
- Reuse validated utility ideas from `.bak`, but re-run all outputs from
  scratch.
- Treat `distill_patch` as the primary real standard-LoRA profiling target.
- Treat `flow-dpo` either through a dedicated compatibility path or as a design
  mismatch requiring explicit reporting.
