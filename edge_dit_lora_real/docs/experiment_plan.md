# Experiment Plan

Date: 2026-08-09

## Experiment 1

- Research Question:
  - As adapter working set grows, does the cloud system fail first because of
    HBM footprint, CPU-side cache misses, adapter switching, or scheduler
    contention, and how much sustainable request rate can offload recover?
- Hypothesis:
  - Small caches under larger working sets will sharply reduce hit rate and
    increase p95 latency; removing cloud-resident adapters should improve
    sustainable throughput when cache churn dominates.
- Inputs:
  - `lora_manifest.json`
  - `requests.jsonl`
  - 32-adapter catalog target
- Variables / Controls:
  - Working set: `4 / 8 / 16 / 32`
  - Cache size: `1 / 4 / 8 / 16 / 32`
  - Zipf alpha: `0 / 0.8 / 1.2`
  - Requests per config: `2000`
- Baseline:
  - Pure cloud GPU-resident
  - vLLM-Omni-style cloud CPU-cache baseline
  - Idealized cloud-edge upper bound
- Workload:
  - Synthetic arrival trace with fixed prompt template and adapter selection
- Metrics:
  - concurrent distinct loras
  - cache hit/miss rate
  - eviction count
  - lora load latency
  - GPU HBM usage
  - throughput
  - p50/p95/p99 latency
- Execution Procedure:
  - generate manifest
  - generate request traces
  - simulate / benchmark cache modes
  - validate raw accounting
  - produce figures and capacity summary
- Expected Outputs:
  - raw trace results
  - processed summaries
  - four motivation figures
- Validation Criteria:
  - cache accounting is internally consistent
  - workload sizes match the PDF
  - capacity metric is derived from recorded latency and error rate

## Experiment 2

- Research Question:
  - How expensive is LoRA itself relative to the base Z-Image-Turbo inference
    path, and where does cold-start overhead actually come from?
- Hypothesis:
  - Warm LoRA compute will be a small fraction of total GPU compute; cold-start
  - overhead will dominate when cache misses occur.
- Inputs:
  - One real standard LoRA adapter
  - Fixed prompt, resolution, steps, seed
- Variables / Controls:
  - Mode: `No-LoRA / Warm-LoRA / Cold-LoRA`
  - Repeats: `5`
- Baseline:
  - No-LoRA
- Workload:
  - single-request controlled profiling
- Metrics:
  - lookup
  - disk->CPU
  - deserialize
  - CPU->GPU activation
  - text encoder
  - base DiT compute
  - LoRA compute
  - scheduler
  - VAE decode
  - total JCT
  - LoRA compute share
- Execution Procedure:
  - run smoke
  - capture stage timing
  - repeat 5 times
  - remove first-run initialization contamination
- Expected Outputs:
  - stacked-bar figure
  - raw profile rows
- Validation Criteria:
  - warm/cold states are explicitly enforced
  - timing uses synchronization where needed

## Experiment 3

- Research Question:
  - Is remote LoRA activation transfer feasible, and how large is the true
    communication volume when measured from real hooked activations?
- Hypothesis:
  - Naive per-layer communication will be too expensive; deduplicated or
    coalesced transfer will substantially reduce the lower bound.
- Inputs:
  - One real standard LoRA adapter
  - Resolutions: `512 / 768 / 1024`
  - Network bandwidth / RTT sweep
- Variables / Controls:
  - naive vs deduplicated accounting
  - bandwidth and RTT scenarios
- Baseline:
  - naive transfer
- Workload:
  - hooked forward pass over real model activations
- Metrics:
  - TX / RX bytes
  - bytes per step / block / module
  - serialization time
  - edge compute time
  - transfer time
  - waiting time
  - total JCT
- Execution Procedure:
  - hook target modules
  - collect activation shapes
  - derive per-request communication
  - evaluate network scenarios
- Expected Outputs:
  - communication bar chart
  - bandwidth comparison table / figure
- Validation Criteria:
  - accounting is shape-driven, not parameter-estimated

## Experiment 4

- Research Question:
  - For the same 10-request trace, how do pure cloud, pure edge, and cloud-edge
    compare in cloud GPU-hour, energy, and request efficiency?
- Hypothesis:
  - Moving only LoRA away from cloud GPUs can reduce cloud GPU-hour without
    forcing the full base model onto the edge device.
- Inputs:
  - 10-request trace replayed from Experiment 1
  - power samples
  - pricing assumptions
- Variables / Controls:
  - deployment mode
- Baseline:
  - pure cloud
  - pure edge
- Workload:
  - fixed trace replay
- Metrics:
  - Cloud GPU-hour / 10 requests
  - Edge GPU-hour / 10 requests
  - Cloud / Edge energy
  - `$/10 requests`
  - requests per cloud-GPU-hour
- Execution Procedure:
  - replay shared trace
  - collect per-device runtime and power
  - compute energy and cost
- Expected Outputs:
  - cost table
  - efficiency comparison figures
- Validation Criteria:
  - same trace used across all modes
  - cost derived from measured time/power, not assumed percentages

## Experiment 5

- Research Question:
  - Why do personalized adapters create a privacy motivation for edge ownership
    rather than simple public-cloud storage?
- Hypothesis:
  - Prior work and public adapter metadata will show that a meaningful fraction
    of adapters are identity-, product-, or enterprise-sensitive.
- Inputs:
  - official papers
  - public LoRA metadata
- Variables / Controls:
  - adapter category
- Baseline:
  - public-style adapters as a lower-sensitivity group
- Workload:
  - literature review and metadata categorization
- Metrics:
  - personal/private ratio
  - privacy-sensitive category distribution
- Execution Procedure:
  - gather sources
  - categorize public metadata
  - summarize evidence
- Expected Outputs:
  - research report with citations
- Validation Criteria:
  - claims are source-backed and traceable
