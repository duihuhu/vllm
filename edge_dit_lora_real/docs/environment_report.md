# Environment Report

Date: 2026-08-09

## Scope

This report captures the preflight state for the official experiment
environments required by the design:

- Cloud host orchestration
- Cloud Docker container `vllm-adapter`
- Cloud conda env `vllm-env`
- Edge Jetson preflight status

## Host

- Repo path: `/home/hucc/cyn/vllm/edge_dit_lora_real`
- Host Python is not used as the official cloud benchmark runtime.
- Docker access requires `sudo` on this host.

## Cloud Docker

- Container: `vllm-adapter`
- Image: `nvcr.io/nvidia/pytorch:26.04-py3`
- Status on 2026-08-09: `Up 2 days`

### Container Mounts

- `/home/hucc` -> `/data`
- `/home/hucc/cyn/vllm` -> `/workspace`

### Project / Model / Adapter Paths In Container

- Project: `/workspace/edge_dit_lora_real`
- Base model: `/data/models/Tongyi-MAI--Z-Image-Turbo`
- Adapter 1: `/workspace/edge_dit_lora_real/adapters/catalog/z-image-turbo-flow-dpo`
- Adapter 2: `/workspace/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`

### Conda Runtime

- Conda root: `/root/miniconda3`
- Official env: `vllm-env`

### Package Versions

- Python: `3.10.20`
- PyTorch: `2.11.0+cu128`
- vLLM: `0.2.4.dev17135+gf0bd9922b.d20260804`
- diffusers: `0.38.0`
- transformers: `5.14.1`
- CUDA runtime: `12.8`
- cuDNN: `91900`

### GPU

- Detected GPUs in container: 4
- GPU model: `NVIDIA GeForce RTX 5090`
- Driver: `595.84`
- Reported memory per GPU: `32607 MiB`

### Notes

- The PDF assumes single-GPU experiments on RTX 5090 32GB. Formal runs must
  pin a single GPU explicitly.
- Observed during direct single-GPU Omni initialization on 2026-08-09:
  attention backend resolved to `CUDNN_ATTN`.

## Adapter Format Audit

### `z-image-turbo-flow-dpo`

- File size: `169691320` bytes
- `adapter_model.safetensors` exists
- Keys are `LoKr`-style:
  - `*.lokr_w1`
  - `*.lokr_w2`
  - `*.alpha`
- This is not a standard `lora_A/lora_B` PEFT LoRA payload.

### `zimage_distill_patch`

- File size: `317579544` bytes
- `adapter_model.safetensors` exists
- Keys are standard LoRA-style:
  - `*.lora_A.default.weight`
  - `*.lora_B.default.weight`

### Impact

- The experiment PDF refers to two "real LoRA" adapters, but the current
  `flow-dpo` artifact behaves as a real adapter with LoKr structure.
- This mismatch affects any experiment that assumes A/B residual decomposition
  or remote LoRA GEMM execution.
- This will be tracked in `docs/design_changes.md`.

## Edge Jetson

- Target host alias: `jetson-106-3`
- Target IP: `100.119.106.3`
- Target user: `test`
- Required project path: `/mnt/ssd/cyn/vllm/edge_dit_lora_real`
- Required env: `/mnt/ssd/cyn/vllm/.venv-vllm-jetson`

### Current Status

- Basic SSH reachability exists at the protocol level.
- Non-interactive login is not yet completed from this session because the host
  lacks a ready-made password automation helper and no local SSH key/config is
  present.
- Edge runtime/package/GPU/model checks are therefore still blocked pending a
  successful authenticated session.

### Blocker Classification

- Category: infrastructure / authentication automation
- Severity: partial blocker
- Impact:
  - Cloud-only experiments can proceed.
  - Real cloud-edge and pure-edge formal validation remain blocked until Jetson
    login succeeds.

## Cloud Runtime Compatibility Risk

- `vllm_omni.entrypoints.openai.api_server` currently fails to import because
  `vllm.entrypoints.scale_out` is missing in the installed vLLM tree.
- Direct `Omni` import works, but single-request initialization currently fails
  during worker startup because `DiffusionLoRAManager` tries to load a static
  LoRA from `/mnt/ssd/cyn/vllm/edge_dit_lora_real/adapters/catalog/zimage_distill_patch`,
  which is an Edge path, not a valid Cloud-container path.
- This indicates environment/config contamination between Cloud and Edge LoRA
  settings and is now a blocker for true cloud-side model execution.

## Required Follow-up

- Capture Jetson authenticated preflight.
- Record attention backend in the official cloud runtime.
- Record actual single-GPU selection for formal runs.
