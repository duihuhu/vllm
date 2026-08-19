# Environment Validation

[Measured] Formal Cloud and Edge preflight completed on 2026-08-12.

## Cloud
- Container/environment: `vllm-adapter` / `vllm-env`.
- Python: `/root/miniconda3/envs/vllm-env/bin/python`.
- GPUs: `4` × RTX 5090 visible.
- Model: `/data/models/Tongyi-MAI--Z-Image-Turbo` (PASS).
- Both required Cloud LoRA directories: PASS.

## Edge
- Host: `test-desktop`.
- Project: `/mnt/ssd/cyn/vllm/edge_dit_lora_real`.
- Activated Python: `/mnt/ssd/hucc/vllm/.venv/bin/python`.
- Virtual environment recorded by activation: `/mnt/ssd/hucc/vllm/.venv`.
- GPU: `Orin`.
- Both required Edge LoRA directories: PASS.

## Boundary
- `vllm` is not installed in the recorded Edge environment; full Edge Z-Image serving is therefore NOT MEASURED.
