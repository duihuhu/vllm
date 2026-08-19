#!/usr/bin/env bash
set -u -o pipefail
export CUDA_VISIBLE_DEVICES=0
export VLLM_OMNI_EXPERIMENT_FLOPS=1
python scripts/run_real_batch_gate.py \
  --mode all_cloud \
  --batch-size 1 \
  --client-concurrency 1 \
  --configured-max-batch-size 1 \
  --base-only-request-count 0 \
  --warmup-runs 1 \
  --measured-runs 1 \
  --model /data/models/Tongyi-MAI--Z-Image-Turbo \
  --deploy-config configs/cloud/z_image_cloud_clean.yaml \
  --height 512 \
  --width 512 \
  --num-inference-steps 8 \
  --guidance-scale 0.0 \
  --devices 0 \
  --resident-lora-count 2 \
  --resident-gpu-lora-count 1 \
  --resident-lora-path adapters/derived/zimage_distill_patch_vllm \
  --lora-path adapters/derived/zimage_distill_patch_vllm \
  --active-lora-int-id 2 \
  --cold-source-lora-int-id 1 \
  --cold-lora-before-measured \
  --run-id lora_vs_base_resource_cold_smoke_20260817_cold_512_b1
