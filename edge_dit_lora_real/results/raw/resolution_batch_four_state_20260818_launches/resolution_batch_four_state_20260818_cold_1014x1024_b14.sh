#!/usr/bin/env bash
set -u -o pipefail
mount -o remount,size=1g /dev/shm 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=0
export VLLM_OMNI_EXPERIMENT_FLOPS=1
python scripts/run_real_batch_gate.py --batch-size 14 --client-concurrency 14 --configured-max-batch-size 14 --warmup-runs 1 --measured-runs 1 --model /data/models/Tongyi-MAI--Z-Image-Turbo --deploy-config configs/cloud/z_image_cloud_clean.yaml --height 1024 --width 1014 --num-inference-steps 8 --guidance-scale 0.0 --devices 0 --run-id resolution_batch_four_state_20260818_cold_1014x1024_b14 --mode all_cloud --base-only-request-count 0 --warmup-runs 0 --resident-lora-count 4 --resident-gpu-lora-count 2 --mixed-lora-batch --mixed-lora-working-set 2 --mixed-lora-catalog adapters/derived/edge_replay_cloud_catalog --lora-adapter-offset 2 --minimum-distinct-lora-requests 2 --lora-wave-count 2 --require-gpu-slot-swap
