#!/usr/bin/env bash
set -u -o pipefail

prefix=${1:?usage: $0 RUN_PREFIX [GPU] [RESOLUTIONS] [BATCHES] [STATES]}
gpu=${2:-0}
resolutions=${3:-512,768,1024}
batches=${4:-1,2,4,5,6}
states=${5:-base,warm}

host_python=${HOST_PYTHON:-../.venv/bin/python}
if [[ ! -x "$host_python" ]]; then
  echo "host Python not found: $host_python" >&2
  exit 2
fi
if ! sg docker -c 'docker info >/dev/null 2>&1'; then
  echo "Docker group access is required; run newgrp docker or use an account in group docker." >&2
  exit 2
fi

status_file="results/raw/${prefix}_command_status.tsv"
log_dir="results/raw/${prefix}_logs"
launch_dir="results/raw/${prefix}_launches"
mkdir -p "$log_dir" "$launch_dir"
if [[ ! -f "$status_file" ]]; then
  printf 'run_id\tstate\theight\twidth\trequested_batch\texit_code\tresult_path\tmetrics_path\tlog_path\n' > "$status_file"
fi

run_one() {
  local state=$1
  local size=$2
  local batch=$3
  local run_id="${prefix}_${state}_${size}_b${batch}"
  local result_path="results/raw/c_peak/${run_id}/all_cloud/client_${batch}_batch_${batch}/result.json"
  local metrics_path="${result_path%/result.json}/gpu_metrics_host.jsonl"
  local log_path="${log_dir}/${run_id}.log"
  local launch_path="${launch_dir}/${run_id}.sh"
  if [[ -f "$result_path" ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" existing "$size" "$size" "$batch" 0 "$result_path" "$metrics_path" "$log_path" >> "$status_file"
    echo "[skip] $run_id: result already exists"
    return 0
  fi

  mkdir -p "$(dirname "$metrics_path")"
  cat > "$launch_path" <<LAUNCH
#!/usr/bin/env bash
set -u -o pipefail
export CUDA_VISIBLE_DEVICES=$gpu
export VLLM_OMNI_EXPERIMENT_FLOPS=1
python scripts/run_real_batch_gate.py \\
  --mode all_cloud \\
  --batch-size $batch \\
  --client-concurrency $batch \\
  --configured-max-batch-size $batch \\
  --base-only-request-count $batch \\
  --warmup-runs 1 \\
  --measured-runs 1 \\
  --model /data/models/Tongyi-MAI--Z-Image-Turbo \\
  --deploy-config configs/cloud/z_image_cloud_clean.yaml \\
  --height $size \\
  --width $size \\
  --num-inference-steps 8 \\
  --guidance-scale 0.0 \\
  --devices $gpu \\
  --run-id $run_id
LAUNCH
  if [[ "$state" == warm || "$state" == cold ]]; then
    sed -i 's/--base-only-request-count [0-9]\+/--base-only-request-count 0/' "$launch_path"
  fi
  if [[ "$state" == warm ]]; then
    sed -i '/--run-id /i\  --resident-lora-count 1 \\\n  --resident-gpu-lora-count 1 \\\n  --resident-lora-path adapters/derived/zimage_distill_patch_vllm \\\n  --lora-path adapters/derived/zimage_distill_patch_vllm \\' "$launch_path"
  elif [[ "$state" == cold ]]; then
    sed -i 's/--warmup-runs 1/--warmup-runs 0/' "$launch_path"
    sed -i '/--run-id /i\  --resident-lora-count 4 \\\n  --resident-gpu-lora-count 2 \\\n  --mixed-lora-batch \\\n  --mixed-lora-working-set 2 \\\n  --mixed-lora-catalog adapters/derived/edge_replay_cloud_catalog \\\n  --lora-adapter-offset 2 \\\n  --minimum-distinct-lora-requests 1 \\\n  --lora-wave-count 2 \\\n  --require-gpu-slot-swap \\' "$launch_path"
  fi
  chmod +x "$launch_path"

  echo "[run] $run_id"
  "$host_python" scripts/sample_gpu_metrics.py \
    --device "$gpu" --output "$metrics_path" --interval-ms 100 \
    >"${log_path}.sampler" 2>&1 &
  local sampler_pid=$!
  sg docker -c "docker exec vllm-adapter bash -lc 'source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env && cd /workspace/edge_dit_lora_real && bash $launch_path'" >"$log_path" 2>&1
  local code=$?
  kill "$sampler_pid" 2>/dev/null || true
  wait "$sampler_pid" 2>/dev/null || true
  if [[ $code -eq 0 && -f "$result_path" ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" "$state" "$size" "$size" "$batch" "$code" "$result_path" "$metrics_path" "$log_path" >> "$status_file"
    echo "[ok] $run_id"
  else
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" failed "$size" "$size" "$batch" "$code" "$result_path" "$metrics_path" "$log_path" >> "$status_file"
    echo "[failed] $run_id exit=$code; continuing"
  fi
}

IFS=',' read -r -a size_values <<< "$resolutions"
IFS=',' read -r -a batch_values <<< "$batches"
IFS=',' read -r -a state_values <<< "$states"
for size in "${size_values[@]}"; do
  for batch in "${batch_values[@]}"; do
    for state in "${state_values[@]}"; do
      run_one "$state" "$size" "$batch"
    done
  done
done

echo "status: $status_file"
