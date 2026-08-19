#!/usr/bin/env bash
set -u -o pipefail

prefix=${1:?usage: $0 RUN_PREFIX [GPU] [RESOLUTIONS] [BATCHES]}
gpu=${2:-0}
resolutions=${3:-512,768,1024}
batches=${4:-1,2,4}

mkdir -p results/raw/lora_vs_base_resource_matrix
status_file="results/raw/${prefix}_command_status.tsv"
log_dir="results/raw/${prefix}_logs"
mkdir -p "$log_dir"
if [[ ! -f "$status_file" ]]; then
  printf 'run_id\tstate\theight\twidth\trequested_batch\texit_code\tresult_path\tlog_path\n' > "$status_file"
fi

python_bin=${PYTHON:-python}
model=${MODEL:-/data/models/Tongyi-MAI--Z-Image-Turbo}
deploy_config=${DEPLOY_CONFIG:-configs/cloud/z_image_cloud_clean.yaml}
lora_path=${LORA_PATH:-adapters/derived/zimage_distill_patch_vllm}

run_one() {
  local state=$1
  local size=$2
  local batch=$3
  local run_id="${prefix}_${state}_${size}_b${batch}"
  local log_path="${log_dir}/${run_id}.log"
  local result_path="results/raw/c_peak/${run_id}/all_cloud/client_${batch}_batch_${batch}/result.json"
  if [[ -f "$result_path" ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" "existing" "$size" "$size" "$batch" 0 "$result_path" "$log_path" >> "$status_file"
    echo "[skip] $run_id: result already exists"
    return 0
  fi

  local -a cmd=(
    "$python_bin" scripts/run_real_batch_gate.py
    --mode all_cloud
    --batch-size "$batch"
    --client-concurrency "$batch"
    --configured-max-batch-size "$batch"
    --base-only-request-count "$batch"
    --warmup-runs 1
    --measured-runs 1
    --model "$model"
    --deploy-config "$deploy_config"
    --height "$size"
    --width "$size"
    --num-inference-steps 8
    --guidance-scale 0.0
    --devices "$gpu"
    --run-id "$run_id"
  )
  if [[ "$state" == warm ]]; then
    cmd+=(
      --base-only-request-count 0
      --resident-lora-count 1
      --resident-gpu-lora-count 1
      --resident-lora-path "$lora_path"
      --lora-path "$lora_path"
    )
  fi

  echo "[run] $run_id"
  printf '%q ' "${cmd[@]}" > "$log_path"
  printf '\n' >> "$log_path"
  CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >> "$log_path" 2>&1
  local code=$?
  if [[ $code -eq 0 && -f "$result_path" ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" "$state" "$size" "$size" "$batch" "$code" "$result_path" "$log_path" >> "$status_file"
    echo "[ok] $run_id"
  else
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run_id" "failed" "$size" "$size" "$batch" "$code" "$result_path" "$log_path" >> "$status_file"
    echo "[failed] $run_id exit=$code; continuing"
  fi
  return 0
}

IFS=',' read -r -a size_values <<< "$resolutions"
IFS=',' read -r -a batch_values <<< "$batches"
for size in "${size_values[@]}"; do
  for batch in "${batch_values[@]}"; do
    run_one base "$size" "$batch"
    run_one warm "$size" "$batch"
  done
done

echo "status: $status_file"
