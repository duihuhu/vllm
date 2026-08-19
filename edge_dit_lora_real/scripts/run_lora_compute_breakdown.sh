#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <run-prefix> [device] [replicates]" >&2
  exit 2
fi

run_prefix="$1"
device="${2:-0}"
replicates="${3:-3}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
status_path="${project_root}/results/raw/${run_prefix}_command_status.tsv"

mkdir -p "${project_root}/results/raw"
printf 'utc\tstate\treplicate\texit_code\n' > "${status_path}"

common_args=(
  --mode all_cloud
  --topology-name SINGLE_GPU_LORA_COMPUTE_BREAKDOWN
  --num-replicas 1
  --tensor-parallel-size 1
  --data-parallel-size 1
  --devices "${device}"
  --batch-size 1
  --client-concurrency 1
  --configured-max-batch-size 1
  --resident-lora-count 1
  --resident-gpu-lora-count 1
  --height 1024
  --width 1024
  --num-inference-steps 8
  --warmup-runs 1
  --measured-runs 1
)

for replicate in $(seq 0 "$((replicates - 1))"); do
  for state in base warm; do
    extra_args=()
    if [[ "${state}" == "base" ]]; then
      extra_args+=(--base-only-request-count 1)
    fi
    set +e
    VLLM_OMNI_LORA_COMPUTE_BREAKDOWN=1 \
      python scripts/run_real_batch_gate.py \
      "${common_args[@]}" \
      "${extra_args[@]}" \
      --run-id "${run_prefix}_${state}_rep${replicate}"
    code=$?
    set -e
    printf '%s\t%s\t%s\t%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${state}" "${replicate}" "${code}" \
      >> "${status_path}"
    if [[ "${code}" -ne 0 ]]; then
      exit "${code}"
    fi
  done
done
