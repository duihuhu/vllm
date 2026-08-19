#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <run-prefix> [device] [replicates]" >&2
  exit 2
fi

run_prefix="$1"
device="${2:-0}"
replicates="${3:-1}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
status_path="${project_root}/results/raw/${run_prefix}_command_status.tsv"

mkdir -p "${project_root}/results/raw"
printf 'utc\tcase\treplicate\texit_code\n' > "${status_path}"

common_args=(
  --mode all_cloud
  --topology-name SINGLE_GPU_LORA_CAUSAL_ATTRIBUTION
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
  for test_case in base route_only route_gather compute_no_writeback warm warm_host_cached; do
    extra_args=()
    case "${test_case}" in
      base)
        extra_args+=(--base-only-request-count 1)
        ;;
      route_only|route_gather|compute_no_writeback)
        extra_args+=(--lora-diagnostic-mode "${test_case}")
        ;;
      warm_host_cached)
        extra_args+=(--lora-route-unique-mode host_cached)
        ;;
    esac
    set +e
    VLLM_OMNI_LORA_COMPUTE_BREAKDOWN=1 \
      VLLM_OMNI_LORA_NVTX_RANGES=1 \
      python scripts/run_real_batch_gate.py \
      "${common_args[@]}" \
      "${extra_args[@]}" \
      --run-id "${run_prefix}_${test_case}_rep${replicate}"
    code=$?
    set -e
    printf '%s\t%s\t%s\t%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${test_case}" "${replicate}" "${code}" \
      >> "${status_path}"
    if [[ "${code}" -ne 0 ]]; then
      exit "${code}"
    fi
  done
done

python scripts/build_lora_causal_attribution_summary.py \
  --run-prefix "${run_prefix}"
