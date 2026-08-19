#!/usr/bin/env bash
# Wait for an entirely idle four-GPU host, then run the guarded Exp4/Exp5 plan.
set -euo pipefail

INTERVAL_MINUTES=30
MAX_WAIT_MINUTES=120
MEMORY_THRESHOLD_MIB=100
CONTAINER_NAME=vllm-adapter
CONTAINER_PROJECT=/workspace/edge_dit_lora_real
EXP4_MATRIX_ID=""
EXP5_MATRIX_ID=""

usage() {
  cat <<'EOF'
Usage: scripts/run_exp4_exp5_when_gpus_free.sh [options]

Waits until every visible GPU uses at most the configured memory threshold.
It never kills, resets, or otherwise changes external GPU processes.

Options:
  --interval-minutes N       Poll interval (default: 30)
  --max-wait-minutes N       Total wait limit (default: 120)
  --memory-threshold-mib N   Idle threshold per GPU (default: 100)
  --container NAME           Docker container (default: vllm-adapter)
  --container-project PATH   Project path in container
  --exp4-matrix-id ID        Stable Exp4 output ID (default: UTC timestamp)
  --exp5-matrix-id ID        Stable Exp5 output ID (default: UTC timestamp)
  --help                     Show this help
EOF
}

while (($#)); do
  case "$1" in
    --interval-minutes) INTERVAL_MINUTES=$2; shift 2 ;;
    --max-wait-minutes) MAX_WAIT_MINUTES=$2; shift 2 ;;
    --memory-threshold-mib) MEMORY_THRESHOLD_MIB=$2; shift 2 ;;
    --container) CONTAINER_NAME=$2; shift 2 ;;
    --container-project) CONTAINER_PROJECT=$2; shift 2 ;;
    --exp4-matrix-id) EXP4_MATRIX_ID=$2; shift 2 ;;
    --exp5-matrix-id) EXP5_MATRIX_ID=$2; shift 2 ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi is unavailable; cannot safely check GPU idleness." >&2
  exit 1
fi
if ! docker ps >/dev/null 2>&1; then
  echo "Docker daemon access is required for formal Cloud runs." >&2
  echo "Grant this user Docker access, then rerun this script." >&2
  exit 1
fi
if ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Container $CONTAINER_NAME is not available." >&2
  exit 1
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
EXP4_MATRIX_ID=${EXP4_MATRIX_ID:-exp4_multigpu_placement_${stamp}}
EXP5_MATRIX_ID=${EXP5_MATRIX_ID:-exp5_multigpu_warm_cold_${stamp}}
max_attempts=$((MAX_WAIT_MINUTES / INTERVAL_MINUTES + 1))

for ((attempt=1; attempt<=max_attempts; attempt++)); do
  mapfile -t usage_mib < <(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  )
  if ((${#usage_mib[@]} != 4)); then
    echo "Expected four GPUs, found ${#usage_mib[@]}. Refusing to start." >&2
    exit 1
  fi
  all_idle=1
  for memory_mib in "${usage_mib[@]}"; do
    if ((memory_mib > MEMORY_THRESHOLD_MIB)); then
      all_idle=0
      break
    fi
  done
  printf '%s attempt=%d/%d gpu_memory_mib=%s threshold=%s
'     "$(date -Is)" "$attempt" "$max_attempts"     "$(IFS=,; echo "${usage_mib[*]}")" "$MEMORY_THRESHOLD_MIB"
  if ((all_idle)); then
    echo "All four GPUs are idle; starting formal Exp4 then Exp5."
    break
  fi
  if ((attempt == max_attempts)); then
    echo "Timed out waiting for all GPUs to become idle; no experiment started." >&2
    exit 3
  fi
  sleep "$((INTERVAL_MINUTES * 60))"
done

container_run() {
  docker exec "$CONTAINER_NAME" bash -lc '
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate vllm-env
    cd "$1"
    shift
    exec "$@"
  ' _ "$CONTAINER_PROJECT" "$@"
}

container_run python scripts/run_exp4_multigpu_placement_matrix.py   --matrix-id "$EXP4_MATRIX_ID" --execute --resume
container_run python scripts/run_exp5_multigpu_warm_cold_matrix.py   --matrix-id "$EXP5_MATRIX_ID" --execute --resume
container_run python scripts/build_exp4_exp5_causal_summary.py   "results/raw/exp4_multigpu_placement/$EXP4_MATRIX_ID/matrix_manifest.json"   "results/raw/exp5_multigpu_warm_cold/$EXP5_MATRIX_ID/matrix_manifest.json"
