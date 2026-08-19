#!/usr/bin/env bash
# Run Exp4 topologies consecutively under an externally reserved four-GPU window.
set -euo pipefail

INTERVAL_SECONDS=15
STABLE_IDLE_POLLS=3
MEMORY_THRESHOLD_MIB=100
CONTAINER_NAME=vllm-adapter
CONTAINER_PROJECT=/workspace/edge_dit_lora_real
TOPOLOGIES=DP4,TP2DP2
MATRIX_PREFIX=""
RESERVATION_ID=""
LOCK_FILE=/tmp/edge_dit_lora_exp4_reserved_sequence.lock

usage() {
  cat <<'USAGE'
Usage: scripts/run_exp4_reserved_topology_sequence.sh --reservation-id ID [options]

Runs the Exp4 DP4 and TP2DP2 matrices consecutively after all four GPUs have
been idle for a stable interval. It does not create CUDA dummy allocations,
change NVIDIA compute mode, kill external processes, or generate summaries.

An external GPU reservation/exclusive allocation is mandatory. The reservation
ID is an auditable operator-provided identifier; this script cannot itself stop
non-cooperating users from starting work during an engine restart.

Options:
  --reservation-id ID        Required external scheduler/admin reservation ID.
  --topologies CSV           Exp4 topology order (default: DP4,TP2DP2).
  --matrix-prefix PREFIX     Result matrix prefix (default: UTC timestamp).
  --interval-seconds N       GPU idle poll interval (default: 15).
  --stable-idle-polls N      Required consecutive idle polls (default: 3).
  --memory-threshold-mib N   Per-GPU idle threshold (default: 100).
  --container NAME           Formal Cloud container (default: vllm-adapter).
  --container-project PATH   Project path in container.
  --lock-file PATH           Cooperative controller lock path.
  --help                     Show this message.
USAGE
}

while (($#)); do
  case "$1" in
    --reservation-id) RESERVATION_ID=$2; shift 2 ;;
    --topologies) TOPOLOGIES=$2; shift 2 ;;
    --matrix-prefix) MATRIX_PREFIX=$2; shift 2 ;;
    --interval-seconds) INTERVAL_SECONDS=$2; shift 2 ;;
    --stable-idle-polls) STABLE_IDLE_POLLS=$2; shift 2 ;;
    --memory-threshold-mib) MEMORY_THRESHOLD_MIB=$2; shift 2 ;;
    --container) CONTAINER_NAME=$2; shift 2 ;;
    --container-project) CONTAINER_PROJECT=$2; shift 2 ;;
    --lock-file) LOCK_FILE=$2; shift 2 ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$RESERVATION_ID" ]]; then
  echo "Refusing to start without --reservation-id; a controller lock is not GPU exclusivity." >&2
  exit 2
fi
if ((INTERVAL_SECONDS < 1 || STABLE_IDLE_POLLS < 1 || MEMORY_THRESHOLD_MIB < 0)); then
  echo "Polling settings must be positive and memory threshold nonnegative." >&2
  exit 2
fi
if ! command -v docker >/dev/null || ! command -v nvidia-smi >/dev/null; then
  echo "docker and nvidia-smi are required." >&2
  exit 1
fi
if ! command -v flock >/dev/null; then
  echo "flock is required to prevent duplicate project controllers." >&2
  exit 1
fi
if ! docker ps >/dev/null 2>&1 || ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Docker access to container $CONTAINER_NAME is required for formal Cloud runs." >&2
  exit 1
fi

IFS="," read -r -a topology_list <<< "$TOPOLOGIES"
if ((${#topology_list[@]} == 0)); then
  echo "At least one Exp4 topology is required." >&2
  exit 2
fi
for topology in "${topology_list[@]}"; do
  case "$topology" in
    DP4|TP2DP2) ;;
    *)
      echo "Unsupported Exp4 topology: $topology (supported: DP4,TP2DP2)." >&2
      exit 2
      ;;
  esac
done

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another project controller holds $LOCK_FILE." >&2
  exit 4
fi

render_gpu_usage() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits | paste -sd ';' -
}

all_gpus_idle() {
  mapfile -t memory_mib < <(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  )
  if ((${#memory_mib[@]} != 4)); then
    echo "Expected exactly four visible GPUs, found ${#memory_mib[@]}." >&2
    return 1
  fi
  for used_mib in "${memory_mib[@]}"; do
    if ((used_mib > MEMORY_THRESHOLD_MIB)); then
      return 1
    fi
  done
}

wait_for_stable_idle() {
  local stable_polls=0
  while true; do
    if all_gpus_idle; then
      stable_polls=$((stable_polls + 1))
    else
      stable_polls=0
    fi
    printf '%s reservation=%s idle_polls=%d/%d gpu=%s\n' \
      "$(date -Is)" "$RESERVATION_ID" "$stable_polls" \
      "$STABLE_IDLE_POLLS" "$(render_gpu_usage)"
    if ((stable_polls >= STABLE_IDLE_POLLS)); then
      return
    fi
    sleep "$INTERVAL_SECONDS"
  done
}

container_run() {
  docker exec "$CONTAINER_NAME" bash -lc '
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate vllm-env
    cd "$1"
    shift
    exec "$@"
  ' _ "$CONTAINER_PROJECT" "$@"
}

stamp=${MATRIX_PREFIX:-$(date -u +%Y%m%dT%H%M%SZ)}
log_dir=logs/codex
mkdir -p "$log_dir"
log_path="$log_dir/exp4_reserved_sequence_${stamp}.log"

monitor_gpu() {
  local topology=$1
  local command_pid=$2
  while kill -0 "$command_pid" 2>/dev/null; do
    printf '%s reservation=%s topology=%s gpu=%s\n' \
      "$(date -Is)" "$RESERVATION_ID" "$topology" "$(render_gpu_usage)" \
      >> "$log_path"
    sleep 30
  done
}

run_topology() {
  local topology=$1
  local matrix_id="${stamp}_${topology,,}"
  local command_pid monitor_pid status

  if ! all_gpus_idle; then
    echo "GPU state changed before $topology started: $(render_gpu_usage)" >&2
    echo "Stopping before this topology; do not overwrite prior raw results." >&2
    exit 5
  fi

  printf '%s reservation=%s topology=%s matrix_id=%s start_gpu=%s\n' \
    "$(date -Is)" "$RESERVATION_ID" "$topology" "$matrix_id" \
    "$(render_gpu_usage)" | tee -a "$log_path"

  set +e
  container_run python scripts/run_exp4_multigpu_placement_matrix.py \
    --topologies "$topology" --matrix-id "$matrix_id" --execute \
    2>&1 | tee -a "$log_path" &
  command_pid=$!
  monitor_gpu "$topology" "$command_pid" &
  monitor_pid=$!
  wait "$command_pid"
  status=$?
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  set -e

  if ((status != 0)); then
    printf '%s reservation=%s topology=%s status=%d\n' \
      "$(date -Is)" "$RESERVATION_ID" "$topology" "$status" \
      | tee -a "$log_path" >&2
    exit "$status"
  fi
  printf '%s reservation=%s topology=%s complete_gpu=%s\n' \
    "$(date -Is)" "$RESERVATION_ID" "$topology" "$(render_gpu_usage)" \
    | tee -a "$log_path"
}

printf '%s reservation=%s waiting_for_idle topologies=%s log=%s\n' \
  "$(date -Is)" "$RESERVATION_ID" "$TOPOLOGIES" "$log_path" | tee -a "$log_path"
wait_for_stable_idle
for topology in "${topology_list[@]}"; do
  run_topology "$topology"
done
printf '%s reservation=%s all_topologies_complete log=%s\n' \
  "$(date -Is)" "$RESERVATION_ID" "$log_path" | tee -a "$log_path"
