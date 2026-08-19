#!/usr/bin/env bash
# Safely wait for four idle GPUs, then run pending formal multi-GPU stages.
set -euo pipefail

INTERVAL_SECONDS=15
STABLE_IDLE_POLLS=3
MAX_WAIT_MINUTES=720
MEMORY_THRESHOLD_MIB=100
CONTAINER_NAME=vllm-adapter
CONTAINER_PROJECT=/workspace/edge_dit_lora_real
STAGES=exp1-dp4,exp1-tp2dp2,exp4,exp5
LOCK_FILE=/tmp/edge_dit_lora_multigpu_replay.lock

usage() {
  cat <<'EOF'
Usage: scripts/run_multigpu_replay_when_gpus_free.sh [options]

Waits for all four GPUs to be continuously idle, then runs selected formal
multi-GPU stages in Docker vllm-env. It never kills, resets, reserves, or
changes external GPU processes. A host flock prevents duplicate runs of this
script only; non-cooperating users still require scheduler/admin reservation.

Options:
  --interval-seconds N       GPU poll interval (default: 15)
  --stable-idle-polls N      Consecutive idle polls required (default: 3)
  --max-wait-minutes N       Total wait limit (default: 720)
  --memory-threshold-mib N   Per-GPU idle threshold (default: 100)
  --stages CSV               exp1-dp4,exp1-tp2dp2,exp4,exp5 (default: all)
  --container NAME           Docker container (default: vllm-adapter)
  --container-project PATH   Project path in Docker
  --lock-file PATH           Cooperative host lock path
  --help                     Show this help
EOF
}

while (($#)); do
  case "$1" in
    --interval-seconds) INTERVAL_SECONDS=$2; shift 2 ;;
    --stable-idle-polls) STABLE_IDLE_POLLS=$2; shift 2 ;;
    --max-wait-minutes) MAX_WAIT_MINUTES=$2; shift 2 ;;
    --memory-threshold-mib) MEMORY_THRESHOLD_MIB=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    --container) CONTAINER_NAME=$2; shift 2 ;;
    --container-project) CONTAINER_PROJECT=$2; shift 2 ;;
    --lock-file) LOCK_FILE=$2; shift 2 ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ((INTERVAL_SECONDS < 1 || STABLE_IDLE_POLLS < 1 || MAX_WAIT_MINUTES < 1)); then
  echo "Polling intervals and wait limit must be positive." >&2
  exit 2
fi
IFS="," read -r -a requested_stages <<< "$STAGES"
if ((${#requested_stages[@]} == 0)); then
  echo "At least one replay stage is required." >&2
  exit 2
fi
for stage in "${requested_stages[@]}"; do
  case "$stage" in
    exp1-dp4|exp1-tp2dp2|exp4|exp5) ;;
    *)
      echo "Unsupported replay stage: $stage" >&2
      exit 2
      ;;
  esac
done
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi is unavailable; cannot safely check GPU idleness." >&2
  exit 1
fi
if ! command -v flock >/dev/null; then
  echo "flock is required to prevent duplicate replay controllers." >&2
  exit 1
fi
if ! docker ps >/dev/null 2>&1; then
  echo "Docker daemon access is required for formal Cloud runs." >&2
  echo "Run as a user authorized for Docker, without changing external services." >&2
  exit 1
fi
if ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Container $CONTAINER_NAME is not available." >&2
  exit 1
fi

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another replay controller already holds $LOCK_FILE." >&2
  exit 4
fi

render_usage() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu     --format=csv,noheader,nounits | paste -sd ';' -
}

is_idle() {
  mapfile -t usage_mib < <(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  )
  if ((${#usage_mib[@]} != 4)); then
    echo "Expected four GPUs, found ${#usage_mib[@]}." >&2
    return 1
  fi
  for memory_mib in "${usage_mib[@]}"; do
    if ((memory_mib > MEMORY_THRESHOLD_MIB)); then
      return 1
    fi
  done
  return 0
}

wait_for_idle() {
  local idle_polls=0
  local max_attempts=$(((MAX_WAIT_MINUTES * 60 + INTERVAL_SECONDS - 1) / INTERVAL_SECONDS))
  local attempt
  for ((attempt=1; attempt<=max_attempts; attempt++)); do
    if is_idle; then
      idle_polls=$((idle_polls + 1))
    else
      idle_polls=0
    fi
    printf '%s idle_polls=%d/%d gpu=%s
'       "$(date -Is)" "$idle_polls" "$STABLE_IDLE_POLLS" "$(render_usage)"
    if ((idle_polls >= STABLE_IDLE_POLLS)); then
      return 0
    fi
    sleep "$INTERVAL_SECONDS"
  done
  return 1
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

stage_selected() {
  local stage=$1
  [[ ",$STAGES," == *",$stage,"* ]]
}

require_idle_before_stage() {
  if ! is_idle; then
    echo "External GPU allocation appeared before stage start: $(render_usage)" >&2
    echo "Stopping without touching the external process or overwriting data." >&2
    exit 5
  fi
}

stamp=$(date -u +%Y%m%dT%H%M%SZ)
log_dir=logs/codex
mkdir -p "$log_dir"
log_path="$log_dir/multigpu_replay_${stamp}.log"

monitor_stage_gpu() {
  local stage=$1
  local command_pid=$2
  while kill -0 "$command_pid" 2>/dev/null; do
    printf '%s stage=%s gpu=%s
'       "$(date -Is)" "$stage" "$(render_usage)" >> "$log_path"
    sleep 30
  done
}

run_stage() {
  local stage=$1
  shift
  local command_pid
  local monitor_pid
  local stage_status

  require_idle_before_stage
  printf '%s stage=%s command=%q
' "$(date -Is)" "$stage" "$*" | tee -a "$log_path"
  set +e
  "$@" 2>&1 | tee -a "$log_path" &
  command_pid=$!
  monitor_stage_gpu "$stage" "$command_pid" &
  monitor_pid=$!
  wait "$command_pid"
  stage_status=$?
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  set -e

  if ((stage_status != 0)); then
    printf '%s stage=%s failed_status=%d; preserve logs and partial raw results
'       "$(date -Is)" "$stage" "$stage_status" | tee -a "$log_path" >&2
    exit "$stage_status"
  fi
}

if ! wait_for_idle; then
  echo "Timed out waiting for four continuously idle GPUs; no experiment started." >&2
  exit 3
fi
printf '%s all_gpus_idle stages=%s log=%s
'   "$(date -Is)" "$STAGES" "$log_path" | tee -a "$log_path"

ran_exp4=0
ran_exp5=0
if stage_selected exp1-dp4; then
  run_stage exp1-dp4 container_run python scripts/run_exp1_multigpu_formal_matrix.py     --topology DP4 --matrix-id "exp1_dp4_replay_${stamp}" --execute
fi
if stage_selected exp1-tp2dp2; then
  run_stage exp1-tp2dp2 container_run python scripts/run_exp1_multigpu_formal_matrix.py     --topology TP2DP2 --matrix-id "exp1_tp2dp2_replay_${stamp}" --execute
fi
if stage_selected exp4; then
  run_stage exp4 container_run python scripts/run_exp4_multigpu_placement_matrix.py     --matrix-id "exp4_multigpu_placement_${stamp}" --execute
  ran_exp4=1
fi
if stage_selected exp5; then
  run_stage exp5 container_run python scripts/run_exp5_multigpu_warm_cold_matrix.py     --matrix-id "exp5_multigpu_warm_cold_${stamp}" --execute
  ran_exp5=1
fi
if ((ran_exp4 && ran_exp5)); then
  run_stage summary container_run python scripts/build_exp4_exp5_causal_summary.py     "results/raw/exp4_multigpu_placement/exp4_multigpu_placement_${stamp}/matrix_manifest.json"     "results/raw/exp5_multigpu_warm_cold/exp5_multigpu_warm_cold_${stamp}/matrix_manifest.json"
fi
printf '%s completed log=%s
' "$(date -Is)" "$log_path" | tee -a "$log_path"
