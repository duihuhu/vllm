#!/usr/bin/env bash
# Start the edge LoRA profile/full-RPC-compatible worker in the configured Jetson env.

set -euo pipefail

VLLM_ROOT="${VLLM_ROOT:-/mnt/ssd/cyn/vllm}"
REPO_ROOT="${REPO_ROOT:-${VLLM_ROOT}/edge_dit_lora_real}"
VENV_ACTIVATE="${VENV_ACTIVATE:-${VLLM_ROOT}/.venv-vllm-jetson/bin/activate}"
if [[ ! -f "${VENV_ACTIVATE}" && -f "/mnt/ssd/hucc/vllm/.venv/bin/activate" ]]; then
  VENV_ACTIVATE="/mnt/ssd/hucc/vllm/.venv/bin/activate"
fi
ADAPTERS_ROOT="${ADAPTERS_ROOT:-${REPO_ROOT}/adapters/derived/edge_replay_cloud_catalog}"
if [[ ! -d "${ADAPTERS_ROOT}" ]]; then
  for candidate in \
    "${REPO_ROOT}/adapters/derived/zimage_distill_patch_copies" \
    "${REPO_ROOT}/adapters/derived/edge_profile_catalog" \
    "${REPO_ROOT}/adapters/catalog"; do
    if [[ -d "${candidate}" && -d "${candidate}/zimage_distill_patch_copy_0" ]]; then
      ADAPTERS_ROOT="${candidate}"
      break
    fi
  done
fi
if [[ ! -d "${ADAPTERS_ROOT}" ]]; then
  discovered="$(find "${REPO_ROOT}/adapters" -type d -name 'zimage_distill_patch_copy_0' -print -quit 2>/dev/null || true)"
  if [[ -n "${discovered}" ]]; then
    ADAPTERS_ROOT="$(dirname "${discovered}")"
  fi
fi
HOST="${EDGE_LORA_HOST:-0.0.0.0}"
PORT="${EDGE_LORA_PORT:-9263}"
DEVICE="${EDGE_LORA_DEVICE:-cuda}"

[[ -f "${VENV_ACTIVATE}" ]] || { echo "missing venv activation: ${VENV_ACTIVATE}" >&2; exit 2; }
[[ -d "${REPO_ROOT}" ]] || { echo "missing repo root: ${REPO_ROOT}" >&2; exit 2; }
[[ -d "${ADAPTERS_ROOT}" ]] || { echo "missing adapters root: ${ADAPTERS_ROOT}" >&2; exit 2; }

cd "${VLLM_ROOT}"
source "${VENV_ACTIVATE}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/scripts:${PYTHONPATH:-}"

echo "execution_location=edge_jetson"
echo "project_path=$(pwd)"
echo "virtual_env=${VIRTUAL_ENV:-NOT_SET}"
echo "python_path=$(command -v python)"
python --version
python -c 'import torch; print(f"gpu={torch.cuda.get_device_name(0)}")'
echo "adapters_root=${ADAPTERS_ROOT}"
echo "port=${PORT}"
echo "protocols=profile_lora_residual,lora_residual"

if [[ "${EDGE_LORA_CHECK_ONLY:-0}" == "1" ]]; then
  exit 0
fi

exec python scripts/edge_lora_profile_worker.py \
  --adapters-root "${ADAPTERS_ROOT}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --device "${DEVICE}"
