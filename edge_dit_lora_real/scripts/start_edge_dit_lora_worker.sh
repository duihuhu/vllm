#!/usr/bin/env bash
set -euo pipefail

VLLM_ROOT="${VLLM_ROOT:-/mnt/ssd/cyn/vllm}"
REPO_ROOT="${REPO_ROOT:-${VLLM_ROOT}/edge_dit_lora_real}"
VENV_ACTIVATE="${VENV_ACTIVATE:-${VLLM_ROOT}/.venv-vllm-jetson/bin/activate}"
if [[ ! -f "${VENV_ACTIVATE}" && -f "/mnt/ssd/hucc/vllm/.venv/bin/activate" ]]; then
  VENV_ACTIVATE="/mnt/ssd/hucc/vllm/.venv/bin/activate"
fi
EDGE_PORT="${EDGE_WORKER_PORT:-9262}"
ADAPTERS_ROOT="${EDGE_ADAPTERS_ROOT:-${REPO_ROOT}/adapters/derived/edge_replay_cloud_catalog}"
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
DEVICE="${EDGE_WORKER_DEVICE:-cuda}"

[[ -f "${VENV_ACTIVATE}" ]] || { echo "missing venv activation: ${VENV_ACTIVATE}" >&2; exit 2; }
[[ -d "${REPO_ROOT}" ]] || { echo "missing repo root: ${REPO_ROOT}" >&2; exit 2; }
[[ -d "${ADAPTERS_ROOT}" ]] || { echo "missing adapters root: ${ADAPTERS_ROOT}" >&2; exit 2; }

cd "${VLLM_ROOT}"
source "${VENV_ACTIVATE}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/scripts:${PYTHONPATH:-}"

printf 'execution_location=edge_jetson\n'
printf 'project_path=%s\n' "$(pwd)"
printf 'virtual_env=%s\n' "${VIRTUAL_ENV:-NOT_SET}"
printf 'python_path=%s\n' "$(command -v python)"
python --version
python -c 'import torch; print(f"gpu={torch.cuda.get_device_name(0)}")'
printf 'adapters_root=%s\nport=%s\n\n' "${ADAPTERS_ROOT}" "${EDGE_PORT}"

exec python "${REPO_ROOT}/scripts/edge_runtime/edge_dit_lora_worker.py" \
  --host 0.0.0.0 \
  --port "${EDGE_PORT}" \
  --adapters-root "${ADAPTERS_ROOT}" \
  --device "${DEVICE}" \
  --lora-lib-dir "${REPO_ROOT}/scripts/edge_runtime"
