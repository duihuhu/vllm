#!/usr/bin/env bash
set -euo pipefail

# Management-plane fallback for the full `lora_residual` Edge worker protocol.
# It deliberately does not include credentials; SSH prompts interactively.
EDGE_SSH_HOST="${EDGE_SSH_HOST:-10.204.109.116}"
EDGE_SSH_PORT="${EDGE_SSH_PORT:-80}"
EDGE_SSH_USER="${EDGE_SSH_USER:-test}"
EDGE_WORKER_PORT="${EDGE_WORKER_PORT:-9262}"
LOCAL_FORWARD_PORT="${LOCAL_FORWARD_PORT:-19262}"
LOCAL_BIND_HOST="${LOCAL_BIND_HOST:-0.0.0.0}"

echo "Forwarding ${LOCAL_BIND_HOST}:${LOCAL_FORWARD_PORT} -> ${EDGE_SSH_HOST}:127.0.0.1:${EDGE_WORKER_PORT}"
exec ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -L "${LOCAL_BIND_HOST}:${LOCAL_FORWARD_PORT}:127.0.0.1:${EDGE_WORKER_PORT}" \
  -p "${EDGE_SSH_PORT}" \
  "${EDGE_SSH_USER}@${EDGE_SSH_HOST}"
