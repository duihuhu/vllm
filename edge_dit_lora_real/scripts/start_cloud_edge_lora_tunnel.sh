#!/usr/bin/env bash
# Forward the edge LoRA worker through the specified internal SSH endpoint.

set -euo pipefail

EDGE_SSH_HOST="${EDGE_SSH_HOST:-10.204.109.116}"
EDGE_SSH_PORT="${EDGE_SSH_PORT:-80}"
EDGE_SSH_USER="${EDGE_SSH_USER:-test}"
EDGE_WORKER_PORT="${EDGE_WORKER_PORT:-9263}"
LOCAL_TUNNEL_PORT="${LOCAL_TUNNEL_PORT:-19263}"

if ss -ltn "( sport = :${LOCAL_TUNNEL_PORT} )" | grep -q LISTEN; then
  echo "tunnel_already_listening=0.0.0.0:${LOCAL_TUNNEL_PORT}"
  exit 0
fi

echo "Forwarding 0.0.0.0:${LOCAL_TUNNEL_PORT} to ${EDGE_SSH_HOST}:${EDGE_WORKER_PORT}."
echo "Enter the Edge SSH password only at the interactive prompt."
exec ssh -N -p "${EDGE_SSH_PORT}" \
  -L "0.0.0.0:${LOCAL_TUNNEL_PORT}:127.0.0.1:${EDGE_WORKER_PORT}" \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  "${EDGE_SSH_USER}@${EDGE_SSH_HOST}"
