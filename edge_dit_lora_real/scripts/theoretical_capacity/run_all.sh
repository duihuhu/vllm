#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}

"$PYTHON" "$SCRIPT_DIR/inventory_real_loras.py"
if [[ -n "${EDGE_SSH_PASSWORD:-}" ]]; then
  EDGE_SSH_PASSWORD="$EDGE_SSH_PASSWORD" "$PYTHON" "$SCRIPT_DIR/calibrate_edge_probe.py" || true
  EDGE_SSH_PASSWORD="$EDGE_SSH_PASSWORD" "$PYTHON" "$SCRIPT_DIR/calibrate_edge_lora.py" || true
fi
"$PYTHON" "$SCRIPT_DIR/calibrate_latency_power.py"
"$PYTHON" "$SCRIPT_DIR/trace_offload_bytes.py"
if [[ "${THEORY_FRESH_MEMORY:-0}" == "1" ]]; then
  "$PYTHON" "$SCRIPT_DIR/measure_memory.py" --measure-base
fi
"$PYTHON" "$SCRIPT_DIR/calculate_capacity.py"
"$PYTHON" "$SCRIPT_DIR/analyze_vram_value.py"
"$PYTHON" "$SCRIPT_DIR/simulate_cache_workload.py"
"$PYTHON" "$SCRIPT_DIR/build_request_capability_matrix.py"
"$PYTHON" "$SCRIPT_DIR/generate_technical_points.py"
"$PYTHON" "$SCRIPT_DIR/generate_report.py"
"$PYTHON" "$SCRIPT_DIR/test_calculations.py"
"$PYTHON" "$SCRIPT_DIR/validate_outputs.py"
