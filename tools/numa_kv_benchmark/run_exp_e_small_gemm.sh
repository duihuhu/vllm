#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PY="${PY:-.venv/bin/python}"
STRESS_SCRIPT="tools/numa_kv_benchmark/_inference_stress.py"
TEST_FILE="${EXP_E_FILE:-tools/numa_kv_benchmark/test_data/kv_gpu_ssd1.dat}"
OUTPUT_DIR="${OUT:-tools/numa_kv_benchmark/results_exp_e_inference_sync_$(date +%Y%m%d_%H%M%S)}"

BS="${BS:-4194304}"
NB="${NB:-64}"
DUR="${DUR:-30}"
STORM_DUR="${STORM_DUR:-26}"

mkdir -p "${OUTPUT_DIR}"
rm -f "${OUTPUT_DIR}/inference_stress.csv"

run_case() {
  echo "=== $* ==="
  "${PY}" "${STRESS_SCRIPT}" \
    --filename "${TEST_FILE}" \
    --block-size "${BS}" \
    --num-blocks "${NB}" \
    --duration "${DUR}" \
    --storm-duration "${STORM_DUR}" \
    --kernel-type small_gemm \
    --output "${OUTPUT_DIR}" \
    "$@"
}

for streams in 16 32; do
  run_case \
    --gpu-id 0 \
    --restore-gpu-id 0 \
    --baseline \
    --inference-cpu-node 0 \
    --label "small_gemm_s${streams}_baseline_gpu0"

  run_case \
    --gpu-id 0 \
    --restore-gpu-id 0 \
    --n-restore-streams "${streams}" \
    --pageable-node 0 \
    --staging-node 0 \
    --inference-cpu-node 0 \
    --label "small_gemm_s${streams}_gpu0_kv0"

  run_case \
    --gpu-id 0 \
    --restore-gpu-id 0 \
    --n-restore-streams "${streams}" \
    --pageable-node 1 \
    --staging-node 1 \
    --inference-cpu-node 0 \
    --label "small_gemm_s${streams}_gpu0_kv1"

  run_case \
    --gpu-id 4 \
    --restore-gpu-id 4 \
    --baseline \
    --inference-cpu-node 1 \
    --label "small_gemm_s${streams}_baseline_gpu4"

  run_case \
    --gpu-id 4 \
    --restore-gpu-id 4 \
    --n-restore-streams "${streams}" \
    --pageable-node 1 \
    --staging-node 1 \
    --inference-cpu-node 1 \
    --label "small_gemm_s${streams}_gpu4_kv1"

  run_case \
    --gpu-id 4 \
    --restore-gpu-id 4 \
    --n-restore-streams "${streams}" \
    --pageable-node 0 \
    --staging-node 0 \
    --inference-cpu-node 1 \
    --label "small_gemm_s${streams}_gpu4_kv0"
done

echo "Results: ${OUTPUT_DIR}/inference_stress.csv"
