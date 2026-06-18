#!/usr/bin/env bash
# ============================================================================
# NUMA KV Cache Microbenchmark — Experiment Runner
# ============================================================================
# Runs the full suite of experiments in sequence, drops page caches between
# runs, and collects all results into a timestamped output directory.
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh                          # all experiments
#   ./run_all.sh --quick                  # quick sanity check (fewer blocks)
#   ./run_all.sh --exp B,C                # specific experiments
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${SCRIPT_DIR}/results_${TIMESTAMP}"
PY="${PY:-.venv/bin/python}"

MODE="full"
EXP_FLAGS="--all"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)
            MODE="quick"
            EXTRA_ARGS="--num-blocks 32"
            shift
            ;;
        --exp)
            EXP_FLAGS="--exp $2"
            shift 2
            ;;
        --test-dir)
            EXTRA_ARGS="$EXTRA_ARGS --test-dir $2"
            shift 2
            ;;
        --device)
            EXTRA_ARGS="$EXTRA_ARGS --device-override $2"
            shift 2
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown flag: $1"
            exit 1
            ;;
    esac
done

echo "=============================================="
echo " NUMA KV Cache Microbenchmark Suite"
echo " Mode:      $MODE"
echo " Output:    $OUTPUT_DIR"
echo "=============================================="

# Probe topology
echo ""
echo ">>> Step 0: Topology Detection <<<"
"$PY" "$SCRIPT_DIR/benchmark.py" --probe

# Drop caches before starting
echo ""
echo ">>> Dropping page caches (best-effort) <<<"
sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || echo "  (skipped — run with sudo for cache drop)"

# Run experiments
echo ""
echo ">>> Running experiments <<<"
"$PY" "$SCRIPT_DIR/benchmark.py" \
    $EXP_FLAGS \
    $EXTRA_ARGS \
    --output "$OUTPUT_DIR"

# Print results summary
echo ""
echo "=============================================="
echo " Results saved to: $OUTPUT_DIR"
echo "=============================================="
echo ""
echo "Files:"
ls -la "$OUTPUT_DIR"/
echo ""
echo "Quick metrics:"
for f in "$OUTPUT_DIR"/*.csv; do
    if [[ -f "$f" ]]; then
        name=$(basename "$f")
        lines=$(tail -n +2 "$f" | wc -l)
        echo "  $name: $lines data points"
    fi
done
echo ""
echo "To plot:  $PY plot_results.py --input $OUTPUT_DIR"
