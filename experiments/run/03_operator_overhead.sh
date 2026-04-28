#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/operator_overhead_${TIMESTAMP}}"
REPEATS="${REPEATS:-3}"
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT/relu"

cd "$ROOT_DIR"
echo "=== ReLU overhead ==="
python3 -u "$ROOT_DIR/SHAFT/experiment/benchmark_compare_functions.py" 2>&1 | tee "$RESULT_ROOT/relu/run.log"
if [[ -f "$ROOT_DIR/SHAFT/result/compare_benchmark_results.txt" ]]; then
  cp "$ROOT_DIR/SHAFT/result/compare_benchmark_results.txt" "$RESULT_ROOT/relu/compare_benchmark_results.txt"
fi

echo "=== GELU / Softmax overhead ==="
RESULT_ROOT="$RESULT_ROOT" REPEATS="$REPEATS" bash "$ROOT_DIR/PRECISE/Test/scripts/run_operator_compare32_tables.sh"
echo "Operator overhead outputs written to: $RESULT_ROOT"
