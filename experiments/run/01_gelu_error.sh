#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/gelu_error_${TIMESTAMP}}"
mkdir -p "$RESULT_ROOT"

cd "$ROOT_DIR"
python3 -u "$ROOT_DIR/SHAFT/tests/plot_bolt_rk8_error.py" 2>&1 | tee "$RESULT_ROOT/run.log"
for name in bolt_rk8_mean_error.png bolt_rk8_max_error.png; do
  if [[ -f "$ROOT_DIR/SHAFT/tests/$name" ]]; then
    cp "$ROOT_DIR/SHAFT/tests/$name" "$RESULT_ROOT/$name"
  fi
done
echo "GELU error outputs written to: $RESULT_ROOT"
