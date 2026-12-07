#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/activation_validation_${TIMESTAMP}}"
mkdir -p "$RESULT_ROOT"

cd "$ROOT_DIR"
python3 -u "$ROOT_DIR/PRECISE/Test/code_degree16_kernel/validate_both.py" 2>&1 | tee "$RESULT_ROOT/run.log"
echo "Activation kernel validation outputs written to: $RESULT_ROOT"
