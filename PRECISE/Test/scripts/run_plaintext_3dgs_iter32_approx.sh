#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/3dgs_plaintext_iter32_approx_${TIMESTAMP}}"
REFERENCE_DIR="$RESULT_ROOT/reference/3dgs"
RUN_ROOT="$RESULT_ROOT/runs/3dgs"
SUMMARY_DIR="$RESULT_ROOT/summary"
MANIFEST="${MANIFEST:-$TEST_DIR/subjects_3dgs_4.json}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
SOFTMAX_ODE_ITER="${SOFTMAX_ODE_ITER:-32}"
SOFTMAX_RK2_ITER="${SOFTMAX_RK2_ITER:-32}"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$REFERENCE_DIR" "$RUN_ROOT" "$SUMMARY_DIR"

echo "=== 3DGS plaintext reference (P0) ==="
python3 "$CODE_DIR/run_plaintext_3dgs_reference.py" \
  --manifest "$MANIFEST" \
  --output_dir "$REFERENCE_DIR" \
  --seed "$SEED" \
  --device "$DEVICE"

run_case() {
  local config_id="$1"
  local softmax_method="$2"
  local gelu_method="$3"

  echo "=== 3DGS plaintext approx: $config_id ($softmax_method + $gelu_method) ==="
  python3 "$CODE_DIR/run_plaintext_3dgs_task.py" \
    --manifest "$MANIFEST" \
    --reference_dir "$REFERENCE_DIR" \
    --output_dir "$RUN_ROOT/$config_id" \
    --config_id "$config_id" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --softmax_ode_iter "$SOFTMAX_ODE_ITER" \
    --softmax_rk2_iter "$SOFTMAX_RK2_ITER" \
    --seed "$SEED" \
    --device "$DEVICE"
}

run_case shaft ode fourier
run_case degree8 rk2 rk8
run_case degree14 rk2 degree14

echo "=== 3DGS plaintext summary ==="
python3 "$CODE_DIR/summarize_3dgs_plaintext_iter32.py" \
  --result-root "$RESULT_ROOT" \
  --summary-dir "$SUMMARY_DIR"

echo "3DGS plaintext iter32 approximation experiment completed: $RESULT_ROOT"
