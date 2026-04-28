#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/3dgs_rk2_clip_sweep_${TIMESTAMP}}"
REFERENCE_DIR="${REFERENCE_DIR:-$TEST_DIR/results/3dgs_plaintext_iter16_approx_20260414_133145/reference/3dgs}"
MANIFEST="${MANIFEST:-$TEST_DIR/subjects_3dgs_4.json}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
SOFTMAX_RK2_ITER="${SOFTMAX_RK2_ITER:-32}"
SOFTMAX_ODE_ITER="${SOFTMAX_ODE_ITER:-32}"
LOWER_BOUNDS="${LOWER_BOUNDS:--4 -6 -8 -10}"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/runs/3dgs" "$RESULT_ROOT/summary"

for gelu_method in rk8 degree14; do
  for clip_lower in $LOWER_BOUNDS; do
    config_id="rk2_${gelu_method}_clip$(echo "$clip_lower" | tr '-' 'm')"
    echo "=== $config_id ==="
    python3 "$CODE_DIR/run_plaintext_3dgs_task.py" \
      --manifest "$MANIFEST" \
      --reference_dir "$REFERENCE_DIR" \
      --output_dir "$RESULT_ROOT/runs/3dgs/$config_id" \
      --config_id "$config_id" \
      --softmax_method rk2 \
      --gelu_method "$gelu_method" \
      --softmax_ode_iter "$SOFTMAX_ODE_ITER" \
      --softmax_rk2_iter "$SOFTMAX_RK2_ITER" \
      --softmax_clip_upper 12.0 \
      --softmax_clip_lower "$clip_lower" \
      --seed "$SEED" \
      --device "$DEVICE"
  done
done

python3 "$CODE_DIR/summarize_3dgs_rk2_clip_sweep.py" \
  --result-root "$RESULT_ROOT" \
  --reference-dir "$REFERENCE_DIR" \
  --summary-dir "$RESULT_ROOT/summary"

echo "3DGS rk2 clip sweep completed: $RESULT_ROOT"
