#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/3dgs_rk2_public_shift_sweep_${TIMESTAMP}}"
REFERENCE_DIR="${REFERENCE_DIR:-$TEST_DIR/results/3dgs_plaintext_iter16_approx_20260414_133145/reference/3dgs}"
ODE_ROOT="${ODE_ROOT:-$TEST_DIR/results/3dgs_plaintext_iter16_approx_20260414_133145}"
RECIP_ROOT="${RECIP_ROOT:-$TEST_DIR/results/3dgs_plaintext_recip_family_20260414_133515}"
MANIFEST="${MANIFEST:-$TEST_DIR/subjects_3dgs_4.json}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
SOFTMAX_RK2_ITER="${SOFTMAX_RK2_ITER:-32}"
SOFTMAX_ODE_ITER="${SOFTMAX_ODE_ITER:-32}"
CLIP_LOWERS="${CLIP_LOWERS:--6 -8 -10}"
PUBLIC_SHIFTS="${PUBLIC_SHIFTS:-0 8 10 12}"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/runs/3dgs" "$RESULT_ROOT/q16" "$RESULT_ROOT/summary"

for gelu_method in rk8 degree14; do
  for clip_lower in $CLIP_LOWERS; do
    for public_shift in $PUBLIC_SHIFTS; do
      config_id="rk2_${gelu_method}_clip$(echo "$clip_lower" | tr '-' 'm')_shift${public_shift}"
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
        --softmax_public_shift "$public_shift" \
        --seed "$SEED" \
        --device "$DEVICE"
    done
  done
done

python3 "$CODE_DIR/analyze_3dgs_softmax_q16_public_shift.py" \
  --manifest "$MANIFEST" \
  --output_dir "$RESULT_ROOT/q16" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --rk2_iter "$SOFTMAX_RK2_ITER" \
  --rk2_clip_lowers $CLIP_LOWERS \
  --rk2_public_shifts $PUBLIC_SHIFTS \
  --ode_iters 16 32

python3 "$CODE_DIR/summarize_3dgs_rk2_public_shift_sweep.py" \
  --result-root "$RESULT_ROOT" \
  --reference-dir "$REFERENCE_DIR" \
  --ode-root "$ODE_ROOT" \
  --recip-root "$RECIP_ROOT" \
  --q16-json "$RESULT_ROOT/q16/summary.json" \
  --summary-dir "$RESULT_ROOT/summary"

echo "3DGS rk2 public-shift sweep completed: $RESULT_ROOT"
