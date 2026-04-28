#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_degree14_e2e"
RESULT_ROOT="${RESULT_ROOT:-}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

MANIFEST="$PATCH_DIR/subjects_3dgs_369_single.json"
REFERENCE_DIR="$TEST_DIR/results/approx_sensitivity/reference/3dgs"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/3dgs_encrypted_subject369_matrix_${TIMESTAMP}"
fi
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT"

cd "$ROOT_DIR"

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --reference_dir "$REFERENCE_DIR"
  --precision_bits 16
  --seed 42
  --softmax_ode_iter 32
  --softmax_rk2_iter 32
  --softmax_rk2_use_32bit_compare
  --reciprocal_nr_iters 10
  --gelu_rk8_compare_bitwidth 32
  --gelu_fs_terms 8
  --use_cuda
)

run_case() {
  local softmax_method="$1"
  local gelu_method="$2"
  local relu_method="$3"
  local tag="${softmax_method}__${gelu_method}"
  local out_dir="$RESULT_ROOT/$tag"

  echo "=== subject 369 encrypted run: softmax=${softmax_method}, gelu=${gelu_method}, relu=${relu_method} ==="
  python3 -u "$PATCH_DIR/run_private_3dgs_task_degree_compare.py" \
    "${COMMON_ARGS[@]}" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --relu_method "$relu_method" \
    --config_id "subject369_${tag}" \
    --output_dir "$out_dir"

  test -f "$out_dir/result.json"
}

echo "=== smoke run ==="
run_case ode fourier original

echo "=== full matrix ==="
run_case ode rk8 original
run_case ode degree14 original
run_case ode bolt original
run_case reciprocal rk8 original
run_case reciprocal degree14 original
run_case reciprocal fourier original
run_case reciprocal bolt original
run_case rk2 rk8 millionaire
run_case rk2 degree14 millionaire
run_case rk2 fourier millionaire
run_case rk2 bolt millionaire

python3 "$PATCH_DIR/summarize_3dgs_encrypted_subject_matrix.py" --result-root "$RESULT_ROOT"

echo "Encrypted subject-369 matrix written to: $RESULT_ROOT"
