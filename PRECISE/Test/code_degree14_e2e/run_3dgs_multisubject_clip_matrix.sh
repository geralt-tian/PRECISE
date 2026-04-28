#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST=$ROOT/PRECISE/Test
PATCH=$TEST/code_degree14_e2e
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST/results/3dgs_multisubject_clip_matrix_${TIMESTAMP}}"

MANIFEST="$TEST/subjects_3dgs_4.json"
REFERENCE_DIR="$TEST/results/approx_sensitivity/reference/3dgs"
RUNNER="$PATCH/run_private_3dgs_task_degree_compare.py"
SUMMARY="$PATCH/summarize_3dgs_multisubject_clip_matrix.py"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

for path in "$MANIFEST" "$REFERENCE_DIR/reference_summary.json" "$RUNNER" "$SUMMARY" "$PATCH/run_plaintext_fastavatar_direct.py"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"

cd "$ROOT"

echo "=== plaintext direct FastAvatar, 4 subjects ==="
python3 -u "$PATCH/run_plaintext_fastavatar_direct.py" \
  --manifest "$MANIFEST" \
  --output_dir "$RESULT_ROOT/plaintext_direct" \
  --seed 42 \
  --device cuda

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
  local config_id="$1"
  local softmax_method="$2"
  local gelu_method="$3"
  local relu_method="$4"
  local clip_lower="$5"
  local clip_upper="$6"
  local out_dir="$RESULT_ROOT/$config_id"

  echo "=== run ${config_id}: softmax=${softmax_method}, gelu=${gelu_method}, clip=[${clip_lower},${clip_upper}] ==="
  python3 -u "$RUNNER" \
    "${COMMON_ARGS[@]}" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --relu_method "$relu_method" \
    --softmax_clip_lower "$clip_lower" \
    --softmax_clip_upper "$clip_upper" \
    --config_id "$config_id" \
    --output_dir "$out_dir"

  test -s "$out_dir/result.json"
}

run_case "shaft_ode32_fourier_clip_m4_12" "ode" "fourier" "original" "-4" "12"
run_case "ours_rk2_degree14_clip_m4_12" "rk2" "degree14" "millionaire" "-4" "12"
run_case "ours_rk2_degree14_clip_m16_16" "rk2" "degree14" "millionaire" "-16" "16"
run_case "ours_rk2_degree14_clip_m32_32" "rk2" "degree14" "millionaire" "-32" "32"

python3 "$SUMMARY" --result-root "$RESULT_ROOT"

echo "3DGS multi-subject clip matrix written to: $RESULT_ROOT"
