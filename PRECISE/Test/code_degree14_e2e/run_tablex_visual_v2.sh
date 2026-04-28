#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_degree14_e2e"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/3dgs_subject369_tablex_visual_v2_${TIMESTAMP}}"

MANIFEST="$PATCH_DIR/subjects_3dgs_369_single.json"
REFERENCE_DIR="$TEST_DIR/results/approx_sensitivity/reference/3dgs"
REFERENCE_PLY="$REFERENCE_DIR/369/splats.ply"
RUNNER="$PATCH_DIR/run_private_3dgs_task_degree_compare.py"
SUMMARY_SCRIPT="$PATCH_DIR/summarize_tablex_visual_v2.py"
RENDER_SCRIPT="$ROOT_DIR/render_multiview.py"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

for path in "$MANIFEST" "$REFERENCE_DIR/reference_summary.json" "$REFERENCE_PLY" "$RUNNER" "$SUMMARY_SCRIPT" "$RENDER_SCRIPT"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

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
  local config_id="$1"
  local softmax_method="$2"
  local gelu_method="$3"
  local relu_method="$4"
  local clip_lower="$5"
  local clip_upper="$6"
  local out_dir="$RESULT_ROOT/$config_id"

  echo "=== run ${config_id}: softmax=${softmax_method}, gelu=${gelu_method}, relu=${relu_method}, clip=[${clip_lower},${clip_upper}] ==="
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
  test -s "$out_dir/subjects/369/subject_result.json"
  test -s "$out_dir/subjects/369/splats.ply"
}

render_method() {
  local method_id="$1"
  local ply_path="$2"
  local raw_dir="$RESULT_ROOT/visual_assets/raw/$method_id"
  local out_dir="$RESULT_ROOT/visual_assets"
  local stem

  mkdir -p "$raw_dir" "$out_dir"
  stem="$(basename "$(dirname "$ply_path")")"

  echo "=== render ${method_id}: ${ply_path} ==="
  python3 -u "$RENDER_SCRIPT" --ply_path "$ply_path" --output_dir "$raw_dir"

  cp "$raw_dir/${stem}_front.png" "$out_dir/${method_id}_front.png"
  cp "$raw_dir/${stem}_left_30.png" "$out_dir/${method_id}_left.png"
  cp "$raw_dir/${stem}_right_30.png" "$out_dir/${method_id}_right.png"
  cp "$raw_dir/${stem}_front_up.png" "$out_dir/${method_id}_bottom.png"
}

run_case "shaft_ode32_fourier_clip_m4_12" "ode" "fourier" "original" "-4" "12"
run_case "ours_rk2_degree14_clip_m32_32" "rk2" "degree14" "millionaire" "-32" "32"

render_method "plaintext" "$REFERENCE_PLY"
render_method "ours" "$RESULT_ROOT/ours_rk2_degree14_clip_m32_32/subjects/369/splats.ply"
render_method "shaft" "$RESULT_ROOT/shaft_ode32_fourier_clip_m4_12/subjects/369/splats.ply"

python3 "$SUMMARY_SCRIPT" --result-root "$RESULT_ROOT" --reference-ply "$REFERENCE_PLY"

echo "Table X visual v2 results written to: $RESULT_ROOT"
