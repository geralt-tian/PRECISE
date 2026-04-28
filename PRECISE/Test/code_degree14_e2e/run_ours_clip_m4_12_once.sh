#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST=$ROOT/PRECISE/Test
PATCH=$TEST/code_degree14_e2e
RESULT_ROOT=$TEST/results/3dgs_subject369_tablex_visual_v2_20260427_191606
OUT=$RESULT_ROOT/ours_rk2_degree14_clip_m4_12

cd "$ROOT"

python3 -u "$PATCH/run_private_3dgs_task_degree_compare.py" \
  --manifest "$PATCH/subjects_3dgs_369_single.json" \
  --reference_dir "$TEST/results/approx_sensitivity/reference/3dgs" \
  --precision_bits 16 \
  --seed 42 \
  --softmax_ode_iter 32 \
  --softmax_rk2_iter 32 \
  --softmax_rk2_use_32bit_compare \
  --reciprocal_nr_iters 10 \
  --gelu_rk8_compare_bitwidth 32 \
  --gelu_fs_terms 8 \
  --use_cuda \
  --softmax_method rk2 \
  --gelu_method degree14 \
  --relu_method millionaire \
  --softmax_clip_lower -4 \
  --softmax_clip_upper 12 \
  --config_id ours_rk2_degree14_clip_m4_12 \
  --output_dir "$OUT"
