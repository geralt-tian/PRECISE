#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
SCRIPT_DIR="$TEST_DIR/scripts"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/plaintext_task_metrics_gpt2_vit_3dgs_${TIMESTAMP}}"
REFERENCE_ROOT="$RESULT_ROOT/reference"
RUN_ROOT="$RESULT_ROOT/runs"
SUMMARY_DIR="$RESULT_ROOT/summary"
CACHE_ROOT="$TEST_DIR/cache/imagenette2_160"

GPT2_MANIFEST="$TEST_DIR/gpt2_lambada_64.json"
VIT_MANIFEST="$TEST_DIR/vit_imagenette_100.json"
THREEDGS_MANIFEST="$TEST_DIR/subjects_3dgs_4.json"
VIT_MODEL="google/vit-base-patch16-224"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$REFERENCE_ROOT" "$RUN_ROOT" "$SUMMARY_DIR"

if [[ ! -f "PRECISE/Test/cache/lambada_openai/lambada_test.jsonl" ]]; then
  echo "Missing LAMBADA cache file: PRECISE/Test/cache/lambada_openai/lambada_test.jsonl" >&2
  exit 1
fi

python3 "$CODE_DIR/prepare_imagenette_subset_manifest.py" \
  --cache-root "$CACHE_ROOT" \
  --manifest-path "$VIT_MANIFEST" \
  --model-name-or-path "$VIT_MODEL" \
  --per-class 10

echo "=== Plaintext references ==="
python3 "$CODE_DIR/run_plaintext_gpt2_reference.py" \
  --manifest "$GPT2_MANIFEST" \
  --output_dir "$REFERENCE_ROOT/gpt2_len128" \
  --seed 42 \
  --device cuda

python3 "$CODE_DIR/run_plaintext_vit_reference.py" \
  --manifest "$VIT_MANIFEST" \
  --output_dir "$REFERENCE_ROOT/vit_base224" \
  --seed 42 \
  --device cuda

python3 "$CODE_DIR/run_plaintext_3dgs_reference.py" \
  --manifest "$THREEDGS_MANIFEST" \
  --output_dir "$REFERENCE_ROOT/3dgs" \
  --seed 42 \
  --device cuda

run_case() {
  local task_id="$1"
  local manifest="$2"
  local config_id="$3"
  local softmax_method="$4"
  local gelu_method="$5"

  case "$task_id" in
    gpt2_len128)
      python3 "$CODE_DIR/run_plaintext_gpt2_task.py" \
        --manifest "$manifest" \
        --reference_dir "$REFERENCE_ROOT/$task_id" \
        --output_dir "$RUN_ROOT/$task_id/$config_id" \
        --config_id "$config_id" \
        --softmax_method "$softmax_method" \
        --gelu_method "$gelu_method" \
        --softmax_ode_iter 32 \
        --softmax_rk2_iter 32 \
        --seed 42 \
        --device cuda
      ;;
    vit_base224)
      python3 "$CODE_DIR/run_plaintext_vit_task.py" \
        --manifest "$manifest" \
        --reference_dir "$REFERENCE_ROOT/$task_id" \
        --output_dir "$RUN_ROOT/$task_id/$config_id" \
        --config_id "$config_id" \
        --softmax_method "$softmax_method" \
        --gelu_method "$gelu_method" \
        --softmax_ode_iter 32 \
        --softmax_rk2_iter 32 \
        --seed 42 \
        --device cuda
      ;;
    3dgs)
      python3 "$CODE_DIR/run_plaintext_3dgs_task.py" \
        --manifest "$manifest" \
        --reference_dir "$REFERENCE_ROOT/$task_id" \
        --output_dir "$RUN_ROOT/$task_id/$config_id" \
        --config_id "$config_id" \
        --softmax_method "$softmax_method" \
        --gelu_method "$gelu_method" \
        --softmax_ode_iter 32 \
        --softmax_rk2_iter 32 \
        --seed 42 \
        --device cuda
      ;;
    *)
      echo "unknown task: $task_id" >&2
      exit 1
      ;;
  esac
}

echo "=== Approximation runs ==="
for config_id in shaft degree14; do
  if [[ "$config_id" == "shaft" ]]; then
    softmax_method="ode"
    gelu_method="fourier"
  else
    softmax_method="rk2"
    gelu_method="degree14"
  fi

  echo "--- $config_id : GPT-2 ---"
  run_case gpt2_len128 "$GPT2_MANIFEST" "$config_id" "$softmax_method" "$gelu_method"
  echo "--- $config_id : ViT ---"
  run_case vit_base224 "$VIT_MANIFEST" "$config_id" "$softmax_method" "$gelu_method"
  echo "--- $config_id : 3DGS ---"
  run_case 3dgs "$THREEDGS_MANIFEST" "$config_id" "$softmax_method" "$gelu_method"
done

echo "=== Summaries ==="
python3 "$CODE_DIR/summarize_plaintext_task_metrics_gpt2_vit_3dgs.py" \
  --result-root "$RESULT_ROOT" \
  --summary-dir "$SUMMARY_DIR"

python3 "$CODE_DIR/plot_plaintext_task_metrics_gpt2_vit_3dgs.py" \
  --summary-json "$SUMMARY_DIR/summary.json" \
  --summary-dir "$SUMMARY_DIR"

echo "Plaintext task-metric experiment completed: $RESULT_ROOT"
