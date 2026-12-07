#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
RESULT_ROOT="${RESULT_ROOT:-$TEST_DIR/results/task_accuracy_$(date +%Y%m%d_%H%M%S)}"
REFERENCE_ROOT="$RESULT_ROOT/reference"
RUN_ROOT="$RESULT_ROOT/runs"
SUMMARY_DIR="$RESULT_ROOT/summary"

mkdir -p "$REFERENCE_ROOT" "$RUN_ROOT" "$SUMMARY_DIR"

json_get() {
  local json_path="$1"
  local key="$2"
  python3 - "$json_path" "$key" <<'PY'
import json
import sys

json_path, key = sys.argv[1], sys.argv[2]
with open(json_path, "r", encoding="utf-8") as handle:
    payload = json.load(handle)
print(payload[key])
PY
}

run_bert_config() {
  local manifest="$1"
  local reference_dir="$2"
  local output_dir="$3"
  local config_id="$4"
  local softmax_method="$5"
  local gelu_method="$6"
  python3 "$CODE_DIR/run_plaintext_bert_task.py" \
    --manifest "$manifest" \
    --reference_dir "$reference_dir" \
    --output_dir "$output_dir" \
    --config_id "$config_id" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --seed 42 \
    --device cuda
}

run_bert_task() {
  local task_id="$1"
  local manifest="$2"
  if [[ ! -f "$manifest" ]]; then
    echo "[SKIP] missing manifest: $manifest"
    return
  fi
  local model_path
  model_path="$(json_get "$manifest" "model_name_or_path")"
  if [[ "$model_path" == /* && ! -d "$model_path" ]]; then
    echo "[SKIP] missing local model checkpoint: $model_path"
    return
  fi
  python3 "$CODE_DIR/run_plaintext_bert_reference.py" \
    --manifest "$manifest" \
    --output_dir "$REFERENCE_ROOT/$task_id" \
    --seed 42 \
    --device cuda
  run_bert_config "$manifest" "$REFERENCE_ROOT/$task_id" "$RUN_ROOT/$task_id/shaft" "shaft" "ode" "fourier"
  run_bert_config "$manifest" "$REFERENCE_ROOT/$task_id" "$RUN_ROOT/$task_id/ours_degree16" "ours_degree16" "rk2" "degree16"
}

run_gpt2_wikitext() {
  local manifest="$1"
  if [[ ! -f "$manifest" ]]; then
    echo "[SKIP] missing manifest: $manifest"
    return
  fi
  local data_path
  data_path="$(json_get "$manifest" "data_path")"
  if [[ ! -f "$ROOT_DIR/$data_path" && ! -f "$data_path" ]]; then
    echo "[SKIP] missing WikiText-103 data file: $data_path"
    return
  fi
  python3 "$CODE_DIR/run_plaintext_gpt2_wikitext_reference.py" \
    --manifest "$manifest" \
    --output_dir "$REFERENCE_ROOT/gpt2_wikitext103" \
    --seed 42 \
    --device cuda
  python3 "$CODE_DIR/run_plaintext_gpt2_wikitext_task.py" \
    --manifest "$manifest" \
    --reference_dir "$REFERENCE_ROOT/gpt2_wikitext103" \
    --output_dir "$RUN_ROOT/gpt2_wikitext103/shaft" \
    --config_id shaft \
    --softmax_method ode \
    --gelu_method fourier \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --seed 42 \
    --device cuda
  python3 "$CODE_DIR/run_plaintext_gpt2_wikitext_task.py" \
    --manifest "$manifest" \
    --reference_dir "$REFERENCE_ROOT/gpt2_wikitext103" \
    --output_dir "$RUN_ROOT/gpt2_wikitext103/ours_degree16" \
    --config_id ours_degree16 \
    --softmax_method rk2 \
    --gelu_method degree16 \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --seed 42 \
    --device cuda
}

echo "=== BERT (GLUE: SST-2, QNLI, RTE, CoLA) ==="
run_bert_task "bert_sst2" "$TEST_DIR/bert_sst2_128.json"
run_bert_task "bert_qnli" "$TEST_DIR/bert_qnli_128.json"
run_bert_task "bert_rte" "$TEST_DIR/bert_rte_128.json"
run_bert_task "bert_cola" "$TEST_DIR/bert_cola_128.json"

echo "=== GPT-2 (WikiText-103) ==="
run_gpt2_wikitext "$TEST_DIR/gpt2_wikitext103_128.json"

echo "=== Summary ==="
python3 "$CODE_DIR/summarize_accuracy_redesign_bert_gpt2.py" \
  --result_root "$RESULT_ROOT" \
  --summary_dir "$SUMMARY_DIR"

echo "Task-quality evaluation completed: $RESULT_ROOT"
