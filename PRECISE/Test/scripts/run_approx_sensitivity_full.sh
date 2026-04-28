#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
RESULT_ROOT="$TEST_DIR/results/approx_sensitivity"
REFERENCE_ROOT="$RESULT_ROOT/reference"
RUN_ROOT="$RESULT_ROOT/runs"
SUMMARY_DIR="$RESULT_ROOT/summary"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REFERENCE_BACKEND="plaintext_reference_exact_v2"
RUNNER_BACKEND="plaintext_approx_runner_v1"

mkdir -p "$REFERENCE_ROOT" "$RUN_ROOT" "$SUMMARY_DIR"

run_bert_reference() {
  local manifest="$1"
  local task_id="$2"
  if [[ -f "$REFERENCE_ROOT/$task_id/reference_summary.json" ]]; then
    if "$PYTHON_BIN" - "$REFERENCE_ROOT/$task_id/reference_summary.json" "$REFERENCE_BACKEND" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
backend = sys.argv[2]
payload = json.loads(summary_path.read_text(encoding="utf-8"))
sys.exit(0 if payload.get("runner_backend") == backend else 1)
PY
    then
      echo "Reusing plaintext reference: $task_id"
      return
    fi
    echo "Discarding stale plaintext reference: $task_id"
    rm -rf "$REFERENCE_ROOT/$task_id"
  fi
  "$PYTHON_BIN" "$TEST_DIR/code/run_plaintext_bert_reference.py" \
    --manifest "$manifest" \
    --output_dir "$REFERENCE_ROOT/$task_id" \
    --seed 42
}

run_bert_plaintext() {
  local manifest="$1"
  local task_id="$2"
  local config_id="$3"
  local softmax_method="$4"
  local gelu_method="$5"
  local result_path="$RUN_ROOT/$task_id/$config_id/result.json"
  if [[ -f "$result_path" ]]; then
    if "$PYTHON_BIN" - "$result_path" "$RUNNER_BACKEND" <<'PY'
import json
import sys
from pathlib import Path

result_path = Path(sys.argv[1])
backend = sys.argv[2]
data = json.loads(result_path.read_text(encoding="utf-8"))
sys.exit(0 if data.get("runner_backend") == backend else 1)
PY
    then
      echo "Reusing plaintext result: $task_id / $config_id"
      return
    fi
    echo "Discarding stale plaintext result: $task_id / $config_id"
    rm -rf "$RUN_ROOT/$task_id/$config_id"
  fi
  "$PYTHON_BIN" "$TEST_DIR/code/run_plaintext_bert_task.py" \
    --manifest "$manifest" \
    --reference_dir "$REFERENCE_ROOT/$task_id" \
    --output_dir "$RUN_ROOT/$task_id/$config_id" \
    --config_id "$config_id" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --seed 42 \
    --device cuda
}

run_3dgs_reference() {
  if [[ -f "$REFERENCE_ROOT/3dgs/reference_summary.json" ]]; then
    if "$PYTHON_BIN" - "$REFERENCE_ROOT/3dgs/reference_summary.json" "$REFERENCE_BACKEND" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
backend = sys.argv[2]
payload = json.loads(summary_path.read_text(encoding="utf-8"))
sys.exit(0 if payload.get("runner_backend") == backend else 1)
PY
    then
      echo "Reusing plaintext reference: 3dgs"
      return
    fi
    echo "Discarding stale plaintext reference: 3dgs"
    rm -rf "$REFERENCE_ROOT/3dgs"
  fi
  "$PYTHON_BIN" "$TEST_DIR/code/run_plaintext_3dgs_reference.py" \
    --manifest "$TEST_DIR/subjects_3dgs_4.json" \
    --output_dir "$REFERENCE_ROOT/3dgs" \
    --seed 42 \
    --device cuda
}

run_3dgs_plaintext() {
  local config_id="$1"
  local softmax_method="$2"
  local gelu_method="$3"
  if [[ -f "$RUN_ROOT/3dgs/$config_id/result.json" ]]; then
    if "$PYTHON_BIN" - "$RUN_ROOT/3dgs/$config_id/result.json" "$RUNNER_BACKEND" <<'PY'
import json
import sys
from pathlib import Path

result_path = Path(sys.argv[1])
backend = sys.argv[2]
payload = json.loads(result_path.read_text(encoding="utf-8"))
sys.exit(0 if payload.get("runner_backend") == backend else 1)
PY
    then
      echo "Reusing plaintext result: 3dgs / $config_id"
      return
    fi
    echo "Discarding stale plaintext result: 3dgs / $config_id"
    rm -rf "$RUN_ROOT/3dgs/$config_id"
  fi
  "$PYTHON_BIN" "$TEST_DIR/code/run_plaintext_3dgs_task.py" \
    --manifest "$TEST_DIR/subjects_3dgs_4.json" \
    --reference_dir "$REFERENCE_ROOT/3dgs" \
    --output_dir "$RUN_ROOT/3dgs/$config_id" \
    --config_id "$config_id" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --seed 42 \
    --device cuda
}

echo "=== Plaintext References ==="
run_bert_reference "$TEST_DIR/bert_sst2_128.json" "bert_sst2"
run_bert_reference "$TEST_DIR/bert_qnli_128.json" "bert_qnli"
run_3dgs_reference

declare -a CONFIG_MATRIX=(
  "A1 reciprocal fourier"
  "A2 rk2 fourier"
  "A3 reciprocal rk8"
  "A4 rk2 rk8"
  "A5 ode fourier"
)

echo "=== Approximation Runs ==="
for entry in "${CONFIG_MATRIX[@]}"; do
  read -r config_id softmax_method gelu_method <<<"$entry"
  echo "--- $config_id : BERT SST-2 ---"
  run_bert_plaintext "$TEST_DIR/bert_sst2_128.json" "bert_sst2" "$config_id" "$softmax_method" "$gelu_method"
  echo "--- $config_id : BERT QNLI ---"
  run_bert_plaintext "$TEST_DIR/bert_qnli_128.json" "bert_qnli" "$config_id" "$softmax_method" "$gelu_method"
  echo "--- $config_id : 3DGS ---"
  run_3dgs_plaintext "$config_id" "$softmax_method" "$gelu_method"
done

echo "=== Summaries ==="
"$PYTHON_BIN" "$TEST_DIR/code/summarize_approx_sensitivity.py" \
  --result_root "$RESULT_ROOT" \
  --summary_dir "$SUMMARY_DIR"

"$PYTHON_BIN" "$TEST_DIR/code/plot_approx_sensitivity.py" \
  --result_root "$RESULT_ROOT" \
  --summary_dir "$SUMMARY_DIR"

echo "Approximation sensitivity experiment completed."
