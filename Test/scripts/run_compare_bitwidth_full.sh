#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TEST_DIR="$ROOT_DIR/Test"
RESULT_ROOT="$TEST_DIR/results/compare_bitwidth_full"
FORMAL_ROOT="$RESULT_ROOT/formal"
SMOKE_ROOT="$RESULT_ROOT/smoke"
SUMMARY_DIR="$RESULT_ROOT/summary"
REPEATS="${REPEATS:-1}"

ENTRYPOINT="$ROOT_DIR/ReplaceAvatar/test_full_encrypted_with_decoder.py"
SUMMARY_SCRIPT="$TEST_DIR/scripts/summarize_compare_bitwidth.py"
IMAGE_PATH="$ROOT_DIR/FastAvatar/docs/assets/images/input1.png"

COMMON_ARGS=(
  --image "$IMAGE_PATH"
  --precision_bits 16
  --softmax_method rk2
  --softmax_rk2_iter 8
  --gelu_method rk8
  --relu_method millionaire
  --use_cuda
  --seed 42
)

mkdir -p "$FORMAL_ROOT" "$SMOKE_ROOT" "$SUMMARY_DIR"

if ! [[ "$REPEATS" =~ ^[0-9]+$ ]] || [[ "$REPEATS" -lt 1 ]]; then
  echo "REPEATS must be a positive integer, got: $REPEATS" >&2
  exit 1
fi

cd "$ROOT_DIR/ReplaceAvatar"

validate_run_artifacts() {
  local run_dir="$1"
  local stats_path="$run_dir/stats.json"
  local ply_path="$run_dir/splats.ply"
  local log_path="$run_dir/run.log"

  [[ -f "$stats_path" ]] || { echo "Missing stats.json: $stats_path" >&2; exit 1; }
  [[ -f "$ply_path" ]] || { echo "Missing splats.ply: $ply_path" >&2; exit 1; }
  [[ -f "$log_path" ]] || { echo "Missing run.log: $log_path" >&2; exit 1; }

  python - "$stats_path" <<'PY'
import json
import sys

stats_path = sys.argv[1]
with open(stats_path, "r", encoding="utf-8") as f:
    data = json.load(f)

perf = data["performance_summary"]
assert perf["total_comm_bytes"] == perf["offline_comm_bytes"] + perf["online_comm_bytes"]
assert perf["total_comm_rounds"] == perf["offline_comm_rounds"] + perf["online_comm_rounds"]
assert perf["total_time_seconds"] >= 0
print(f"Validated {stats_path}")
PY
}

run_case() {
  local config_name="$1"
  local softmax_bitwidth="$2"
  local gelu_bitwidth="$3"
  local run_dir="$4"

  local softmax_args=("--softmax_rk2_use_32bit_compare")
  if [[ "$softmax_bitwidth" == "64" ]]; then
    softmax_args=("--no-softmax_rk2_use_32bit_compare")
  fi

  mkdir -p "$run_dir"

  python - "$run_dir/command.txt" <<'PY'
import sys
from pathlib import Path

Path(sys.argv[1]).write_text("", encoding="utf-8")
PY

  {
    printf "config=%s\n" "$config_name"
    printf "softmax_compare_bitwidth=%s\n" "$softmax_bitwidth"
    printf "gelu_compare_bitwidth=%s\n" "$gelu_bitwidth"
    printf "output_dir=%s\n" "$run_dir"
  } > "$run_dir/command.txt"

  python -u "$ENTRYPOINT" \
    "${COMMON_ARGS[@]}" \
    "${softmax_args[@]}" \
    --gelu_rk8_compare_bitwidth "$gelu_bitwidth" \
    --output_dir "$run_dir" \
    | tee "$run_dir/run.log"

  validate_run_artifacts "$run_dir"
}

echo "=== Smoke Run ==="
if [[ -f "$SMOKE_ROOT/softmax32_gelu32/stats.json" ]]; then
  echo "Reusing existing smoke result: $SMOKE_ROOT/softmax32_gelu32"
  validate_run_artifacts "$SMOKE_ROOT/softmax32_gelu32"
else
  run_case "softmax32_gelu32" "32" "32" "$SMOKE_ROOT/softmax32_gelu32"
fi

declare -a CONFIG_MATRIX=(
  "softmax32_gelu32 32 32"
  "softmax64_gelu32 64 32"
  "softmax32_gelu64 32 64"
  "softmax64_gelu64 64 64"
)

echo "=== Formal Runs ==="
for config_entry in "${CONFIG_MATRIX[@]}"; do
  read -r config_name softmax_bitwidth gelu_bitwidth <<<"$config_entry"
  while IFS= read -r run_id; do
    run_dir="$FORMAL_ROOT/$config_name/run_$run_id"
    if [[ -f "$run_dir/stats.json" && -f "$run_dir/splats.ply" && -f "$run_dir/run.log" ]]; then
      echo "--- Reusing $config_name / run_$run_id ---"
      validate_run_artifacts "$run_dir"
      continue
    fi
    echo "--- Running $config_name / run_$run_id ---"
    run_case "$config_name" "$softmax_bitwidth" "$gelu_bitwidth" "$run_dir"
  done < <(seq -f "%02g" 1 "$REPEATS")
done

echo "=== Summarizing Results ==="
python "$SUMMARY_SCRIPT" \
  --formal_root "$FORMAL_ROOT" \
  --summary_dir "$SUMMARY_DIR" \
  --max-runs-per-config "$REPEATS"

echo "All experiments completed."
