#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TEST_DIR="$ROOT_DIR/Test"
CODE_DIR="$TEST_DIR/code"
ENTRYPOINT="$ROOT_DIR/ReplaceAvatar/test_full_encrypted_with_decoder.py"
IMAGE_PATH="$ROOT_DIR/FastAvatar/docs/assets/images/input1.png"
RESULT_ROOT="${RESULT_ROOT:-}"
REPEATS="${REPEATS:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/compare32_proof_aligned_${TIMESTAMP}"
  if [[ -e "$RESULT_ROOT" ]]; then
    echo "Result root already exists: $RESULT_ROOT" >&2
    exit 1
  fi
fi

E2E_ROOT="$RESULT_ROOT/e2e"
if [[ -e "$E2E_ROOT" ]]; then
  echo "E2E result directory already exists: $E2E_ROOT" >&2
  exit 1
fi

mkdir -p "$E2E_ROOT/raw" "$E2E_ROOT/summary"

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

setup_lan() {
  tc qdisc del dev lo root 2>/dev/null || true
  tc qdisc add dev lo root handle 1: htb default 1
  tc class add dev lo parent 1: classid 1:1 htb rate 1000mbit
  tc qdisc add dev lo parent 1:1 netem delay 0.4ms
}

setup_wan() {
  tc qdisc del dev lo root 2>/dev/null || true
  tc qdisc add dev lo root handle 1: htb default 1
  tc class add dev lo parent 1: classid 1:1 htb rate 100mbit
  tc qdisc add dev lo parent 1:1 netem delay 40ms
}

reset_network() {
  tc qdisc del dev lo root 2>/dev/null || true
}

validate_run_artifacts() {
  local run_dir="$1"
  for required in stats.json run.log splats.ply final_outputs.pt; do
    [[ -f "$run_dir/$required" ]] || { echo "Missing $required: $run_dir/$required" >&2; exit 1; }
  done
  python - "$run_dir/stats.json" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    payload = json.load(handle)
perf = payload["performance_summary"]
assert perf["total_comm_bytes"] == perf["offline_comm_bytes"] + perf["online_comm_bytes"]
assert perf["total_comm_rounds"] == perf["offline_comm_rounds"] + perf["online_comm_rounds"]
assert perf["total_time_seconds"] >= 0
artifacts = payload.get("artifacts", {})
assert "splats_ply" in artifacts
assert "final_outputs" in artifacts
print(f"Validated {sys.argv[1]}")
PY
}

run_case() {
  local network="$1"
  local config_name="$2"
  local softmax_bitwidth="$3"
  local gelu_bitwidth="$4"
  local run_dir="$5"

  local softmax_flag="--softmax_rk2_use_32bit_compare"
  if [[ "$softmax_bitwidth" == "64" ]]; then
    softmax_flag="--no-softmax_rk2_use_32bit_compare"
  fi

  mkdir -p "$run_dir"
  {
    printf "network=%s\n" "$network"
    printf "config=%s\n" "$config_name"
    printf "softmax_compare_bitwidth=%s\n" "$softmax_bitwidth"
    printf "gelu_compare_bitwidth=%s\n" "$gelu_bitwidth"
    printf "output_dir=%s\n" "$run_dir"
  } > "$run_dir/command.txt"

  python -u "$ENTRYPOINT" \
    "${COMMON_ARGS[@]}" \
    "$softmax_flag" \
    --gelu_rk8_compare_bitwidth "$gelu_bitwidth" \
    --output_dir "$run_dir" \
    | tee "$run_dir/run.log"

  validate_run_artifacts "$run_dir"
}

trap reset_network EXIT

cd "$ROOT_DIR/ReplaceAvatar"

CONFIG_MATRIX=(
  "softmax64_gelu64 64 64"
  "softmax32_gelu64 32 64"
  "softmax64_gelu32 64 32"
  "softmax32_gelu32 32 32"
)

for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
  else
    setup_wan
  fi

  echo "=== E2E compare32: $NETWORK ==="
  for config_entry in "${CONFIG_MATRIX[@]}"; do
    read -r CONFIG_NAME SOFTMAX_BITWIDTH GELU_BITWIDTH <<<"$config_entry"
    for RUN_ID in $(seq -f "%02g" 1 "$REPEATS"); do
      RUN_DIR="$E2E_ROOT/raw/$NETWORK/$CONFIG_NAME/run_$RUN_ID"
      echo "--- Running $NETWORK / $CONFIG_NAME / run_$RUN_ID ---"
      run_case "$NETWORK" "$CONFIG_NAME" "$SOFTMAX_BITWIDTH" "$GELU_BITWIDTH" "$RUN_DIR"
    done
  done
done

python -u "$CODE_DIR/summarize_e2e_compare32.py" \
  --e2e-root "$E2E_ROOT" \
  --summary-dir "$E2E_ROOT/summary"

echo "E2E compare32 results written to: $E2E_ROOT"
