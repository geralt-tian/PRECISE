#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_degree14_e2e"
ENTRYPOINT="$PATCH_DIR/test_full_encrypted_with_decoder_degree14_fix16.py"
IMAGE_PATH="$ROOT_DIR/FastAvatar/docs/assets/images/input1.png"
RESULT_ROOT="${RESULT_ROOT:-}"
REPEATS="${REPEATS:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/e2e_degree14_update_${TIMESTAMP}"
fi
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/raw" "$RESULT_ROOT/summary" "$RESULT_ROOT/figures"

COMMON_ARGS=(
  --image "$IMAGE_PATH"
  --precision_bits 16
  --softmax_method rk2
  --softmax_rk2_iter 8
  --relu_method millionaire
  --gelu_rk8_compare_bitwidth 32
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
  python3 - "$run_dir/stats.json" <<'PY'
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
  local method="$2"
  local run_dir="$3"
  local gelu_method="rk8"
  if [[ "$method" == "degree14" ]]; then
    gelu_method="degree14"
  fi

  mkdir -p "$run_dir"
  {
    printf "network=%s\n" "$network"
    printf "network_profile=%s\n" "$(tc qdisc show dev lo | tr '\n' ' ')"
    printf "method=%s\n" "$method"
    printf "gelu_method=%s\n" "$gelu_method"
    printf "output_dir=%s\n" "$run_dir"
  } > "$run_dir/command.txt"

  python3 -u "$ENTRYPOINT" \
    "${COMMON_ARGS[@]}" \
    --gelu_method "$gelu_method" \
    --output_dir "$run_dir" \
    | tee "$run_dir/run.log"

  validate_run_artifacts "$run_dir"
}

trap reset_network EXIT

cd "$ROOT_DIR/PRECISE"

for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
    PROFILE_DESC="LAN(1000mbit,0.4ms one-way)"
  else
    setup_wan
    PROFILE_DESC="WAN(100mbit,40ms one-way)"
  fi

  echo "=== E2E degree compare: $NETWORK / $PROFILE_DESC ==="
  for METHOD in degree8 degree14; do
    for RUN_ID in $(seq -f "%02g" 1 "$REPEATS"); do
      RUN_DIR="$RESULT_ROOT/raw/$NETWORK/$METHOD/run_$RUN_ID"
      echo "--- Running $NETWORK / $METHOD / run_$RUN_ID ---"
      run_case "$NETWORK" "$METHOD" "$RUN_DIR"
    done
  done
done

python3 -u "$PATCH_DIR/summarize_e2e_degree_compare.py" \
  --result-root "$RESULT_ROOT" \
  --summary-dir "$RESULT_ROOT/summary"

python3 -u "$PATCH_DIR/plot_e2e_degree_compare.py" \
  --paper-table-json "$RESULT_ROOT/summary/paper_table.json" \
  --figure-data-json "$RESULT_ROOT/summary/figure_data.json" \
  --output-dir "$RESULT_ROOT/figures"

echo "E2E degree compare results written to: $RESULT_ROOT"
