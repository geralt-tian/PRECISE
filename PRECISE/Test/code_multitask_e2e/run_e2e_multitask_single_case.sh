#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "Usage: $0 <result_root> <task> <network> <method> <run_id>" >&2
  exit 1
fi

RESULT_ROOT="$1"
TASK="$2"
NETWORK="$3"
METHOD="$4"
RUN_ID="$5"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_multitask_e2e"
BERT_ENTRY="$PATCH_DIR/run_private_bert_task_multitask.py"
GPT2_ENTRY="$PATCH_DIR/run_private_gpt2_task.py"
VIT_ENTRY="$PATCH_DIR/run_private_vit_task.py"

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

map_method_to_profile() {
  case "$1" in
    shaft|crypten_bolt) echo "shaft" ;;
    degree8|degree14|degree16) echo "ours" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_softmax() {
  case "$1" in
    shaft) echo "ode" ;;
    crypten_bolt) echo "reciprocal" ;;
    degree8|degree14|degree16) echo "rk2" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_gelu() {
  case "$1" in
    shaft) echo "fourier" ;;
    crypten_bolt) echo "bolt" ;;
    degree8) echo "rk8" ;;
    degree14) echo "degree14" ;;
    degree16) echo "degree16" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_relu() {
  case "$1" in
    shaft|crypten_bolt) echo "original" ;;
    degree8|degree14|degree16) echo "millionaire" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

validate_result_json() {
  local run_dir="$1"
  [[ -f "$run_dir/result.json" ]] || { echo "Missing result.json: $run_dir/result.json" >&2; exit 1; }
}

ensure_bert_reference() {
  local ref_dir="${BERT_REFERENCE_DIR:-$RESULT_ROOT/reference/bert_qnli}"
  if [[ ! -f "$ref_dir/reference_summary.json" ]]; then
    mkdir -p "$ref_dir"
    python3 -u "$TEST_DIR/code/run_plaintext_bert_reference.py" \
      --manifest "$PATCH_DIR/bert_qnli_2sample.json" \
      --output_dir "$ref_dir" \
      --seed 42 \
      --device cuda
  fi
  echo "$ref_dir"
}

run_gpt2_case() {
  local method="$1"
  local run_dir="$2"
  mkdir -p "$run_dir"
  python3 -u "$GPT2_ENTRY" \
    --manifest "$PATCH_DIR/gpt2_len128.json" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --approx_profile "$(map_method_to_profile "$method")" \
    --softmax_method "$(map_method_to_softmax "$method")" \
    --gelu_method "$(map_method_to_gelu "$method")" \
    --relu_method "$(map_method_to_relu "$method")" \
    --precision_bits 16 \
    --seed 42 \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --gelu_rk8_compare_bitwidth 32 \
    --use_cuda

  validate_result_json "$run_dir"
}

run_bert_case() {
  local method="$1"
  local run_dir="$2"
  local ref_dir
  ref_dir="$(ensure_bert_reference)"
  mkdir -p "$run_dir"
  python3 -u "$BERT_ENTRY" \
    --manifest "$PATCH_DIR/bert_qnli_2sample.json" \
    --reference_dir "$ref_dir" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --approx_profile "$(map_method_to_profile "$method")" \
    --softmax_method "$(map_method_to_softmax "$method")" \
    --gelu_method "$(map_method_to_gelu "$method")" \
    --relu_method "$(map_method_to_relu "$method")" \
    --precision_bits 16 \
    --seed 42 \
    --softmax_ode_iter 32 \
    --batch_size 1 \
    --softmax_rk2_iter 8 \
    --gelu_rk8_compare_bitwidth 32 \
    --use_cuda

  validate_result_json "$run_dir"
}

run_vit_case() {
  local method="$1"
  local run_dir="$2"
  mkdir -p "$run_dir"
  python3 -u "$VIT_ENTRY" \
    --manifest "$PATCH_DIR/vit_base_224_1sample.json" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --approx_profile "$(map_method_to_profile "$method")" \
    --softmax_method "$(map_method_to_softmax "$method")" \
    --gelu_method "$(map_method_to_gelu "$method")" \
    --relu_method "$(map_method_to_relu "$method")" \
    --precision_bits 16 \
    --seed 42 \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --gelu_rk8_compare_bitwidth 32 \
    --use_cuda

  validate_result_json "$run_dir"
}

mkdir -p "$RESULT_ROOT/raw" "$RESULT_ROOT/summary" "$RESULT_ROOT/figures"
RUN_DIR="$RESULT_ROOT/raw/$TASK/$NETWORK/$METHOD/run_$RUN_ID"

if [[ -e "$RUN_DIR" ]]; then
  echo "Run directory already exists: $RUN_DIR" >&2
  exit 1
fi

trap reset_network EXIT

if [[ "$NETWORK" == "RAW" ]]; then
  reset_network
elif [[ "$NETWORK" == "LAN" ]]; then
  setup_lan
elif [[ "$NETWORK" == "WAN" ]]; then
  setup_wan
else
  echo "unknown network: $NETWORK" >&2
  exit 1
fi

case "$TASK" in
  bert_qnli)
    run_bert_case "$METHOD" "$RUN_DIR"
    ;;
  gpt2_len128)
    run_gpt2_case "$METHOD" "$RUN_DIR"
    ;;
  vit_base224)
    run_vit_case "$METHOD" "$RUN_DIR"
    ;;
  *)
    echo "unknown task: $TASK" >&2
    exit 1
    ;;
esac

echo "Completed $TASK / $NETWORK / $METHOD / run_$RUN_ID"
