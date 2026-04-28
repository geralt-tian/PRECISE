#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_multitask_e2e"
DEGREE_DIR="$TEST_DIR/code_degree14_e2e"
THREEDGS_ENTRY="$DEGREE_DIR/test_full_encrypted_with_decoder_degree14_fix16.py"
BERT_BASE_ENTRY="$TEST_DIR/code/run_private_bert_task.py"
BERT_DEGREE14_ENTRY="$TEST_DIR/code_rk14_s3/run_private_bert_task_rk14_s3.py"
GPT2_ENTRY="$PATCH_DIR/run_private_gpt2_task.py"
VIT_ENTRY="$PATCH_DIR/run_private_vit_task.py"
IMAGE_PATH="$ROOT_DIR/FastAvatar/docs/assets/images/input1.png"
RESULT_ROOT="${RESULT_ROOT:-}"
REPEATS="${REPEATS:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/e2e_multitask_${TIMESTAMP}"
fi
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/raw" "$RESULT_ROOT/summary" "$RESULT_ROOT/figures" "$RESULT_ROOT/reference"
BERT_REFERENCE_DIR="${BERT_REFERENCE_DIR:-$RESULT_ROOT/reference/bert_qnli}"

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
    shaft) echo "shaft" ;;
    degree8|degree14) echo "ours" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_softmax() {
  case "$1" in
    shaft) echo "ode" ;;
    degree8|degree14) echo "rk2" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_gelu() {
  case "$1" in
    shaft) echo "fourier" ;;
    degree8) echo "rk8" ;;
    degree14) echo "degree14" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

map_method_to_relu() {
  case "$1" in
    shaft) echo "original" ;;
    degree8|degree14) echo "millionaire" ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

validate_result_json() {
  local run_dir="$1"
  [[ -f "$run_dir/result.json" ]] || { echo "Missing result.json: $run_dir/result.json" >&2; exit 1; }
}

validate_3dgs_run() {
  local run_dir="$1"
  for required in stats.json run.log splats.ply final_outputs.pt; do
    [[ -f "$run_dir/$required" ]] || { echo "Missing $required: $run_dir/$required" >&2; exit 1; }
  done
}

ensure_bert_reference() {
  if [[ -f "$BERT_REFERENCE_DIR/reference_summary.json" && -f "$BERT_REFERENCE_DIR/predictions.npy" ]]; then
    return
  fi
  echo "=== Building BERT QNLI plaintext reference: $BERT_REFERENCE_DIR ==="
  python3 -u "$TEST_DIR/code/run_plaintext_bert_reference.py" \
    --manifest "$TEST_DIR/bert_qnli_128.json" \
    --output_dir "$BERT_REFERENCE_DIR" \
    --seed 42 \
    --device cuda
}

run_bert_case() {
  local network="$1"
  local method="$2"
  local run_dir="$3"
  local softmax_method gelu_method
  softmax_method="$(map_method_to_softmax "$method")"
  gelu_method="$(map_method_to_gelu "$method")"
  local entrypoint="$BERT_BASE_ENTRY"
  if [[ "$method" == "degree14" ]]; then
    entrypoint="$BERT_DEGREE14_ENTRY"
  fi

  mkdir -p "$run_dir"
  python3 -u "$entrypoint" \
    --manifest "$TEST_DIR/bert_qnli_128.json" \
    --reference_dir "$BERT_REFERENCE_DIR" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --precision_bits 16 \
    --seed 42 \
    --batch_size 1 \
    --use_cuda

  validate_result_json "$run_dir"
}

run_gpt2_case() {
  local network="$1"
  local method="$2"
  local run_dir="$3"
  local approx_profile softmax_method gelu_method relu_method
  approx_profile="$(map_method_to_profile "$method")"
  softmax_method="$(map_method_to_softmax "$method")"
  gelu_method="$(map_method_to_gelu "$method")"
  relu_method="$(map_method_to_relu "$method")"

  mkdir -p "$run_dir"
  python3 -u "$GPT2_ENTRY" \
    --manifest "$PATCH_DIR/gpt2_len128.json" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --approx_profile "$approx_profile" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --relu_method "$relu_method" \
    --precision_bits 16 \
    --seed 42 \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --gelu_rk8_compare_bitwidth 32 \
    --use_cuda

  validate_result_json "$run_dir"
}

run_vit_case() {
  local network="$1"
  local method="$2"
  local run_dir="$3"
  local approx_profile softmax_method gelu_method relu_method
  approx_profile="$(map_method_to_profile "$method")"
  softmax_method="$(map_method_to_softmax "$method")"
  gelu_method="$(map_method_to_gelu "$method")"
  relu_method="$(map_method_to_relu "$method")"

  mkdir -p "$run_dir"
  python3 -u "$VIT_ENTRY" \
    --manifest "$PATCH_DIR/vit_base_224_1sample.json" \
    --output_dir "$run_dir" \
    --config_id "$method" \
    --approx_profile "$approx_profile" \
    --softmax_method "$softmax_method" \
    --gelu_method "$gelu_method" \
    --relu_method "$relu_method" \
    --precision_bits 16 \
    --seed 42 \
    --softmax_ode_iter 32 \
    --softmax_rk2_iter 8 \
    --gelu_rk8_compare_bitwidth 32 \
    --use_cuda

  validate_result_json "$run_dir"
}

run_3dgs_case() {
  local network="$1"
  local method="$2"
  local run_dir="$3"
  local softmax_method gelu_method relu_method
  softmax_method="$(map_method_to_softmax "$method")"
  gelu_method="$(map_method_to_gelu "$method")"
  relu_method="$(map_method_to_relu "$method")"

  mkdir -p "$run_dir"
  local command=(
    python3 -u "$THREEDGS_ENTRY"
    --image "$IMAGE_PATH"
    --precision_bits 16
    --softmax_method "$softmax_method"
    --gelu_method "$gelu_method"
    --relu_method "$relu_method"
    --softmax_ode_iter 32
    --softmax_rk2_iter 8
    --gelu_rk8_compare_bitwidth 32
    --seed 42
    --output_dir "$run_dir"
    --use_cuda
  )
  if [[ "$gelu_method" == "fourier" ]]; then
    command+=(--gelu_fs_terms 8)
  fi
  "${command[@]}" | tee "$run_dir/run.log"

  validate_3dgs_run "$run_dir"
}

trap reset_network EXIT

ensure_bert_reference

for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
  else
    setup_wan
  fi

  echo "=== Required task-overhead compare: $NETWORK ==="
  for TASK in bert_qnli gpt2_len128 vit_base224 3dgs; do
    for METHOD in shaft degree8 degree14; do
      for RUN_ID in $(seq -f "%02g" 1 "$REPEATS"); do
        RUN_DIR="$RESULT_ROOT/raw/$TASK/$NETWORK/$METHOD/run_$RUN_ID"
        echo "--- Running $TASK / $NETWORK / $METHOD / run_$RUN_ID ---"
        case "$TASK" in
          bert_qnli)
            run_bert_case "$NETWORK" "$METHOD" "$RUN_DIR"
            ;;
          gpt2_len128)
            run_gpt2_case "$NETWORK" "$METHOD" "$RUN_DIR"
            ;;
          vit_base224)
            run_vit_case "$NETWORK" "$METHOD" "$RUN_DIR"
            ;;
          3dgs)
            (
              cd "$ROOT_DIR/PRECISE"
              run_3dgs_case "$NETWORK" "$METHOD" "$RUN_DIR"
            )
            ;;
          *)
            echo "Unknown task: $TASK" >&2
            exit 1
            ;;
        esac
      done
    done
  done
done

python3 -u "$PATCH_DIR/summarize_e2e_multitask_compare.py" \
  --result-root "$RESULT_ROOT" \
  --summary-dir "$RESULT_ROOT/summary"

python3 -u "$PATCH_DIR/plot_e2e_multitask_compare.py" \
  --summary-json "$RESULT_ROOT/summary/summary.json" \
  --output-dir "$RESULT_ROOT/figures"

echo "Task-overhead results written to: $RESULT_ROOT"
