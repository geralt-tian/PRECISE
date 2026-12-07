#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PATCH_DIR="$ROOT_DIR/PRECISE/Test/code_multitask_e2e"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/task_overhead_${TIMESTAMP}}"
REPEATS="${REPEATS:-3}"
TASKS="${TASKS:-bert_qnli gpt2_len128 vit_base224}"
METHODS="${METHODS:-crypten_bolt shaft degree16}"

mkdir -p "$RESULT_ROOT/raw" "$RESULT_ROOT/summary" "$RESULT_ROOT/figures"

for NETWORK in LAN WAN; do
  for TASK in $TASKS; do
    for METHOD in $METHODS; do
      for RUN_ID in $(seq -f "%02g" 1 "$REPEATS"); do
        echo "=== Running $TASK / $NETWORK / $METHOD / run_$RUN_ID ==="
        bash "$PATCH_DIR/run_e2e_multitask_single_case.sh" \
          "$RESULT_ROOT" "$TASK" "$NETWORK" "$METHOD" "$RUN_ID"
      done
    done
  done
done

python3 -u "$PATCH_DIR/summarize_e2e_multitask_compare.py" \
  --result-root "$RESULT_ROOT" \
  --summary-dir "$RESULT_ROOT/summary"

echo "End-to-end Transformer overhead results written to: $RESULT_ROOT"
