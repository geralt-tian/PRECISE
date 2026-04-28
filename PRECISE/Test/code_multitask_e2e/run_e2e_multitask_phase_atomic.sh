#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <result_root> <task> <network> <repeats>" >&2
  exit 1
fi

RESULT_ROOT="$1"
TASK="$2"
NETWORK="$3"
REPEATS="$4"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SINGLE_CASE="$SCRIPT_DIR/run_e2e_multitask_single_case.sh"

task_methods() {
  case "$1" in
    gpt2_len128|vit_base224)
      echo "crypten_bolt shaft degree8 degree14"
      ;;
    3dgs)
      echo "crypten_bolt shaft degree8 degree14"
      ;;
    *)
      echo "unknown task: $1" >&2
      exit 1
      ;;
  esac
}

read -r -a METHOD_LIST <<< "$(task_methods "$TASK")"

for METHOD in "${METHOD_LIST[@]}"; do
  for RUN_ID in $(seq -f "%02g" 1 "$REPEATS"); do
    echo "--- Running $TASK / $NETWORK / $METHOD / run_$RUN_ID ---"
    bash "$SINGLE_CASE" "$RESULT_ROOT" "$TASK" "$NETWORK" "$METHOD" "$RUN_ID"
  done
done

echo "Completed phase $TASK / $NETWORK / repeats=$REPEATS"
