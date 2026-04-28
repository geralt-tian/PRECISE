#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <result_root> <pid_to_wait>" >&2
  exit 1
fi

RESULT_ROOT="$1"
WAIT_PID="$2"
E2E_ROOT="$RESULT_ROOT/e2e"
LOG_PATH="$RESULT_ROOT/append_3dgs.log"

while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 30
done

{
  echo "append_started_at=$(date --iso-8601=seconds)"
  bash PRECISE/Test/code_multitask_e2e/run_e2e_multitask_single_case.sh "$E2E_ROOT" 3dgs LAN shaft 01
  bash PRECISE/Test/code_multitask_e2e/run_e2e_multitask_single_case.sh "$E2E_ROOT" 3dgs WAN shaft 01
  echo "append_finished_at=$(date --iso-8601=seconds)"
} | tee -a "$LOG_PATH"
