#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/task_overhead_${TIMESTAMP}}"
REPEATS="${REPEATS:-3}"

RESULT_ROOT="$RESULT_ROOT" REPEATS="$REPEATS" bash "$ROOT_DIR/PRECISE/Test/code_degree14_e2e/run_e2e_multitask_compare.sh"
