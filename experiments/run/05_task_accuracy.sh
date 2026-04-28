#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/task_accuracy_${TIMESTAMP}}"
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT"

if [[ ! -f "$ROOT_DIR/PRECISE/Test/cache/lambada_openai/lambada_test.jsonl" || ! -f "$ROOT_DIR/PRECISE/Test/cache/wikitext103/wiki.test.tokens" ]]; then
  echo "Missing GPT-2 public data cache; running scripts/download_data.sh"
  bash "$ROOT_DIR/scripts/download_data.sh"
fi

RESULT_ROOT="$RESULT_ROOT/bert_gpt2" bash "$ROOT_DIR/PRECISE/Test/scripts/run_accuracy_redesign_bert_gpt2.sh"
RESULT_ROOT="$RESULT_ROOT/3davatar" bash "$ROOT_DIR/PRECISE/Test/code_degree14_e2e/run_3dgs_quality_degree_compare.sh"
echo "Task accuracy outputs written to: $RESULT_ROOT"
