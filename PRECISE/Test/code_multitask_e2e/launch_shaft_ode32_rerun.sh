#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
RESULT_ROOT="${1:-$TEST_DIR/results/shaft_ode32_rerun_$(date +%Y%m%d_%H%M%S)}"
E2E_ROOT="$RESULT_ROOT/e2e"
BERT_ROOT="$RESULT_ROOT/bert"

run_e2e_case() {
  local task="$1"
  local network="$2"
  bash "$TEST_DIR/code_multitask_e2e/run_e2e_multitask_single_case.sh" \
    "$E2E_ROOT" "$task" "$network" shaft 01
}

mkdir -p "$RESULT_ROOT"

{
  echo "result_root=$RESULT_ROOT"
  echo "started_at=$(date --iso-8601=seconds)"

  run_e2e_case gpt2_len128 LAN
  run_e2e_case gpt2_len128 WAN
  run_e2e_case vit_base224 LAN
  run_e2e_case vit_base224 WAN

  REPEATS=1 NETWORKS="LAN WAN" METHODS="shaft" \
    bash "$TEST_DIR/code_missing_rows/run_bert_missing_rows.sh" "$BERT_ROOT"

  python3 - "$RESULT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
e2e_root = root / "e2e"
bert_root = root / "bert"

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)

summary = {
    "result_root": str(root),
    "gpt2": {},
    "vit": {},
    "bert": {},
}

for task in ("gpt2_len128", "vit_base224"):
    task_key = "gpt2" if task == "gpt2_len128" else "vit"
    for network in ("LAN", "WAN"):
        path = e2e_root / "raw" / task / network / "shaft" / "run_01" / "result.json"
        summary[task_key][network] = load_json(path)

bert_summary = load_json(bert_root / "summary" / "summary.json")
for row in bert_summary["rows"]:
    if row["Framework"] == "SHAFT":
        summary["bert"] = row
        break

with open(root / "summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
PY

  echo "finished_at=$(date --iso-8601=seconds)"
} | tee "$RESULT_ROOT/driver.log"

echo "$RESULT_ROOT"
