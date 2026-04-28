#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <result_root>" >&2
  exit 1
fi

RESULT_ROOT="$1"
PID_FILE="$RESULT_ROOT/driver.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    PROC_STATUS="running"
  else
    PROC_STATUS="stopped"
  fi
else
  PID=""
  PROC_STATUS="unknown"
fi

python3 - "$RESULT_ROOT" "$PID" "$PROC_STATUS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
pid = sys.argv[2]
proc_status = sys.argv[3]

checks = {
    "gpt2_lan": root / "e2e" / "raw" / "gpt2_len128" / "LAN" / "shaft" / "run_01" / "result.json",
    "gpt2_wan": root / "e2e" / "raw" / "gpt2_len128" / "WAN" / "shaft" / "run_01" / "result.json",
    "vit_lan": root / "e2e" / "raw" / "vit_base224" / "LAN" / "shaft" / "run_01" / "result.json",
    "vit_wan": root / "e2e" / "raw" / "vit_base224" / "WAN" / "shaft" / "run_01" / "result.json",
    "bert_lan_01": root / "bert" / "raw" / "LAN" / "shaft" / "run_01" / "result.json",
    "bert_wan_01": root / "bert" / "raw" / "WAN" / "shaft" / "run_01" / "result.json",
    "bert_summary": root / "bert" / "summary" / "summary.json",
    "aggregate_summary": root / "summary.json",
}

payload = {
    "result_root": str(root),
    "pid": pid,
    "process_status": proc_status,
    "checks": {name: path.exists() for name, path in checks.items()},
}
payload["completed"] = all(payload["checks"].values())
print(json.dumps(payload, indent=2))
PY
