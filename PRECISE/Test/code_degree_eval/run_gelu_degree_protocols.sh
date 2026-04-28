#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code_degree_eval"
RESULT_ROOT="${RESULT_ROOT:-}"
REPEATS="${REPEATS:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/gelu_degree_eval_${TIMESTAMP}"
  if [[ -e "$RESULT_ROOT" ]]; then
    echo "Result root already exists: $RESULT_ROOT" >&2
    exit 1
  fi
fi

mkdir -p "$RESULT_ROOT"
LOG_FILE="$RESULT_ROOT/run.log"

setup_lan() {
  tc qdisc del dev lo root 2>/dev/null || true
  tc qdisc add dev lo root handle 1: htb default 1
  tc class add dev lo parent 1: classid 1:1 htb rate 1000mbit ceil 1000mbit
  tc qdisc add dev lo parent 1:1 handle 10: netem delay 0.4ms
}

setup_wan() {
  tc qdisc del dev lo root 2>/dev/null || true
  tc qdisc add dev lo root handle 1: htb default 1
  tc class add dev lo parent 1: classid 1:1 htb rate 100mbit ceil 100mbit
  tc qdisc add dev lo parent 1:1 handle 10: netem delay 40ms
}

reset_network() {
  tc qdisc del dev lo root 2>/dev/null || true
}

trap reset_network EXIT

{
  echo "Result root: $RESULT_ROOT"
  echo "Repeats: $REPEATS"
  echo "LAN profile: 1000mbit + 0.4ms one-way delay (0.8ms RTT)"
  echo "WAN profile: 100mbit + 40ms one-way delay (80ms RTT)"
} | tee "$LOG_FILE"

for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
  else
    setup_wan
  fi

  echo "=== GELU benchmark: $NETWORK ===" | tee -a "$LOG_FILE"
  python3 -u "$CODE_DIR/benchmark_gelu_degree_protocols.py" \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --output-dir "$RESULT_ROOT" \
    2>&1 | tee -a "$LOG_FILE"
done

python3 -u "$CODE_DIR/summarize_gelu_degree_protocols.py" \
  --result-root "$RESULT_ROOT" \
  2>&1 | tee -a "$LOG_FILE"

echo "GELU degree evaluation results written to: $RESULT_ROOT" | tee -a "$LOG_FILE"
