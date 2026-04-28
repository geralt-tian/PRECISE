#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
CODE_DIR="$TEST_DIR/code"
RESULT_ROOT="${RESULT_ROOT:-}"
REPEATS="${REPEATS:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/compare32_proof_aligned_${TIMESTAMP}"
  if [[ -e "$RESULT_ROOT" ]]; then
    echo "Result root already exists: $RESULT_ROOT" >&2
    exit 1
  fi
fi

OPERATOR_ROOT="$RESULT_ROOT/operator"
if [[ -e "$OPERATOR_ROOT" ]]; then
  echo "Operator result directory already exists: $OPERATOR_ROOT" >&2
  exit 1
fi

mkdir -p "$OPERATOR_ROOT/gelu" "$OPERATOR_ROOT/softmax" "$OPERATOR_ROOT/summary"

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

trap reset_network EXIT

for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
  else
    setup_wan
  fi

  echo "=== Operator benchmark: $NETWORK ==="
  python -u "$CODE_DIR/benchmark_gelu_compare_bitwidth.py" \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --output-dir "$OPERATOR_ROOT/gelu/$NETWORK"

  python -u "$CODE_DIR/benchmark_softmax_compare_bitwidth.py" \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --output-dir "$OPERATOR_ROOT/softmax/$NETWORK"
done

python -u "$CODE_DIR/summarize_operator_compare32.py" \
  --operator-root "$OPERATOR_ROOT" \
  --summary-dir "$OPERATOR_ROOT/summary"

echo "Operator compare32 results written to: $OPERATOR_ROOT"
