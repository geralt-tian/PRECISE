#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$ROOT_DIR/PRECISE/Test/results/operator_overhead_${TIMESTAMP}}"
REPEATS="${REPEATS:-3}"
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT/relu" "$RESULT_ROOT/gelu" "$RESULT_ROOT/sigmoid" "$RESULT_ROOT/tanh" "$RESULT_ROOT/softmax"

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

cd "$ROOT_DIR"
echo "=== 1. ReLU overhead (Table II) ==="
python3 -u "$ROOT_DIR/SHAFT/experiment/benchmark_compare_functions.py" 2>&1 | tee "$RESULT_ROOT/relu/run.log"
if [[ -f "$ROOT_DIR/SHAFT/result/compare_benchmark_results.txt" ]]; then
  cp "$ROOT_DIR/SHAFT/result/compare_benchmark_results.txt" "$RESULT_ROOT/relu/compare_benchmark_results.txt"
fi

echo "=== 2. Complete GELU degree-16 overhead vs BOLT+ and SHAFT (Table III) ==="
RESULT_ROOT="$RESULT_ROOT/gelu" REPEATS="$REPEATS" bash "$ROOT_DIR/PRECISE/Test/code_degree_eval/run_gelu_degree_protocols.sh"

echo "=== 3. Complete Sigmoid & Tanh degree-17 and Softmax RK2 overhead (Tables III & V) ==="
for NETWORK in LAN WAN; do
  if [[ "$NETWORK" == "LAN" ]]; then
    setup_lan
  else
    setup_wan
  fi

  python3 -u "$ROOT_DIR/PRECISE/Test/code_degree16_kernel/benchmark_act17.py" \
    --op sigmoid \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --output-dir "$RESULT_ROOT/sigmoid/$NETWORK" \
    2>&1 | tee "$RESULT_ROOT/sigmoid/run_${NETWORK}.log"

  python3 -u "$ROOT_DIR/PRECISE/Test/code_degree16_kernel/benchmark_act17.py" \
    --op tanh \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --output-dir "$RESULT_ROOT/tanh/$NETWORK" \
    2>&1 | tee "$RESULT_ROOT/tanh/run_${NETWORK}.log"

  python3 -u "$ROOT_DIR/PRECISE/Test/code/benchmark_softmax_compare_bitwidth.py" \
    --network "$NETWORK" \
    --repeats "$REPEATS" \
    --methods reciprocal,ode,rk2_64 \
    --output-dir "$RESULT_ROOT/softmax/$NETWORK" \
    2>&1 | tee "$RESULT_ROOT/softmax/run_${NETWORK}.log"
done

echo "Operator overhead outputs written to: $RESULT_ROOT"
