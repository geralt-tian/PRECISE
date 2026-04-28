#!/bin/bash

# Softmax Benchmark testtext - text LOCAL/LAN/WAN

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="./SHAFT/result/softmax_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RESULT_DIR}"

# text Gloo text(seconds),text WAN text
export GLOO_TIMEOUT_SECONDS=1800

echo "resulttext: ${RESULT_DIR}"

setup_local() {
    echo "[LOCAL] text"
    sudo tc qdisc del dev lo root 2>/dev/null || true
}

setup_lan() {
    echo "[LAN] 1000Mbps, 0.4ms text"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    sudo tc qdisc add dev lo root handle 1: htb default 1
    sudo tc class add dev lo parent 1: classid 1:1 htb rate 1000mbit
    sudo tc qdisc add dev lo parent 1:1 netem delay 0.4ms
}

setup_wan() {
    echo "[WAN] 100Mbps, 40ms text"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    sudo tc qdisc add dev lo root handle 1: htb default 1
    sudo tc class add dev lo parent 1: classid 1:1 htb rate 100mbit
    sudo tc qdisc add dev lo parent 1:1 netem delay 40ms
}

reset_network() {
    sudo tc qdisc del dev lo root 2>/dev/null || true
}

run_softmax() {
    local env=$1
    echo ""
    echo "========================================"
    echo "run Softmax Benchmark - ${env}"
    echo "========================================"
    
    cd "${SCRIPT_DIR}"
    python benchmark_softmax_methods.py 2>&1 | tee "${RESULT_DIR}/softmax_${env}.log"
    
    # textresulttext
    if [ -f "./SHAFT/result/softmax_results.txt" ]; then
        cp ./SHAFT/result/softmax_results.txt "${RESULT_DIR}/softmax_results_${env}.txt"
        echo "resulttextsave: ${RESULT_DIR}/softmax_results_${env}.txt"
    fi
}

# runtest
echo "start Softmax Benchmark test..."

# LOCAL
setup_local
run_softmax "LOCAL"

# LAN
setup_lan
run_softmax "LAN"

# WAN
setup_wan
run_softmax "WAN"

# resettext
reset_network

echo ""
echo "========================================"
echo "texttestcomplete!"
echo "resulttext: ${RESULT_DIR}"
echo "========================================"
ls -la "${RESULT_DIR}"
