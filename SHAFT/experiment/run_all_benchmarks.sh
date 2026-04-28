#!/bin/bash

# ============================================================================
# text Benchmark testtext
# test Compare, GELU, Softmax texttest + 3DGS text
# text LOCAL(text), LAN, WAN text
# ============================================================================

set -e

# textoutput
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# text
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# resulttext
RESULT_DIR="./SHAFT/result/benchmark_${TIMESTAMP}"
mkdir -p "${RESULT_DIR}"

# text
LOG_FILE="${RESULT_DIR}/benchmark_log.txt"

# text
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1" | tee -a "${LOG_FILE}"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1" | tee -a "${LOG_FILE}"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1" | tee -a "${LOG_FILE}"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1" | tee -a "${LOG_FILE}"
}

print_header() {
    echo "" | tee -a "${LOG_FILE}"
    echo "============================================================================" | tee -a "${LOG_FILE}"
    echo -e "${GREEN}$1${NC}" | tee -a "${LOG_FILE}"
    echo "============================================================================" | tee -a "${LOG_FILE}"
    echo "" | tee -a "${LOG_FILE}"
}

# text
usage() {
    echo "text: $0 [text]"
    echo ""
    echo "text:"
    echo "  --local          texttest(textverifytext)"
    echo "  --lan            text LAN texttest"
    echo "  --wan            text WAN texttest"
    echo "  --all            texttest(LOCAL + LAN + WAN)"
    echo "  --benchmark-only textruntexttest(textrun 3DGS text)"
    echo "  --3dgs-only      textrun 3DGS text(textruntexttest)"
    echo "  --quick          texttesttext(textruntext 3DGS text)"
    echo "  -h, --help       text"
    echo ""
    echo "text: --local(verifytextcorrect)"
    exit 0
}

# text
setup_local() {
    print_info "configuration LOCAL text(text)"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    print_success "LOCAL textconfigurationcomplete(text)"
}

setup_lan() {
    print_info "configuration LAN text (1000Mbps, 0.4ms delay)"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    sudo tc qdisc add dev lo root handle 1: htb default 1
    sudo tc class add dev lo parent 1: classid 1:1 htb rate 1000mbit
    sudo tc qdisc add dev lo parent 1:1 netem delay 0.4ms
    print_success "LAN textconfigurationcomplete"
}

setup_wan() {
    print_info "configuration WAN text (100Mbps, 40ms delay)"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    sudo tc qdisc add dev lo root handle 1: htb default 1
    sudo tc class add dev lo parent 1: classid 1:1 htb rate 100mbit
    sudo tc qdisc add dev lo parent 1:1 netem delay 40ms
    print_success "WAN textconfigurationcomplete"
}

reset_network() {
    print_info "resettext"
    sudo tc qdisc del dev lo root 2>/dev/null || true
    print_success "textreset"
}

prepare_workdir() {
    cd ./ReplaceAvatar
}

# ============================================================================
# Benchmark function
# ============================================================================

run_compare_benchmark() {
    local network=$1
    local output_file="${RESULT_DIR}/compare_benchmark_${network}.txt"

    print_info "[${network}] run Compare Benchmark"

    cd ./SHAFT

    python -u experiment/benchmark_compare_functions.py 2>&1 | tee "${output_file}"

    # textgeneratetextresulttext
    if [ -f "./SHAFT/result/compare_benchmark_results.txt" ]; then
        cp "./SHAFT/result/compare_benchmark_results.txt" "${RESULT_DIR}/compare_results_${network}.txt"
        print_success "[${network}] Compare result: ${RESULT_DIR}/compare_results_${network}.txt"
    fi
}

run_gelu_benchmark() {
    local network=$1
    local output_file="${RESULT_DIR}/gelu_benchmark_${network}.txt"

    print_info "[${network}] run GELU Benchmark"

    cd ./SHAFT

    python -u experiment/benchmark_gelu_methods.py 2>&1 | tee "${output_file}"

    # textgeneratetextresulttext
    if [ -f "./SHAFT/result/gelu_benchmark_results.txt" ]; then
        cp "./SHAFT/result/gelu_benchmark_results.txt" "${RESULT_DIR}/gelu_results_${network}.txt"
        print_success "[${network}] GELU result: ${RESULT_DIR}/gelu_results_${network}.txt"
    fi
}

run_softmax_benchmark() {
    local network=$1
    local output_file="${RESULT_DIR}/softmax_benchmark_${network}.txt"

    print_info "[${network}] run Softmax Benchmark"

    cd ./SHAFT

    python -u experiment/benchmark_softmax_methods.py 2>&1 | tee "${output_file}"

    # textgeneratetextresulttext
    if [ -f "./SHAFT/result/softmax_benchmark_results.txt" ]; then
        cp "./SHAFT/result/softmax_benchmark_results.txt" "${RESULT_DIR}/softmax_results_${network}.txt"
        print_success "[${network}] Softmax result: ${RESULT_DIR}/softmax_results_${network}.txt"
    fi
}

# ============================================================================
# 3DGS textfunction
# ============================================================================

run_3dgs_ours() {
    local network=$1
    local output_dir="${RESULT_DIR}/3dgs_ours_${network}"
    local log_file="${RESULT_DIR}/3dgs_ours_${network}.txt"

    print_info "[${network}] 3DGS text - Ours (RK2+RK8+Millionaire+CUDA)"
    print_info "  configuration: softmax=rk2, gelu=rk8, relu=millionaire, cuda=true"

    cd ./ReplaceAvatar

    python -u test_full_encrypted_with_decoder.py \
        --image ./FastAvatar/docs/assets/images/input1.png \
        --softmax_method rk2 \
        --softmax_rk2_iter 8 \
        --gelu_method rk8 \
        --relu_method millionaire \
        --use_cuda \
        --output_dir "${output_dir}" 2>&1 | tee "${log_file}"

    # textgeneratetext
    print_info "[${network}] text Ours outputtext:"
    if [ -d "${output_dir}" ]; then
        ls -la "${output_dir}" | tee -a "${LOG_FILE}"
        find "${output_dir}" -name "*.ply" -exec echo "  PLYtext: {}" \; | tee -a "${LOG_FILE}"
    fi
}

run_3dgs_shaft() {
    local network=$1
    local output_dir="${RESULT_DIR}/3dgs_shaft_${network}"
    local log_file="${RESULT_DIR}/3dgs_shaft_${network}.txt"

    print_info "[${network}] 3DGS text - SHAFT (Original+Fourier+ODE)"
    print_info "  configuration: softmax=ode, gelu=fourier, relu=original"

    cd ./ReplaceAvatar

    python -u test_full_encrypted_with_decoder.py \
        --image ./FastAvatar/docs/assets/images/input1.png \
        --relu_method original \
        --gelu_method fourier \
        --softmax_method ode \
        --output_dir "${output_dir}" 2>&1 | tee "${log_file}"

    # textgeneratetext
    print_info "[${network}] text SHAFT outputtext:"
    if [ -d "${output_dir}" ]; then
        ls -la "${output_dir}" | tee -a "${LOG_FILE}"
        find "${output_dir}" -name "*.ply" -exec echo "  PLYtext: {}" \; | tee -a "${LOG_FILE}"
    fi
}

run_3dgs_crypten_bolt() {
    local network=$1
    local output_dir="${RESULT_DIR}/3dgs_crypten_bolt_${network}"
    local log_file="${RESULT_DIR}/3dgs_crypten_bolt_${network}.txt"

    print_info "[${network}] 3DGS text - CrypTen+BOLT (Original+BOLT+Reciprocal)"
    print_info "  configuration: softmax=reciprocal, gelu=bolt, relu=original"

    cd ./ReplaceAvatar

    python -u test_full_encrypted_with_decoder.py \
        --image ./FastAvatar/docs/assets/images/input1.png \
        --relu_method original \
        --gelu_method bolt \
        --softmax_method reciprocal \
        --output_dir "${output_dir}" 2>&1 | tee "${log_file}"

    # textgeneratetext
    print_info "[${network}] text CrypTen+BOLT outputtext:"
    if [ -d "${output_dir}" ]; then
        ls -la "${output_dir}" | tee -a "${LOG_FILE}"
        find "${output_dir}" -name "*.ply" -exec echo "  PLYtext: {}" \; | tee -a "${LOG_FILE}"
    fi
}

# ============================================================================
# testtextfunction
# ============================================================================

run_benchmarks() {
    local network=$1
    print_header "[${network}] texttest"
    run_compare_benchmark "${network}"
    run_gelu_benchmark "${network}"
    run_softmax_benchmark "${network}"
}

run_3dgs_all() {
    local network=$1
    print_header "[${network}] 3DGS texttest"
    run_3dgs_ours "${network}"
    run_3dgs_shaft "${network}"
    run_3dgs_crypten_bolt "${network}"
}

run_full_test() {
    local network=$1
    local setup_func=$2

    print_header "${network} texttest"
    ${setup_func}

    if [ "${RUN_BENCHMARK}" = "true" ]; then
        run_benchmarks "${network}"
    fi

    if [ "${RUN_3DGS}" = "true" ]; then
        run_3dgs_all "${network}"
    fi
}

print_summary() {
    print_header "testcompletetext"

    echo "resulttext: ${RESULT_DIR}" | tee -a "${LOG_FILE}"
    echo "" | tee -a "${LOG_FILE}"
    echo "generatetext:" | tee -a "${LOG_FILE}"
    ls -la "${RESULT_DIR}" | tee -a "${LOG_FILE}"

    echo "" | tee -a "${LOG_FILE}"
    echo "resulttext (.txt):" | tee -a "${LOG_FILE}"
    find "${RESULT_DIR}" -name "*.txt" -type f | sort | tee -a "${LOG_FILE}"

    echo "" | tee -a "${LOG_FILE}"
    echo "3DGS outputtext:" | tee -a "${LOG_FILE}"
    find "${RESULT_DIR}" -type d -name "3dgs_*" | sort | tee -a "${LOG_FILE}"

    echo "" | tee -a "${LOG_FILE}"
    echo "PLY text:" | tee -a "${LOG_FILE}"
    find "${RESULT_DIR}" -name "*.ply" 2>/dev/null | sort | tee -a "${LOG_FILE}"

    print_success "texttestcomplete!"
}

# ============================================================================
# text
# ============================================================================

# textparameters
RUN_LOCAL=false
RUN_LAN=false
RUN_WAN=false
RUN_BENCHMARK=true
RUN_3DGS=true
QUICK_MODE=false

# textparameters
if [ $# -eq 0 ]; then
    # textrun LOCAL test
    RUN_LOCAL=true
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --local)
            RUN_LOCAL=true
            ;;
        --lan)
            RUN_LAN=true
            ;;
        --wan)
            RUN_WAN=true
            ;;
        --all)
            RUN_LOCAL=true
            RUN_LAN=true
            RUN_WAN=true
            ;;
        --benchmark-only)
            RUN_BENCHMARK=true
            RUN_3DGS=false
            ;;
        --3dgs-only)
            RUN_BENCHMARK=false
            RUN_3DGS=true
            ;;
        --quick)
            QUICK_MODE=true
            RUN_LOCAL=true
            RUN_BENCHMARK=false
            RUN_3DGS=true
            ;;
        -h|--help)
            usage
            ;;
        *)
            print_error "text: $1"
            usage
            ;;
    esac
    shift
done

main() {
    print_header "start Benchmark test - ${TIMESTAMP}"

    print_info "resulttext: ${RESULT_DIR}"
    print_info "text: ${LOG_FILE}"
    print_info "testconfiguration:"
    print_info "  - LOCAL: ${RUN_LOCAL}"
    print_info "  - LAN: ${RUN_LAN}"
    print_info "  - WAN: ${RUN_WAN}"
    print_info "  - texttest: ${RUN_BENCHMARK}"
    print_info "  - 3DGStext: ${RUN_3DGS}"
    print_info "  - text: ${QUICK_MODE}"

    # text
    prepare_workdir

    # LOCAL test
    if [ "${RUN_LOCAL}" = "true" ]; then
        print_header "LOCAL texttest(text)"
        setup_local

        if [ "${RUN_BENCHMARK}" = "true" ]; then
            run_benchmarks "LOCAL"
        fi

        if [ "${RUN_3DGS}" = "true" ]; then
            if [ "${QUICK_MODE}" = "true" ]; then
                print_header "[LOCAL] text 3DGS test - textrun Ours"
                run_3dgs_ours "LOCAL"
            else
                run_3dgs_all "LOCAL"
            fi
        fi
    fi

    # LAN test
    if [ "${RUN_LAN}" = "true" ]; then
        run_full_test "LAN" setup_lan
    fi

    # WAN test
    if [ "${RUN_WAN}" = "true" ]; then
        run_full_test "WAN" setup_wan
    fi

    # resettext
    reset_network

    # text
    print_summary
}

# runtext
main
