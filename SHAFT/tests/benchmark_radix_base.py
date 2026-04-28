#!/usr/bin/env python3
"""
Benchmark: text radix_base text Millionaire ReLU texteffect

testconfiguration(text 3DGS Decoder text):
- Batch size: 10144 (Gaussians per round)
- Hidden dim: 256
- text ReLU text: 10144 × 256 = 2,596,864

testparameters:
- radix_base: 4, 5, 6, 7, 8, 9, 10
- bitwidth: 64

textmetric:
- runtext (total time,online time,offlinetext)
- communicationtext (text)
- communicationtext
"""

import os
import sys
import time
import math
import subprocess
import json
from pathlib import Path

# text
sys.path.insert(0, './SHAFT')

def calculate_protocol_params(bitwidth: int, radix_base: int):
    """computeprotocolparameters"""
    num_digits = math.ceil((bitwidth - 1) / radix_base)
    N = 1 << radix_base  # OT text
    and_gates = 2 * num_digits - 2  # AND text AND text
    tree_depth = math.ceil(math.log2(num_digits))  # AND text(communicationtext)

    return {
        'num_digits': num_digits,
        'N': N,
        'and_gates': and_gates,
        'tree_depth': tree_depth
    }

def estimate_communication(batch_size: int, bitwidth: int, radix_base: int):
    """estimatecommunicationtext(text)"""
    params = calculate_protocol_params(bitwidth, radix_base)
    num_digits = params['num_digits']
    N = params['N']

    # OT communicationtext(text):
    # - ALICE -> BOB: N × 2 bits × num_digits (masked messages)
    # - BOB -> ALICE: log2(N) bits × num_digits (delta)
    ot_bits_per_element = (N * 2 * num_digits) + (radix_base * num_digits)

    # AND textcommunicationtext(text):
    # - text: 2 bits × 2 (d, e values)
    # - text: tree_depth
    and_bits_per_element = 4 * params['tree_depth'] * params['and_gates']

    # textcommunicationtext(bit)
    total_bits = batch_size * (ot_bits_per_element + and_bits_per_element)

    # text(text 64-bit packing)
    total_bytes = (total_bits + 63) // 64 * 8

    return total_bytes

def run_single_party_benchmark(batch_size: int, bitwidth: int, radix_base: int, num_runs: int = 5):
    """single-partytexttest(textcomputetext,textcommunication)"""
    import torch
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits
    from crypten.mpc.primitives.millionaire.dealer import Dealer

    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)

    # createtestdata
    shares = torch.randint(0, 2**32, (batch_size,), dtype=torch.long)

    # Warm up
    _ = extract_radix_digits(shares, config)

    # computetexttest
    times = []
    for _ in range(num_runs):
        start = time.time()
        # Radix text
        digits = extract_radix_digits(shares, config)
        # OT textgenerate(text offline)
        num_ot = config.num_digits * batch_size
        _ = Dealer.generate_random_ot(num_ot, config.beta_pow, msg_bits=2)
        times.append(time.time() - start)

    avg_time = sum(times) / len(times) * 1000  # ms

    return {
        'compute_time_ms': avg_time,
        'params': calculate_protocol_params(bitwidth, radix_base)
    }

def create_2pc_benchmark_script():
    """create 2PC texttesttext"""
    script = '''#!/usr/bin/env python3
"""2PC Millionaire ReLU texttest Worker"""

import os
import sys
import time
import json
import argparse

sys.path.insert(0, './SHAFT')

import torch
import crypten as ct
import crypten.communicator as comm
from crypten.config import cfg
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.millionaire import (
    setup_dealer_relu_dynamic,
    get_millionaire_offline_time,
    reset_millionaire_stats,
    millionaire_msb
)

def run_benchmark(batch_size, bitwidth, radix_base, num_runs):
    """runtexttest"""
    rank = comm.get().get_rank()
    device = torch.device('cpu')

    # textprotocol
    reset_millionaire_stats()
    setup_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base)

    # createtestdata
    if rank == 0:
        test_data = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long, device=device)
    else:
        test_data = torch.zeros(batch_size, dtype=torch.long, device=device)

    # createsecret sharing
    x = ArithmeticSharedTensor.from_shares(test_data, precision=0)

    # Warm up
    reset_millionaire_stats()
    _ = millionaire_msb(x, bitwidth=bitwidth, radix_base=radix_base)

    # texttest
    times = []
    offline_times = []

    for run in range(num_runs):
        reset_millionaire_stats()

        # synchronize
        comm.get().barrier()

        start = time.time()
        result = millionaire_msb(x, bitwidth=bitwidth, radix_base=radix_base)
        comm.get().barrier()
        end = time.time()

        total_time = end - start
        offline_time = get_millionaire_offline_time()
        online_time = total_time - offline_time

        times.append(total_time)
        offline_times.append(offline_time)

    # textcommunicationtext
    comm_stats = comm.get().comm_stats if hasattr(comm.get(), 'comm_stats') else {}

    return {
        'total_time_ms': sum(times) / len(times) * 1000,
        'offline_time_ms': sum(offline_times) / len(offline_times) * 1000,
        'online_time_ms': (sum(times) - sum(offline_times)) / len(times) * 1000,
        'comm_bytes': comm_stats.get('bytes', 0) // num_runs if comm_stats else 0,
        'comm_rounds': comm_stats.get('rounds', 0) // num_runs if comm_stats else 0
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--bitwidth', type=int, default=64)
    parser.add_argument('--radix_base', type=int, required=True)
    parser.add_argument('--num_runs', type=int, default=3)
    parser.add_argument('--output', type=str, required=True)
    args = parser.parse_args()

    ct.init()

    result = run_benchmark(
        args.batch_size,
        args.bitwidth,
        args.radix_base,
        args.num_runs
    )

    rank = comm.get().get_rank()
    if rank == 0:
        with open(args.output, 'w') as f:
            json.dump(result, f)

    ct.uninit()

if __name__ == '__main__':
    main()
'''
    return script

def run_2pc_benchmark(batch_size: int, bitwidth: int, radix_base: int, num_runs: int = 3):
    """run 2PC texttest"""
    # createtext
    script_path = '/tmp/benchmark_2pc_worker.py'
    with open(script_path, 'w') as f:
        f.write(create_2pc_benchmark_script())

    output_file = f'/tmp/benchmark_result_{radix_base}.json'

    # run 2PC
    cmd = [
        'python3', '-m', 'crypten.scripts.launcher',
        '--world_size', '2',
        script_path,
        '--batch_size', str(batch_size),
        '--bitwidth', str(bitwidth),
        '--radix_base', str(radix_base),
        '--num_runs', str(num_runs),
        '--output', output_file
    ]

    env = os.environ.copy()
    env['PYTHONPATH'] = './SHAFT:' + env.get('PYTHONPATH', '')

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            cwd='./SHAFT'
        )

        if result.returncode != 0:
            print(f"Error running benchmark (radix_base={radix_base}):")
            print(result.stderr)
            return None

        # textresult
        if os.path.exists(output_file):
            with open(output_file, 'r') as f:
                return json.load(f)
        else:
            print(f"Output file not found: {output_file}")
            return None

    except subprocess.TimeoutExpired:
        print(f"Benchmark timed out (radix_base={radix_base})")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    print("=" * 70)
    print("Millionaire ReLU Benchmark: Different radix_base Values")
    print("=" * 70)

    # testconfiguration
    # 3DGS Decoder text ReLU text: 10144 × 256 = 2,596,864
    batch_size = 2596864
    bitwidth = 64
    radix_bases = [1, 2, 3, 4, 5, 6, 7, 8]

    print(f"\nTest Configuration:")
    print(f"  Batch size: {batch_size:,}")
    print(f"  Bitwidth: {bitwidth}")
    print(f"  Radix bases to test: {radix_bases}")
    print()

    # textparametersanalysis
    print("=" * 70)
    print("Theoretical Protocol Parameters")
    print("=" * 70)
    print(f"{'radix_base':>10} {'num_digits':>12} {'N (OT msgs)':>12} {'AND gates':>12} {'tree_depth':>12}")
    print("-" * 70)

    for rb in radix_bases:
        params = calculate_protocol_params(bitwidth, rb)
        print(f"{rb:>10} {params['num_digits']:>12} {params['N']:>12} {params['and_gates']:>12} {params['tree_depth']:>12}")
    print()

    # communicationtextestimate
    print("=" * 70)
    print(f"Estimated Communication (batch_size={batch_size:,})")
    print("=" * 70)
    print(f"{'radix_base':>10} {'Comm (MB)':>15} {'Comm/element':>15}")
    print("-" * 70)

    for rb in radix_bases:
        comm_bytes = estimate_communication(batch_size, bitwidth, rb)
        comm_mb = comm_bytes / (1024 * 1024)
        comm_per_element = comm_bytes / batch_size
        print(f"{rb:>10} {comm_mb:>15.2f} {comm_per_element:>15.1f} bytes")
    print()

    # single-partycomputetexttest
    print("=" * 70)
    print("Single-Party Computation Time (no communication)")
    print("=" * 70)
    print(f"{'radix_base':>10} {'Compute (ms)':>15} {'Per element (us)':>18}")
    print("-" * 70)

    for rb in radix_bases:
        result = run_single_party_benchmark(batch_size, bitwidth, rb)
        compute_ms = result['compute_time_ms']
        per_element = compute_ms / batch_size * 1000  # microseconds
        print(f"{rb:>10} {compute_ms:>15.2f} {per_element:>18.4f}")
    print()

    # 2PC test(text)
    print("=" * 70)
    print("2PC Benchmark (with communication)")
    print("=" * 70)
    print("Note: This requires 2PC environment. Running if available...")
    print()

    # textrun 2PC
    try:
        import crypten
        # text 2PC test
        test_batch = 100
        print(f"Testing 2PC with small batch (n={test_batch})...")

        results_2pc = {}
        for rb in radix_bases:
            print(f"  Testing radix_base={rb}...", end=" ", flush=True)
            result = run_2pc_benchmark(test_batch, bitwidth, rb, num_runs=2)
            if result:
                results_2pc[rb] = result
                print(f"OK (total={result['total_time_ms']:.1f}ms)")
            else:
                print("FAILED")

        if results_2pc:
            print()
            print(f"{'radix_base':>10} {'Total (ms)':>12} {'Online (ms)':>12} {'Offline (ms)':>13}")
            print("-" * 70)
            for rb, result in results_2pc.items():
                print(f"{rb:>10} {result['total_time_ms']:>12.2f} {result['online_time_ms']:>12.2f} {result['offline_time_ms']:>13.2f}")

    except Exception as e:
        print(f"2PC test skipped: {e}")

    print()
    print("=" * 70)
    print("Benchmark Complete")
    print("=" * 70)

if __name__ == '__main__':
    main()
