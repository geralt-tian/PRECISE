#!/usr/bin/env python3
"""
text ReLU vs Millionaire ReLU comparisontext (text CPU)

comparison:
1. text ReLU - CrypTen text
2. Millionaire ReLU - text

textmetric:
- total time
- communicationtext (bytes)
"""

import torch
import time
import sys
import os

# text CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''

sys.path.insert(0, './SHAFT')

# textparameters
N_ELEMENTS = 10000
N_TRIALS = 5


def benchmark_worker():
    """texttest worker function (textfunctiontext pickle)"""
    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    rank = comm.get().get_rank()

    print(f"\n[Party {rank}] starttest...")
    print(f"[Party {rank}] testtext: {N_ELEMENTS} text, {N_TRIALS} text")

    results = []

    # ============ test 1: text ReLU ============
    print(f"\n[Party {rank}] " + "=" * 50)
    print(f"[Party {rank}] test: text ReLU (CPU)")
    print(f"[Party {rank}] " + "=" * 50)

    cfg.functions.relu_method = "original"

    x = torch.randn(N_ELEMENTS)
    x_enc = crypten.cryptensor(x)

    # warmup
    for _ in range(2):
        _ = x_enc.relu()

    # resetcommunicationtext
    comm.get().reset_communication_stats()

    times = []
    for trial in range(N_TRIALS):
        start = time.perf_counter()
        y = x_enc.relu()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        if rank == 0:
            print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms")

    stats_orig = comm.get().get_communication_stats()

    results.append({
        'name': 'text ReLU',
        'mean_ms': sum(times) / len(times) * 1000,
        'min_ms': min(times) * 1000,
        'max_ms': max(times) * 1000,
        'total_bytes': stats_orig.get('bytes', 0),
        'comm_rounds': stats_orig.get('rounds', 0),
    })

    # ============ test 2: Millionaire ReLU ============
    print(f"\n[Party {rank}] " + "=" * 50)
    print(f"[Party {rank}] test: Millionaire ReLU (CPU)")
    print(f"[Party {rank}] " + "=" * 50)

    from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic, reset_millionaire_stats

    cfg.functions.relu_method = "millionaire"
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    x = torch.randn(N_ELEMENTS)
    x_enc = crypten.cryptensor(x)

    # warmup
    for _ in range(2):
        reset_millionaire_stats()
        _ = x_enc.relu()

    # resetcommunicationtext
    comm.get().reset_communication_stats()
    reset_millionaire_stats()

    times = []
    for trial in range(N_TRIALS):
        start = time.perf_counter()
        y = x_enc.relu()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        if rank == 0:
            print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms")

    stats_mill = comm.get().get_communication_stats()

    results.append({
        'name': 'Millionaire ReLU',
        'mean_ms': sum(times) / len(times) * 1000,
        'min_ms': min(times) * 1000,
        'max_ms': max(times) * 1000,
        'total_bytes': stats_mill.get('bytes', 0),
        'comm_rounds': stats_mill.get('rounds', 0),
    })

    # ============ text ============
    if rank == 0:
        print("\n" + "=" * 80)
        print("textcomparisontext (text CPU)")
        print("=" * 80)
        print(f"testtext: {N_ELEMENTS} text, {N_TRIALS} text\n")

        # text
        print(f"{'text':<20} {'text(ms)':<14} {'text(ms)':<12} {'text(ms)':<12} {'communicationtext(KB)':<14} {'communicationtext':<10}")
        print("-" * 82)

        for r in results:
            bytes_kb = r['total_bytes'] / 1024 if r['total_bytes'] else 0
            print(f"{r['name']:<20} {r['mean_ms']:<14.3f} {r['min_ms']:<12.3f} {r['max_ms']:<12.3f} {bytes_kb:<14.2f} {r['comm_rounds']:<10}")

        # computecomparison
        orig = results[0]
        mill = results[1]

        print("\n" + "-" * 80)
        print("comparisonanalysis:")

        time_ratio = mill['mean_ms'] / orig['mean_ms'] if orig['mean_ms'] > 0 else 0
        print(f"  text: Millionaire / text = {time_ratio:.2f}x")

        if orig['total_bytes'] > 0 and mill['total_bytes'] > 0:
            comm_ratio = mill['total_bytes'] / orig['total_bytes']
            print(f"  communicationtext: Millionaire / text = {comm_ratio:.2f}x")
        else:
            print(f"  communicationtext: text={orig['total_bytes']/1024:.2f}KB, Millionaire={mill['total_bytes']/1024:.2f}KB")

        if time_ratio < 1:
            print(f"\n  text: Millionaire ReLU text {1/time_ratio:.2f}x")
        else:
            print(f"\n  text: text ReLU text {time_ratio:.2f}x")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='text ReLU vs Millionaire ReLU comparisontext')
    parser.add_argument('--n-elements', type=int, default=10000, help='testtext')
    parser.add_argument('--n-trials', type=int, default=5, help='testtext')

    args = parser.parse_args()

    # textparameters
    global N_ELEMENTS, N_TRIALS
    N_ELEMENTS = args.n_elements
    N_TRIALS = args.n_trials

    print("=" * 80)
    print("text ReLU vs Millionaire ReLU comparisontext (text CPU)")
    print("=" * 80)

    import crypten.mpc as mpc

    # textfunction
    decorated_worker = mpc.run_multiprocess(world_size=2)(benchmark_worker)
    decorated_worker()


if __name__ == "__main__":
    main()
