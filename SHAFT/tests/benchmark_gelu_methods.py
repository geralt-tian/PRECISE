#!/usr/bin/env python3
"""
GELU textcomparisontest
comparisontext GELU textcommunicationtext,communicationtext,runtextprecision
"""

import os
import sys
import time
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, method, batch_size, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct
    from crypten.config import cfg

    # text CrypTen
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = f'file:///tmp/crypten_gelu_bench_{method}'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text GELU text
    cfg.functions.gelu_method = method
    if method == "rk8":
        cfg.functions.gelu_rk8_tau = 2.8
    elif method == "fourier":
        # text: beta_sin text 8 text,text terms text 8
        cfg.functions.gelu_fs_period = 8
        cfg.functions.gelu_fs_terms = 8

    # generatetestdata
    torch.manual_seed(42)
    x = torch.randn(batch_size) * 3  # [-3, 3] text

    # computetext GELU
    y_true = torch.nn.functional.gelu(x, approximate="none")

    # text
    x_enc = ct.cryptensor(x)

    # resetcommunicationtext
    ct.reset_communication_stats()

    # textrun
    start_time = time.time()
    y_enc = x_enc.gelu()
    elapsed = time.time() - start_time

    # text
    stats = ct.get_communication_stats()
    y_result = y_enc.get_plain_text()

    # computetext
    errors = (y_result - y_true).abs()
    mean_err = errors.mean().item()
    max_err = errors.max().item()

    result = {
        'rank': rank,
        'method': method,
        'batch_size': batch_size,
        'time_ms': elapsed * 1000,
        'mean_error': mean_err,
        'max_error': max_err,
        'rounds': stats.get('rounds', 0),
        'bytes': stats.get('bytes', 0)
    }

    result_queue.put(result)
    ct.uninit()

def run_benchmark(method, batch_size):
    """runtexttest"""
    # cleanup rendezvous text
    rendezvous_file = f'/tmp/crypten_gelu_bench_{method}'
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(
            target=worker_process,
            args=(rank, 2, method, batch_size, result_queue)
        )
        processes.append(p)
        p.start()

    # textcomplete
    for p in processes:
        p.join(timeout=300)

    # textresult
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    # return rank 0 textresult
    for r in results:
        if r['rank'] == 0:
            return r

    return None

def main():
    print("=" * 80)
    print("GELU textcomparisontest - communicationtext,text,text")
    print("=" * 80)

    # testconfiguration
    batch_sizes = [100, 1000, 10000]
    methods = ["rk8", "fourier", "bolt"]  # comparisontext

    print(f"\ntesttext: {methods}")
    print(f"text: {batch_sizes}")
    print()

    all_results = {}

    for batch_size in batch_sizes:
        print(f"\n{'='*80}")
        print(f"Batch Size: {batch_size:,}")
        print("=" * 80)
        print(f"{'Method':>10} | {'Time (ms)':>12} | {'Rounds':>8} | {'Bytes':>12} | {'KB/elem':>10} | {'Mean Err':>10} | {'Max Err':>10}")
        print("-" * 80)

        for method in methods:
            print(f"Testing {method}...", end=" ", flush=True)
            try:
                result = run_benchmark(method, batch_size)
                if result:
                    kb_per_elem = result['bytes'] / 1024 / batch_size
                    print(f"\r{method:>10} | {result['time_ms']:>12.2f} | {result['rounds']:>8} | {result['bytes']:>12,} | {kb_per_elem:>10.4f} | {result['mean_error']:>10.6f} | {result['max_error']:>10.6f}")

                    key = (batch_size, method)
                    all_results[key] = result
                else:
                    print(f"\r{method:>10} | {'FAILED':>12} |")
            except Exception as e:
                print(f"\r{method:>10} | ERROR: {e}")

    # textcomparison
    print("\n")
    print("=" * 80)
    print("textcomparison")
    print("=" * 80)

    if all_results:
        # text batch_size text
        for batch_size in batch_sizes:
            print(f"\n--- Batch Size: {batch_size:,} ---")

            # textmetric
            methods_data = [(m, all_results.get((batch_size, m))) for m in methods]
            methods_data = [(m, r) for m, r in methods_data if r is not None]

            if not methods_data:
                continue

            best_time = min(r['time_ms'] for m, r in methods_data)
            best_rounds = min(r['rounds'] for m, r in methods_data)
            best_bytes = min(r['bytes'] for m, r in methods_data)
            best_error = min(r['max_error'] for m, r in methods_data)

            print(f"{'Method':>10} | {'Time':>12} | {'Rounds':>10} | {'Comm':>14} | {'Max Error':>12}")
            print("-" * 65)

            for method, result in methods_data:
                time_str = f"{result['time_ms']:.2f} ms"
                if result['time_ms'] == best_time:
                    time_str += " ⭐"

                rounds_str = f"{result['rounds']}"
                if result['rounds'] == best_rounds:
                    rounds_str += " ⭐"

                bytes_str = f"{result['bytes']/1024:.1f} KB"
                if result['bytes'] == best_bytes:
                    bytes_str += " ⭐"

                error_str = f"{result['max_error']:.6f}"
                if result['max_error'] == best_error:
                    error_str += " ⭐"

                print(f"{method:>10} | {time_str:>12} | {rounds_str:>10} | {bytes_str:>14} | {error_str:>12}")

    print("\n" + "=" * 80)
    print("testcomplete")
    print("=" * 80)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
