#!/usr/bin/env python3
"""test Softmax RK2 text Millionaire comparison"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, batch_size, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct
    from crypten.config import cfg

    # Initialize CrypTen
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/crypten_softmax_rk2_test'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text softmax text rk2
    cfg.functions.softmax_method = "rk2"
    cfg.functions.softmax_ode_clip = True
    cfg.functions.softmax_ode_ub = 12
    cfg.functions.softmax_ode_lb = -4

    # generatetestdata
    torch.manual_seed(42)
    x = torch.randn(batch_size, 10) * 5  # 10 text

    # computetext softmax
    y_true = torch.softmax(x, dim=-1)

    # text
    x_enc = ct.cryptensor(x)

    # resetcommunicationtext
    ct.reset_communication_stats()

    # run softmax
    import time
    start_time = time.time()
    y_enc = x_enc.softmax(dim=-1)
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
        'batch_size': batch_size,
        'time_ms': elapsed * 1000,
        'mean_error': mean_err,
        'max_error': max_err,
        'rounds': stats.get('rounds', 0),
        'bytes': stats.get('bytes', 0)
    }

    result_queue.put(result)
    ct.uninit()

def run_test(batch_size):
    """runtexttest"""
    # cleanup rendezvous text
    rendezvous_file = '/tmp/crypten_softmax_rk2_test'
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(
            target=worker_process,
            args=(rank, 2, batch_size, result_queue)
        )
        processes.append(p)
        p.start()

    # textcomplete
    for p in processes:
        p.join(timeout=120)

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
    print("=" * 70)
    print("Softmax RK2 with Millionaire ReLU Test")
    print("=" * 70)

    batch_sizes = [10, 100, 1000]

    print(f"\n{'Batch':>8} | {'Time (ms)':>12} | {'Rounds':>8} | {'Bytes':>12} | {'Mean Err':>10} | {'Max Err':>10}")
    print("-" * 70)

    for batch_size in batch_sizes:
        print(f"Testing batch={batch_size}...", end=" ", flush=True)
        try:
            result = run_test(batch_size)
            if result:
                kb = result['bytes'] / 1024
                print(f"\r{batch_size:>8} | {result['time_ms']:>12.2f} | {result['rounds']:>8} | {result['bytes']:>12,} | {result['mean_error']:>10.6f} | {result['max_error']:>10.6f}")
            else:
                print(f"\r{batch_size:>8} | {'FAILED':>12} |")
        except Exception as e:
            print(f"\r{batch_size:>8} | ERROR: {e}")

    print("=" * 70)
    print("Test completed")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
