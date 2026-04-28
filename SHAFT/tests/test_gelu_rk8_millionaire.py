#!/usr/bin/env python3
"""
test GELU RK8 text Millionaire comparison
"""

import os
import sys
import time
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct
    from crypten.config import cfg

    # text CrypTen
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/crypten_gelu_test'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text GELU text rk8
    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 2.8

    # generatetestdata
    torch.manual_seed(42)
    batch_size = 100
    x = torch.randn(batch_size) * 3  # [-3, 3] text

    # computetext GELU
    y_true = torch.nn.functional.gelu(x, approximate="none")

    # textcompute
    x_enc = ct.cryptensor(x)

    # resetcommunicationtext
    ct.reset_communication_stats()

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
        'batch_size': batch_size,
        'time_ms': elapsed * 1000,
        'mean_error': mean_err,
        'max_error': max_err,
        'rounds': stats.get('rounds', 0),
        'bytes': stats.get('bytes', 0)
    }

    result_queue.put(result)
    ct.uninit()

def run_test():
    """run 2PC test"""
    # cleanuptext rendezvous text
    if os.path.exists('/tmp/crypten_gelu_test'):
        os.remove('/tmp/crypten_gelu_test')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(
            target=worker_process,
            args=(rank, 2, result_queue)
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
    print("=" * 60)
    print("GELU RK8 with Millionaire Comparison Test")
    print("=" * 60)

    result = run_test()

    if result:
        print(f"\nResults:")
        print(f"  Batch size: {result['batch_size']}")
        print(f"  Time: {result['time_ms']:.2f} ms")
        print(f"  Mean Error: {result['mean_error']:.6f}")
        print(f"  Max Error: {result['max_error']:.6f}")
        print(f"  Comm Rounds: {result['rounds']}")
        print(f"  Comm Bytes: {result['bytes'] / 1024:.1f} KB")
        print("\nTest PASSED!" if result['max_error'] < 0.1 else "\nTest FAILED!")
    else:
        print("Test FAILED - no result")

    print("=" * 60)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
