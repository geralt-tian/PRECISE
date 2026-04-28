#!/usr/bin/env python3
"""
2PC Benchmark: text multiprocessing text 2PC test
"""

import os
import sys
import time
import math
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, batch_size, bitwidth, radix_base, num_runs, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire import (
        setup_dealer_relu_dynamic,
        get_millionaire_offline_time,
        reset_millionaire_stats,
        millionaire_msb
    )

    # text CrypTen
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/crypten_rendezvous'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    device = torch.device('cpu')

    # textprotocol(textreset)
    setup_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base)
    reset_millionaire_stats()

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

    # resetcommunicationtext
    if hasattr(comm.get(), 'reset_communication_stats'):
        comm.get().reset_communication_stats()

    # texttest
    times = []
    offline_times = []

    for run in range(num_runs):
        reset_millionaire_stats()
        comm.get().barrier()

        start = time.time()
        result = millionaire_msb(x, bitwidth=bitwidth, radix_base=radix_base)
        comm.get().barrier()
        end = time.time()

        total_time = end - start
        offline_time = get_millionaire_offline_time()

        times.append(total_time)
        offline_times.append(offline_time)

    # textcommunicationtext
    comm_bytes = 0
    comm_rounds = 0
    if hasattr(comm.get(), 'comm_bytes'):
        comm_bytes = comm.get().comm_bytes
    if hasattr(comm.get(), 'comm_rounds'):
        comm_rounds = comm.get().comm_rounds

    result_data = {
        'rank': rank,
        'radix_base': radix_base,
        'total_time_ms': sum(times) / len(times) * 1000,
        'offline_time_ms': sum(offline_times) / len(offline_times) * 1000,
        'online_time_ms': (sum(times) - sum(offline_times)) / len(times) * 1000,
        'comm_bytes': comm_bytes // num_runs,
        'comm_rounds': comm_rounds // num_runs
    }

    result_queue.put(result_data)
    ct.uninit()

def run_2pc_benchmark(batch_size, bitwidth, radix_base, num_runs=3):
    """run 2PC texttest"""
    # cleanuptext rendezvous text
    import os
    if os.path.exists('/tmp/crypten_rendezvous'):
        os.remove('/tmp/crypten_rendezvous')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(
            target=worker_process,
            args=(rank, 2, batch_size, bitwidth, radix_base, num_runs, result_queue)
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
    print("2PC Millionaire ReLU Benchmark - 3DGS Full Scale")
    print("=" * 70)

    # 3DGS Decoder text ReLU text: 10144 × 256 = 2,596,864
    batch_size = 2596864
    bitwidth = 64
    radix_bases = [1, 2, 3, 4, 5, 6, 7, 8]
    num_runs = 1  # texttesttext

    print(f"\nTest Configuration:")
    print(f"  Batch size: {batch_size:,}")
    print(f"  Bitwidth: {bitwidth}")
    print(f"  Num runs: {num_runs}")
    print()

    results = {}

    for rb in radix_bases:
        print(f"Testing radix_base={rb}...", end=" ", flush=True)
        try:
            result = run_2pc_benchmark(batch_size, bitwidth, rb, num_runs)
            if result:
                results[rb] = result
                print(f"OK (total={result['total_time_ms']:.1f}ms, online={result['online_time_ms']:.1f}ms)")
            else:
                print("FAILED (no result)")
        except Exception as e:
            print(f"ERROR: {e}")

    print()
    if results:
        print("=" * 70)
        print("Results Summary")
        print("=" * 70)
        print(f"{'radix_base':>10} {'Total (ms)':>12} {'Online (ms)':>12} {'Offline (ms)':>13} {'Per elem (us)':>14}")
        print("-" * 70)
        for rb in sorted(results.keys()):
            r = results[rb]
            per_elem = r['total_time_ms'] / batch_size * 1000  # microseconds
            print(f"{rb:>10} {r['total_time_ms']:>12.2f} {r['online_time_ms']:>12.2f} {r['offline_time_ms']:>13.2f} {per_elem:>14.2f}")

    print()
    print("=" * 70)
    print("Benchmark Complete")
    print("=" * 70)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
