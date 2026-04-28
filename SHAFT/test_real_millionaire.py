#!/usr/bin/env python3

"""
text Millionaire MSB functiontextanalysis
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def analyze_real_millionaire(rank, world_size, result_queue, height, width, use_cuda):
    """analysistext millionaire_msb functiontext"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_real_mill_{batch_size}_{use_cuda}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(31900 + (1 if use_cuda else 0))

    import crypten
    import crypten.communicator as comm
    from crypten import cfg

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb
    from crypten.mpc.primitives import ArithmeticSharedTensor

    # text OT protocol
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=use_cuda)
    ot = get_ot_protocol()

    if rank == 0:
        mode = "CUDA" if use_cuda else "CPU"
        print(f"\n{'='*70}")
        print(f"text Millionaire MSB analysis ({mode}) - {height}×{width} = {batch_size:,}")
        print(f"{'='*70}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    # synchronize
    comm.get().barrier()

    # textdata(text GPU text CUDA)
    device = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'
    x_share = torch.randint(-2**30, 2**30, (batch_size,), dtype=torch.long, device=device)
    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)

    # warmup
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()

    warmup_share = torch.randint(-2**30, 2**30, (1000,), dtype=torch.long, device=device)
    warmup_x = ArithmeticSharedTensor.from_shares(warmup_share, precision=0)
    _ = millionaire_msb(warmup_x, bitwidth=64, radix_base=4)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    if rank == 0:
        print(f"\nstarttest...")

    # resettext
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    if hasattr(ot, 'offline_time'):
        ot.offline_time = 0
        ot.compute_time = 0
        ot.transfer_time = 0

    # run millionaire_msb
    comm.get().barrier()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    result = millionaire_msb(x, bitwidth=64, radix_base=4)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = (time.perf_counter() - start) * 1000

    if rank == 0:
        print(f"\ntotal time: {total_time:.2f} ms")

        if hasattr(ot, 'offline_time'):
            print(f"\nOT protocoltext:")
            print(f"  random generation: {ot.offline_time * 1000:.2f} ms")
            print(f"  GPU compute:   {ot.compute_time * 1000:.2f} ms")
            print(f"  transfer time:   {ot.transfer_time * 1000:.2f} ms")

    result_queue.put((rank, {
        'total_time': total_time,
        'use_cuda': use_cuda
    }))


def run_comparison(height, width):
    """comparison CPU text CUDA"""
    batch_size = height * width

    print("=" * 70)
    print("text Millionaire MSB functioncomparisontest")
    print("=" * 70)

    results = {}

    for use_cuda in [False, True]:
        mode = "CUDA" if use_cuda else "CPU"

        # cleanup
        path = f"/tmp/crypten_real_mill_{batch_size}_{use_cuda}"
        if os.path.exists(path):
            os.remove(path)

        result_queue = mp.Queue()
        processes = []

        for rank in range(2):
            p = Process(target=analyze_real_millionaire,
                       args=(rank, 2, result_queue, height, width, use_cuda))
            processes.append(p)
            p.start()

        for p in processes:
            p.join(timeout=600)

        while not result_queue.empty():
            rank, data = result_queue.get()
            if rank == 0:
                results[mode] = data

    # comparison
    if 'CPU' in results and 'CUDA' in results:
        cpu_time = results['CPU']['total_time']
        cuda_time = results['CUDA']['total_time']

        print(f"\n{'='*70}")
        print("comparisonresult")
        print(f"{'='*70}")
        print(f"  CPU:  {cpu_time:.2f} ms")
        print(f"  CUDA: {cuda_time:.2f} ms")
        print(f"  speedup: {cpu_time/cuda_time:.2f}x")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    run_comparison(10044, 200)
