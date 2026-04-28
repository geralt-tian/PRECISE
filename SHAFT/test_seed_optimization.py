#!/usr/bin/env python3

"""
textoptimizationtexttest

comparisonoptimizationtextrandom generationtext:
1. optimizationtext:text _generate_ot_material_dynamic textcreate Generator
2. optimizationtext:text Generator,text

text Python multiprocessing texttwo-partytest.
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party_optimized(rank, world_size, result_queue, batch_size, num_iterations):
    """runoptimizationtexttest(text)"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_opt"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29502"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic, reset_millionaire_stats
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    crypten.init()

    # text(textoptimization)
    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # warmup
    if rank == 0:
        share = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
    else:
        share = torch.zeros(batch_size, dtype=torch.long)
    x = ArithmeticSharedTensor.from_shares(share, precision=0)
    _ = millionaire_msb(x, bitwidth=64, radix_base=4)
    reset_millionaire_stats()

    # texttest
    times = []
    for i in range(num_iterations):
        reset_millionaire_stats()

        if rank == 0:
            share = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
        else:
            share = torch.zeros(batch_size, dtype=torch.long)
        x = ArithmeticSharedTensor.from_shares(share, precision=0)

        start = time.time()
        result = millionaire_msb(x, bitwidth=64, radix_base=4)
        end = time.time()

        times.append(end - start)

        # verifycorrecttext
        result_all = comm.get().all_reduce(result.share.clone())
        # textverifytext,textresulttext

    avg_time = sum(times) / len(times)
    offline_time = ot_protocol.offline_time / num_iterations if hasattr(ot_protocol, 'offline_time') else 0

    result_queue.put(('optimized', rank, avg_time, offline_time, times))


def run_party_baseline(rank, world_size, result_queue, batch_size, num_iterations):
    """runtexttest(text,textoptimizationtext)"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_base"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29503"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    crypten.init()

    # text(text shared_seed,textoptimizationtext)
    ot_protocol = DealerOTProtocolPacked(
        material=None,
        dynamic=True,
        bitwidth=64,
        radix_base=4,
        shared_seed=None  # text
    )
    register_ot_protocol(ot_protocol)

    # warmup
    if rank == 0:
        share = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
    else:
        share = torch.zeros(batch_size, dtype=torch.long)
    x = ArithmeticSharedTensor.from_shares(share, precision=0)
    _ = millionaire_msb(x, bitwidth=64, radix_base=4)
    ot_protocol.reset_indices()

    # texttest
    times = []
    for i in range(num_iterations):
        ot_protocol.reset_indices()

        if rank == 0:
            share = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
        else:
            share = torch.zeros(batch_size, dtype=torch.long)
        x = ArithmeticSharedTensor.from_shares(share, precision=0)

        start = time.time()
        result = millionaire_msb(x, bitwidth=64, radix_base=4)
        end = time.time()

        times.append(end - start)

        # verifycorrecttext
        result_all = comm.get().all_reduce(result.share.clone())

    avg_time = sum(times) / len(times)
    offline_time = ot_protocol.offline_time / num_iterations if hasattr(ot_protocol, 'offline_time') else 0

    result_queue.put(('baseline', rank, avg_time, offline_time, times))


def run_test(test_func, test_name, batch_size, num_iterations, rendezvous_file):
    """runtexttest"""
    # cleanuptext rendezvous text
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_func, args=(rank, world_size, result_queue, batch_size, num_iterations))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=120)

    # textresult
    results = {}
    while not result_queue.empty():
        test_type, rank, avg_time, offline_time, times = result_queue.get()
        results[rank] = {
            'avg_time': avg_time,
            'offline_time': offline_time,
            'times': times
        }

    return results


def main():
    print("=" * 70)
    print("textoptimizationtexttest")
    print("comparisonoptimizationtextrandom generationtext")
    print("=" * 70)

    batch_sizes = [100, 1000, 10000]
    num_iterations = 5

    for batch_size in batch_sizes:
        print(f"\n{'='*70}")
        print(f"Batch Size: {batch_size}")
        print("=" * 70)

        # testoptimizationtext
        print("\n[1] testoptimizationtext(text)...")
        opt_results = run_test(
            run_party_optimized,
            "optimized",
            batch_size,
            num_iterations,
            "/tmp/crypten_rendezvous_opt"
        )

        # testtext
        print("[2] testtext(textcreate Generator)...")
        base_results = run_test(
            run_party_baseline,
            "baseline",
            batch_size,
            num_iterations,
            "/tmp/crypten_rendezvous_base"
        )

        # outputresult
        if 0 in opt_results and 0 in base_results:
            opt_avg = opt_results[0]['avg_time']
            base_avg = base_results[0]['avg_time']
            opt_offline = opt_results[0]['offline_time']
            base_offline = base_results[0]['offline_time']

            speedup = base_avg / opt_avg if opt_avg > 0 else 0

            print(f"\nresulttext (batch_size={batch_size}):")
            print(f"  text(textoptimization):")
            print(f"    texttotal time: {base_avg*1000:.2f} ms")
            print(f"    offlinetext:   {base_offline*1000:.2f} ms")
            print(f"  optimizationtext(text):")
            print(f"    texttotal time: {opt_avg*1000:.2f} ms")
            print(f"    offlinetext:   {opt_offline*1000:.2f} ms")
            print(f"  speedup: {speedup:.2f}x")
            print(f"  text: {(base_avg - opt_avg)*1000:.2f} ms ({(1-opt_avg/base_avg)*100:.1f}%)")
        else:
            print("  testfailed,textresult")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
