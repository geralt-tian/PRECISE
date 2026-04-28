#!/usr/bin/env python3

"""
textoptimizationtexttest - text

1. testlargertext batch size
2. verifyresultcorrecttext
3. textofflinetextonline time
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_correctness_test(rank, world_size, result_queue):
    """verifyoptimizationtextresulttextcorrecttext"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_correct"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29504"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic, reset_millionaire_stats
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    crypten.init()

    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # testtext
    test_cases = [
        (0, 0),      # 0 -> MSB = 0
        (1, 0),      # text -> MSB = 0
        (127, 0),    # text
        (-1, 1),     # text -> MSB = 1
        (-128, 1),   # text
        (1000, 0),
        (-1000, 1),
    ]

    all_passed = True
    results = []

    for plaintext, expected_msb in test_cases:
        reset_millionaire_stats()

        if rank == 0:
            share = torch.tensor([plaintext], dtype=torch.long)
        else:
            share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(share, precision=0)
        msb_result = millionaire_msb(x, bitwidth=64, radix_base=4)

        msb_all = comm.get().all_reduce(msb_result.share.clone())
        msb_final = (msb_all % 2).item()

        passed = msb_final == expected_msb
        all_passed &= passed
        results.append((plaintext, expected_msb, msb_final, passed))

    result_queue.put((rank, all_passed, results))


def run_performance_test(rank, world_size, result_queue, batch_size, num_iterations, use_optimization):
    """runtexttest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)

    if use_optimization:
        os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_perf_opt"
        os.environ["MASTER_PORT"] = "29505"
    else:
        os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_perf_base"
        os.environ["MASTER_PORT"] = "29506"

    os.environ["MASTER_ADDR"] = "localhost"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    crypten.init()

    if use_optimization:
        from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
        ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    else:
        ot_protocol = DealerOTProtocolPacked(
            material=None,
            dynamic=True,
            bitwidth=64,
            radix_base=4,
            shared_seed=None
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
    total_times = []
    offline_times = []

    for i in range(num_iterations):
        ot_protocol.reset_indices()
        ot_protocol.offline_time = 0.0

        if rank == 0:
            share = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
        else:
            share = torch.zeros(batch_size, dtype=torch.long)
        x = ArithmeticSharedTensor.from_shares(share, precision=0)

        start = time.time()
        result = millionaire_msb(x, bitwidth=64, radix_base=4)
        end = time.time()

        total_times.append(end - start)
        offline_times.append(ot_protocol.offline_time)

    avg_total = sum(total_times) / len(total_times)
    avg_offline = sum(offline_times) / len(offline_times)
    avg_online = avg_total - avg_offline

    result_queue.put((use_optimization, rank, {
        'avg_total': avg_total,
        'avg_offline': avg_offline,
        'avg_online': avg_online,
        'all_times': total_times
    }))


def run_test_suite(test_func, rendezvous_file, *args):
    """runtesttext"""
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_func, args=(rank, world_size, result_queue, *args))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=180)

    results = {}
    while not result_queue.empty():
        item = result_queue.get()
        if len(item) == 3:
            key, rank, data = item
            if key not in results:
                results[key] = {}
            results[key][rank] = data
        else:
            rank = item[0]
            results[rank] = item[1:]

    return results


def main():
    print("=" * 70)
    print("textoptimizationtexttest - text")
    print("=" * 70)

    # 1. correcttexttest
    print("\n" + "=" * 70)
    print("stage 1: correcttextverify")
    print("=" * 70)

    if os.path.exists("/tmp/crypten_rendezvous_correct"):
        os.remove("/tmp/crypten_rendezvous_correct")

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_correctness_test, args=(rank, world_size, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    correctness_results = {}
    while not result_queue.empty():
        rank, passed, results = result_queue.get()
        correctness_results[rank] = (passed, results)

    if 0 in correctness_results:
        passed, results = correctness_results[0]
        print("\ncorrecttexttestresult:")
        for plaintext, expected, got, ok in results:
            status = "PASS" if ok else "FAIL"
            print(f"  text={plaintext:6d}, expectedMSB={expected}, got={got} [{status}]")
        print(f"\ntext: {'textpassed' if passed else 'textfailed'}")
    else:
        print("correcttexttestfailed:textresult")

    # 2. texttest
    print("\n" + "=" * 70)
    print("stage 2: texttest")
    print("=" * 70)

    batch_sizes = [100, 1000, 10000, 50000]
    num_iterations = 5

    print("\n{:>10} {:>12} {:>12} {:>12} {:>12} {:>8}".format(
        "Batch", "texttotal time", "optimizationtotal time", "textoffline", "optimizationoffline", "speedup"))
    print("-" * 70)

    for batch_size in batch_sizes:
        # testoptimizationtext
        if os.path.exists("/tmp/crypten_rendezvous_perf_opt"):
            os.remove("/tmp/crypten_rendezvous_perf_opt")

        result_queue = mp.Queue()
        processes = []
        for rank in range(2):
            p = Process(target=run_performance_test,
                       args=(rank, 2, result_queue, batch_size, num_iterations, True))
            processes.append(p)
            p.start()
        for p in processes:
            p.join(timeout=180)

        opt_results = {}
        while not result_queue.empty():
            use_opt, rank, data = result_queue.get()
            opt_results[rank] = data

        # testtext
        if os.path.exists("/tmp/crypten_rendezvous_perf_base"):
            os.remove("/tmp/crypten_rendezvous_perf_base")

        result_queue = mp.Queue()
        processes = []
        for rank in range(2):
            p = Process(target=run_performance_test,
                       args=(rank, 2, result_queue, batch_size, num_iterations, False))
            processes.append(p)
            p.start()
        for p in processes:
            p.join(timeout=180)

        base_results = {}
        while not result_queue.empty():
            use_opt, rank, data = result_queue.get()
            base_results[rank] = data

        if 0 in opt_results and 0 in base_results:
            opt = opt_results[0]
            base = base_results[0]
            speedup = base['avg_total'] / opt['avg_total'] if opt['avg_total'] > 0 else 0

            print("{:>10} {:>10.2f}ms {:>10.2f}ms {:>10.2f}ms {:>10.2f}ms {:>7.2f}x".format(
                batch_size,
                base['avg_total'] * 1000,
                opt['avg_total'] * 1000,
                base['avg_offline'] * 1000,
                opt['avg_offline'] * 1000,
                speedup
            ))
        else:
            print(f"{batch_size:>10} testfailed")

    print("\n" + "=" * 70)
    print("testcomplete")
    print("=" * 70)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
