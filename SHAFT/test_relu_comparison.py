#!/usr/bin/env python3

"""
ReLU textcomparisontest

comparisontext ReLU text:
1. text(textsecret sharingtextcomparison)
2. Millionaire text(optimizationtext)

testmetric:
- computetext
- communicationtext
- communicationtext
- correcttextverify
"""

import os
import sys
import time
import json
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class ReluBenchmarkResult:
    """ReLU texttestresult"""
    method: str
    batch_size: int
    avg_time_ms: float
    std_time_ms: float
    comm_bytes: int
    comm_rounds: int
    bytes_per_element: float
    throughput: float  # elements/second
    correctness: bool


def run_relu_test(rank, world_size, result_queue, batch_size, method, num_iterations):
    """run ReLU test"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_relu_{method}_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29800 + batch_size % 100 + (0 if method == "original" else 50))

    import crypten
    import crypten.communicator as comm

    crypten.init()

    if method == "millionaire":
        from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # texttestdata
    if rank == 0:
        plain_values = torch.randn(batch_size) * 100  # randomtext
    else:
        plain_values = torch.zeros(batch_size)

    # createtext
    x = crypten.cryptensor(plain_values, precision=16)

    # warmup
    comm.get().reset_communication_stats()
    if method == "millionaire":
        _ = x.relu(method="millionaire")
    else:
        _ = x.relu()  # text

    # texttest
    times = []
    total_comm_bytes = 0
    total_comm_rounds = 0

    for i in range(num_iterations):
        # textcreatetext
        if rank == 0:
            plain_values = torch.randn(batch_size) * 100
        else:
            plain_values = torch.zeros(batch_size)
        x = crypten.cryptensor(plain_values, precision=16)

        comm.get().reset_communication_stats()

        start = time.perf_counter()
        if method == "millionaire":
            result = x.relu(method="millionaire")
        else:
            result = x.relu()
        end = time.perf_counter()

        times.append((end - start) * 1000)  # ms

        stats = comm.get().get_communication_stats()
        total_comm_bytes += stats.get('bytes', 0)
        total_comm_rounds += stats.get('rounds', 0)

    # verifycorrecttext
    if rank == 0:
        test_values = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0])
    else:
        test_values = torch.zeros(5)
    x_test = crypten.cryptensor(test_values, precision=16)

    if method == "millionaire":
        relu_result = x_test.relu(method="millionaire")
    else:
        relu_result = x_test.relu()

    relu_plain = relu_result.get_plain_text()
    expected = torch.tensor([0.0, 0.0, 0.0, 1.0, 100.0])
    correctness = torch.allclose(relu_plain, expected, atol=0.1)

    # computetext
    import statistics
    avg_time = statistics.mean(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0
    avg_comm_bytes = total_comm_bytes // num_iterations
    avg_comm_rounds = total_comm_rounds // num_iterations

    result = ReluBenchmarkResult(
        method=method,
        batch_size=batch_size,
        avg_time_ms=avg_time,
        std_time_ms=std_time,
        comm_bytes=avg_comm_bytes,
        comm_rounds=avg_comm_rounds,
        bytes_per_element=avg_comm_bytes / batch_size,
        throughput=batch_size / (avg_time / 1000),
        correctness=correctness
    )

    result_queue.put((rank, asdict(result)))


def run_single_test(batch_size, method, num_iterations=5):
    """runtexttestconfiguration"""
    rendezvous_file = f"/tmp/crypten_rendezvous_relu_{method}_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_relu_test,
                   args=(rank, world_size, result_queue, batch_size, method, num_iterations))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


def main():
    print("=" * 90)
    print("ReLU textcomparisontest")
    print("text vs Millionaire text")
    print("=" * 90)

    batch_sizes = [100, 1000, 5000, 10000]
    num_iterations = 5

    all_results = []

    for batch_size in batch_sizes:
        print(f"\n{'='*90}")
        print(f"Batch Size: {batch_size}")
        print("=" * 90)

        # testtext
        print(f"\n[1] testtext ReLU text...")
        original_results = run_single_test(batch_size, "original", num_iterations)

        # test Millionaire text
        print(f"[2] test Millionaire ReLU text...")
        millionaire_results = run_single_test(batch_size, "millionaire", num_iterations)

        if 0 in original_results and 0 in millionaire_results:
            orig = original_results[0]
            mill = millionaire_results[0]

            all_results.append({'original': orig, 'millionaire': mill})

            print(f"\n{'comparisonresult':^80}")
            print("-" * 90)
            print(f"{'metric':<25} {'text':>25} {'Millionaire':>25} {'text':>12}")
            print("-" * 90)

            # textcomparison
            time_change = (mill['avg_time_ms'] - orig['avg_time_ms']) / orig['avg_time_ms'] * 100
            print(f"{'text (ms)':<25} {orig['avg_time_ms']:>25.2f} {mill['avg_time_ms']:>25.2f} {time_change:>+11.1f}%")

            # communicationtextcomparison
            comm_change = (mill['comm_bytes'] - orig['comm_bytes']) / orig['comm_bytes'] * 100 if orig['comm_bytes'] > 0 else 0
            print(f"{'communicationtext (KB)':<25} {orig['comm_bytes']/1024:>25.2f} {mill['comm_bytes']/1024:>25.2f} {comm_change:>+11.1f}%")

            # textcommunicationtext
            print(f"{'textcommunication (bytes)':<25} {orig['bytes_per_element']:>25.2f} {mill['bytes_per_element']:>25.2f}")

            # communicationtext
            print(f"{'communicationtext':<25} {orig['comm_rounds']:>25} {mill['comm_rounds']:>25}")

            # text
            tp_change = (mill['throughput'] - orig['throughput']) / orig['throughput'] * 100
            print(f"{'text (elem/s)':<25} {orig['throughput']:>25.0f} {mill['throughput']:>25.0f} {tp_change:>+11.1f}%")

            # correcttext
            print(f"{'correcttext':<25} {'PASS' if orig['correctness'] else 'FAIL':>25} {'PASS' if mill['correctness'] else 'FAIL':>25}")

        else:
            print("  testfailed")

    # summary table
    print(f"\n\n{'='*90}")
    print("summary table")
    print("=" * 90)

    print(f"\n{'textcomparison (ms)':^80}")
    print("-" * 70)
    print(f"{'Batch':>10} {'text':>15} {'Millionaire':>15} {'speedup':>12} {'text':>12}")
    print("-" * 70)

    for r in all_results:
        orig = r['original']
        mill = r['millionaire']
        speedup = orig['avg_time_ms'] / mill['avg_time_ms']
        saved = orig['avg_time_ms'] - mill['avg_time_ms']
        print(f"{orig['batch_size']:>10} {orig['avg_time_ms']:>14.2f}ms {mill['avg_time_ms']:>14.2f}ms {speedup:>11.2f}x {saved:>11.2f}ms")

    print(f"\n{'communicationtextcomparison (KB)':^80}")
    print("-" * 70)
    print(f"{'Batch':>10} {'text':>15} {'Millionaire':>15} {'text':>12} {'text':>12}")
    print("-" * 70)

    for r in all_results:
        orig = r['original']
        mill = r['millionaire']
        orig_kb = orig['comm_bytes'] / 1024
        mill_kb = mill['comm_bytes'] / 1024
        reduction = (1 - mill_kb / orig_kb) * 100 if orig_kb > 0 else 0
        saved_kb = orig_kb - mill_kb
        print(f"{orig['batch_size']:>10} {orig_kb:>14.2f}KB {mill_kb:>14.2f}KB {reduction:>11.1f}% {saved_kb:>11.2f}KB")

    # save results
    output_file = "./SHAFT/relu_comparison_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nresulttextsavetext: {output_file}")

    # text
    print(f"\n\n{'='*90}")
    print("text")
    print("=" * 90)

    if all_results:
        # computetextmetric
        avg_time_speedup = sum(r['original']['avg_time_ms'] / r['millionaire']['avg_time_ms'] for r in all_results) / len(all_results)
        avg_comm_reduction = sum((1 - r['millionaire']['comm_bytes'] / r['original']['comm_bytes']) * 100
                                  for r in all_results if r['original']['comm_bytes'] > 0) / len(all_results)

        print(f"\n1. text:")
        if avg_time_speedup > 1:
            print(f"   - Millionaire text {avg_time_speedup:.2f}x")
        else:
            print(f"   - text {1/avg_time_speedup:.2f}x")

        print(f"\n2. communicationtext:")
        if avg_comm_reduction > 0:
            print(f"   - Millionaire textcommunicationtext {avg_comm_reduction:.1f}%")
        else:
            print(f"   - Millionaire textcommunicationtext {-avg_comm_reduction:.1f}%")

        print(f"\n3. text:")
        print(f"   - text (WAN): text Millionaire text(communicationtext)")
        print(f"   - text (LAN): text batch size text")
        print(f"   - text batch size: text Millionaire text(computetext)")

    print("\n" + "=" * 90)
    print("testcomplete")
    print("=" * 90)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
