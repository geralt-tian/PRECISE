#!/usr/bin/env python3

"""
text WAN texttest
"""

import os
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def test_wan_relu(rank, world_size, result_queue, height, width, method):
    """WAN texttest"""
    batch_size = height * width
    
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_wan_{method}_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(30000 + (0 if method == "original" else 50))

    import crypten
    import crypten.communicator as comm

    crypten.init()

    if method == "millionaire":
        from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    if rank == 0:
        plain_values = torch.randn(height, width) * 10
    else:
        plain_values = torch.zeros(height, width)

    print(f"[Rank {rank}] starttest {method} text...")

    x = crypten.cryptensor(plain_values, precision=16)
    
    # warmup
    comm.get().reset_communication_stats()
    if method == "millionaire":
        _ = x.relu(method="millionaire")
    else:
        _ = x.relu()

    # texttest(2text)
    times = []
    for i in range(2):
        if rank == 0:
            plain_values = torch.randn(height, width) * 10
        else:
            plain_values = torch.zeros(height, width)
        x = crypten.cryptensor(plain_values, precision=16)
        
        comm.get().reset_communication_stats()
        
        start = time.perf_counter()
        if method == "millionaire":
            result = x.relu(method="millionaire")
        else:
            result = x.relu()
        end = time.perf_counter()
        
        elapsed = (end - start) * 1000
        times.append(elapsed)
        
        stats = comm.get().get_communication_stats()
        comm_bytes = stats.get('bytes', 0)
        comm_rounds = stats.get('rounds', 0)
        
        print(f"[Rank {rank}] text {i+1}: {elapsed:.2f} ms, communication: {comm_bytes/1024/1024:.2f} MB, {comm_rounds} text")

    import statistics
    avg_time = statistics.mean(times)
    
    result_queue.put((rank, {
        'method': method,
        'avg_time_ms': avg_time,
    }))


def run_wan_test(height, width, method):
    """run WAN test"""
    batch_size = height * width
    rendezvous_file = f"/tmp/crypten_rendezvous_wan_{method}_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_wan_relu,
                   args=(rank, world_size, result_queue, height, width, method))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=1800)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


def main():
    print("=" * 80)
    print("text WAN texttest (20ms text)")
    print("=" * 80)
    
    height, width = 10044, 200
    batch_size = height * width
    
    print(f"\ntesttext: {height} x {width} = {batch_size:,} text")
    print("=" * 80)
    
    # testtext
    print("\n[1] testtext ReLU (WAN)...")
    orig_results = run_wan_test(height, width, "original")
    
    # test Millionaire
    print("\n[2] test Millionaire ReLU (WAN)...")
    mill_results = run_wan_test(height, width, "millionaire")
    
    if 0 in orig_results and 0 in mill_results:
        orig = orig_results[0]
        mill = mill_results[0]
        
        print(f"\n{'WAN textcomparisonresult (20ms text)':^80}")
        print("=" * 80)
        print(f"{'text':<20} {'text':>20} {'text':>25}")
        print("-" * 80)
        
        orig_sec = orig['avg_time_ms'] / 1000
        mill_sec = mill['avg_time_ms'] / 1000
        
        print(f"{'text':<20} {orig_sec:>19.2f}s {batch_size/orig_sec:>20,.0f} elem/s")
        print(f"{'Millionaire':<20} {mill_sec:>19.2f}s {batch_size/mill_sec:>20,.0f} elem/s")
        
        speedup = orig_sec / mill_sec
        saved = orig_sec - mill_sec
        
        print("\n" + "=" * 80)
        print(f"speedup: {speedup:.2f}x")
        print(f"text: {saved:.2f} seconds")
        print("=" * 80)
    
    print("\ntestcomplete")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
