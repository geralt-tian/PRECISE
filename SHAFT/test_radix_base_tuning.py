#!/usr/bin/env python3

"""
Radix Base parameterstexttest
testtext radix_base texteffect
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def test_radix_base(rank, world_size, result_queue, height, width, radix_base):
    """testtext radix_base text"""
    batch_size = height * width
    
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_radix_{radix_base}_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(31000 + radix_base * 10)

    import crypten
    import crypten.communicator as comm

    crypten.init()

    # text radix_base
    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=radix_base)

    if rank == 0:
        plain_values = torch.randn(height, width) * 10
    else:
        plain_values = torch.zeros(height, width)

    print(f"[Rank {rank}] test radix_base={radix_base}, data: {height}×{width}")

    # text
    start_encrypt = time.perf_counter()
    x = crypten.cryptensor(plain_values, precision=16)
    end_encrypt = time.perf_counter()
    encrypt_time = (end_encrypt - start_encrypt) * 1000

    # warmup
    comm.get().reset_communication_stats()
    _ = x.relu(method="millionaire")

    # texttest(3text)
    times = []
    comm_bytes_list = []
    comm_rounds_list = []
    
    for i in range(3):
        if rank == 0:
            plain_values = torch.randn(height, width) * 10
        else:
            plain_values = torch.zeros(height, width)
        x = crypten.cryptensor(plain_values, precision=16)
        
        comm.get().reset_communication_stats()
        
        start = time.perf_counter()
        result = x.relu(method="millionaire")
        end = time.perf_counter()
        
        elapsed = (end - start) * 1000
        times.append(elapsed)
        
        stats = comm.get().get_communication_stats()
        comm_bytes = stats.get('bytes', 0)
        comm_rounds = stats.get('rounds', 0)
        comm_bytes_list.append(comm_bytes)
        comm_rounds_list.append(comm_rounds)
        
        if rank == 0:
            print(f"  text {i+1}: {elapsed:.2f} ms, communication: {comm_bytes/1024/1024:.2f} MB, {comm_rounds} text")

    import statistics
    avg_time = statistics.mean(times)
    avg_comm = statistics.mean(comm_bytes_list)
    avg_rounds = statistics.mean(comm_rounds_list)
    
    # computeconfigurationtext
    num_digits = 64 // radix_base
    N = 2 ** radix_base
    
    result_dict = {
        'radix_base': radix_base,
        'num_digits': num_digits,
        'N': N,
        'batch_size': batch_size,
        'avg_time_ms': avg_time,
        'avg_comm_mb': avg_comm / 1024 / 1024,
        'avg_comm_rounds': int(avg_rounds),
        'encrypt_time_ms': encrypt_time,
        'throughput': batch_size / (avg_time / 1000)
    }
    
    result_queue.put((rank, result_dict))


def run_test(height, width, radix_base):
    """runtextconfigurationtest"""
    batch_size = height * width
    rendezvous_file = f"/tmp/crypten_rendezvous_radix_{radix_base}_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_radix_base,
                   args=(rank, world_size, result_queue, height, width, radix_base))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=1800)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


def analyze_compute_overhead(radix_base, batch_size=2008800):
    """analysistext radix_base textcomputetext"""
    print(f"\nanalysis radix_base={radix_base} textcomputetext...")
    
    num_digits = 64 // radix_base
    N = 2 ** radix_base
    
    # 1. Radix text
    shares = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    
    times = []
    for _ in range(10):
        start = time.perf_counter()
        
        shifts = torch.arange(num_digits) * radix_base
        shifts_view = shifts.view(-1, *([1] * shares.dim()))
        shares_expanded = shares.unsqueeze(0)
        mask_beta = (1 << radix_base) - 1
        digits = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    import numpy as np
    radix_time = np.mean(times)
    
    # 2. OT textgenerate
    single_batch = batch_size // num_digits
    digits_tensor = torch.randint(0, N, (single_batch,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    
    times = []
    for _ in range(10):
        start = time.perf_counter()
        
        indices = torch.arange(N, device=digits_tensor.device).unsqueeze(0)
        digits_expanded = digits_tensor.unsqueeze(1)
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_bits ^= cmp_masks.unsqueeze(1)
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_bits ^= eq_masks.unsqueeze(1)
        messages = (cmp_bits << 1) | eq_bits
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    ot_msg_time_single = np.mean(times)
    ot_msg_time_total = ot_msg_time_single * num_digits
    
    print(f"  - Radix text: {radix_time:.2f} ms")
    print(f"  - OT textgenerate ({num_digits} batches, N={N}): {ot_msg_time_total:.2f} ms")
    print(f"  - AND text: {int(np.log2(num_digits))} text")
    print(f"  - textcomputetext: {radix_time + ot_msg_time_total:.2f} ms")
    
    return {
        'radix_base': radix_base,
        'num_digits': num_digits,
        'N': N,
        'radix_time': radix_time,
        'ot_time': ot_msg_time_total,
        'and_depth': int(np.log2(num_digits)),
        'total_compute': radix_time + ot_msg_time_total
    }


def main():
    print("=" * 90)
    print("Radix Base parameterstexttest")
    print("=" * 90)
    
    height, width = 10044, 200
    batch_size = height * width
    
    print(f"\ntesttext: {height} x {width} = {batch_size:,} text")
    
    # testtext radix_base
    radix_bases = [4, 8]  # text [2, 4, 8, 16]
    
    # textanalysiscomputetext
    print("\n" + "=" * 90)
    print("stage 1: computetextanalysis")
    print("=" * 90)
    
    compute_results = []
    for rb in radix_bases:
        result = analyze_compute_overhead(rb, batch_size)
        compute_results.append(result)
    
    # textcomparisontext
    print(f"\n{'Radix Base':>12} {'Digits':>8} {'N':>8} {'Radixtext':>12} {'OTtext':>12} {'ANDtext':>10} {'textcompute':>12}")
    print("-" * 90)
    for r in compute_results:
        print(f"{r['radix_base']:>12} {r['num_digits']:>8} {r['N']:>8} {r['radix_time']:>11.2f}ms {r['ot_time']:>11.2f}ms {r['and_depth']:>10} {r['total_compute']:>11.2f}ms")
    
    # 2PC texttest
    print(f"\n\n{'='*90}")
    print("stage 2: 2PC texttest")
    print("=" * 90)
    
    all_results = []
    
    for rb in radix_bases:
        print(f"\ntest radix_base={rb}...")
        print("-" * 90)
        
        results = run_test(height, width, rb)
        
        if 0 in results:
            all_results.append(results[0])
    
    # textcomparison
    print(f"\n\n{'='*90}")
    print("textcomparisontext")
    print("=" * 90)
    
    if len(all_results) >= 2:
        print(f"\n{'configuration':>20} {'text(ms)':>15} {'communication(MB)':>15} {'communicationtext':>12} {'text':>20}")
        print("-" * 90)
        
        for r in all_results:
            config_str = f"radix_base={r['radix_base']}"
            print(f"{config_str:>20} {r['avg_time_ms']:>15.2f} {r['avg_comm_mb']:>15.2f} {r['avg_comm_rounds']:>12} {r['throughput']:>15,.0f} elem/s")
        
        # computetext
        baseline = all_results[0]  # radix_base=4
        optimized = all_results[1]  # radix_base=8
        
        time_change = (optimized['avg_time_ms'] - baseline['avg_time_ms']) / baseline['avg_time_ms'] * 100
        comm_change = (optimized['avg_comm_mb'] - baseline['avg_comm_mb']) / baseline['avg_comm_mb'] * 100
        
        print(f"\ntextanalysis (radix_base=8 vs radix_base=4):")
        print("-" * 90)
        if time_change < 0:
            print(f"  ✅ text: {-time_change:.1f}% text ({baseline['avg_time_ms']:.0f}ms → {optimized['avg_time_ms']:.0f}ms)")
        else:
            print(f"  ❌ text: {time_change:.1f}% text ({baseline['avg_time_ms']:.0f}ms → {optimized['avg_time_ms']:.0f}ms)")
        
        if comm_change < 0:
            print(f"  ✅ communicationtext: {-comm_change:.1f}% text ({baseline['avg_comm_mb']:.1f}MB → {optimized['avg_comm_mb']:.1f}MB)")
        else:
            print(f"  ❌ communicationtext: {comm_change:.1f}% text ({baseline['avg_comm_mb']:.1f}MB → {optimized['avg_comm_mb']:.1f}MB)")
        
        rounds_saved = baseline['avg_comm_rounds'] - optimized['avg_comm_rounds']
        if rounds_saved > 0:
            print(f"  ✅ communicationtext: text {rounds_saved} text ({baseline['avg_comm_rounds']} → {optimized['avg_comm_rounds']})")
        elif rounds_saved < 0:
            print(f"  ❌ communicationtext: text {-rounds_saved} text ({baseline['avg_comm_rounds']} → {optimized['avg_comm_rounds']})")
        else:
            print(f"  ➡️  communicationtext: text ({baseline['avg_comm_rounds']} text)")
    
    print("\n" + "=" * 90)
    print("testcomplete")
    print("=" * 90)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
