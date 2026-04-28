#!/usr/bin/env python3

"""
text ReLU texttest
text:Decoder text - 10044 x 200+ text ReLU
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def test_real_scale_relu(rank, world_size, result_queue, height, width, method):
    """testtext ReLU"""
    batch_size = height * width
    
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_real_{method}_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29900 + (0 if method == "original" else 50))

    import crypten
    import crypten.communicator as comm

    crypten.init()

    if method == "millionaire":
        from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # texttestdata(text decoder textoutput)
    if rank == 0:
        plain_values = torch.randn(height, width) * 10  # decoder outputtext
    else:
        plain_values = torch.zeros(height, width)

    print(f"[Rank {rank}] datatext: {plain_values.shape}, text: {batch_size}")

    # createtext
    print(f"[Rank {rank}] starttext...")
    start_encrypt = time.perf_counter()
    x = crypten.cryptensor(plain_values, precision=16)
    end_encrypt = time.perf_counter()
    encrypt_time = (end_encrypt - start_encrypt) * 1000
    print(f"[Rank {rank}] text: {encrypt_time:.2f} ms")

    # warmup
    print(f"[Rank {rank}] warmup...")
    comm.get().reset_communication_stats()
    if method == "millionaire":
        _ = x.relu(method="millionaire")
    else:
        _ = x.relu()

    # texttest(3text)
    print(f"[Rank {rank}] starttexttest...")
    times = []
    comm_bytes_list = []
    
    for i in range(3):
        # textcreatedata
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
        comm_bytes_list.append(comm_bytes)
        
        print(f"[Rank {rank}] text {i+1}: {elapsed:.2f} ms, communicationtext: {comm_bytes/1024/1024:.2f} MB")

    import statistics
    avg_time = statistics.mean(times)
    avg_comm = statistics.mean(comm_bytes_list)
    
    result_dict = {
        'method': method,
        'height': height,
        'width': width,
        'batch_size': batch_size,
        'avg_time_ms': avg_time,
        'avg_comm_mb': avg_comm / 1024 / 1024,
        'encrypt_time_ms': encrypt_time,
        'throughput': batch_size / (avg_time / 1000)
    }
    
    result_queue.put((rank, result_dict))


def run_test(height, width, method):
    """runtexttest"""
    batch_size = height * width
    rendezvous_file = f"/tmp/crypten_rendezvous_real_{method}_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_real_scale_relu,
                   args=(rank, world_size, result_queue, height, width, method))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=1800)  # 30 text

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


def main():
    print("=" * 90)
    print("text ReLU texttest")
    print("text:Decoder text - 10044 x 200+ text ReLU")
    print("=" * 90)
    
    # testtext
    test_configs = [
        (10044, 200),   # ~200text
        (10044, 256),   # ~257text
    ]
    
    all_results = []
    
    for height, width in test_configs:
        batch_size = height * width
        print(f"\n{'='*90}")
        print(f"testconfiguration: {height} x {width} = {batch_size:,} text")
        print("=" * 90)
        
        # testtext
        print(f"\n[1] testtext ReLU text...")
        original_results = run_test(height, width, "original")
        
        # test Millionaire text
        print(f"\n[2] test Millionaire ReLU text...")
        millionaire_results = run_test(height, width, "millionaire")
        
        if 0 in original_results and 0 in millionaire_results:
            orig = original_results[0]
            mill = millionaire_results[0]
            
            all_results.append({'original': orig, 'millionaire': mill})
            
            print(f"\n{'comparisonresult':^80}")
            print("-" * 90)
            print(f"{'metric':<30} {'text':>25} {'Millionaire':>25}")
            print("-" * 90)
            
            print(f"{'datatext':<30} {orig['height']}×{orig['width']} = {orig['batch_size']:,}")
            print(f"{'text (ms)':<30} {orig['encrypt_time_ms']:>25.2f} {mill['encrypt_time_ms']:>25.2f}")
            print(f"{'ReLU computetext (ms)':<30} {orig['avg_time_ms']:>25.2f} {mill['avg_time_ms']:>25.2f}")
            
            time_speedup = orig['avg_time_ms'] / mill['avg_time_ms']
            if time_speedup > 1:
                print(f"{'textspeedup':<30} {'':>25} {time_speedup:>24.2f}x")
            else:
                print(f"{'textspeedup':<30} {1/time_speedup:>24.2f}x {'':>25}")
            
            print(f"{'communicationtext (MB)':<30} {orig['avg_comm_mb']:>25.2f} {mill['avg_comm_mb']:>25.2f}")
            
            comm_reduction = (1 - mill['avg_comm_mb'] / orig['avg_comm_mb']) * 100 if orig['avg_comm_mb'] > 0 else 0
            if comm_reduction > 0:
                print(f"{'communicationtext':<30} {'':>25} {comm_reduction:>23.1f}%")
            
            print(f"{'text (elem/s)':<30} {orig['throughput']:>25,.0f} {mill['throughput']:>25,.0f}")
    
    # text
    print(f"\n\n{'='*90}")
    print("text")
    print("=" * 90)
    
    if all_results:
        print(f"\n{'text':>15} {'text':>15} {'text(ms)':>15} {'communication(MB)':>15} {'text(elem/s)':>20}")
        print("-" * 90)
        
        for r in all_results:
            orig = r['original']
            mill = r['millionaire']
            
            size_str = f"{orig['height']}×{orig['width']}"
            print(f"{size_str:>15} {'text':>15} {orig['avg_time_ms']:>15.2f} {orig['avg_comm_mb']:>15.2f} {orig['throughput']:>20,.0f}")
            print(f"{size_str:>15} {'Millionaire':>15} {mill['avg_time_ms']:>15.2f} {mill['avg_comm_mb']:>15.2f} {mill['throughput']:>20,.0f}")
            print()
    
    print("=" * 90)
    print("testcomplete")
    print("=" * 90)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
