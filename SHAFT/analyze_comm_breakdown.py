#!/usr/bin/env python3

"""
textanalysiscommunicationtext
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def detailed_comm_analysis(rank, world_size, result_queue, batch_size):
    """detailed analysiscommunication overhead"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_comm_analysis_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31500"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    # 1. testtextcommunicationtext(text)
    print(f"\n[Rank {rank}] ===== textcommunicationtexttest =====")
    
    comm_results = []
    message_sizes = [1024, 10*1024, 100*1024, 1024*1024, 10*1024*1024, 50*1024*1024]  # 1KB to 50MB
    
    for size in message_sizes:
        num_elements = size // 8  # long tensor
        data = torch.randint(0, 100, (num_elements,), dtype=torch.long)
        
        # warmup
        for _ in range(2):
            _ = comm.get().all_gather(data)
        
        times = []
        for _ in range(5):
            start = time.perf_counter()
            _ = comm.get().all_gather(data)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        import statistics
        avg_time = statistics.mean(times)
        bandwidth = (size * 2 / 1024 / 1024) / (avg_time / 1000)  # MB/s (two-partytext)
        
        if rank == 0:
            print(f"  text: {size/1024:.1f} KB, text: {avg_time:.2f} ms, text: {bandwidth:.1f} MB/s")
        
        comm_results.append({
            'size_kb': size / 1024,
            'latency_ms': avg_time,
            'bandwidth_mbs': bandwidth
        })
    
    # 2. testtextcommunication vs text
    print(f"\n[Rank {rank}] ===== text vs textcommunicationtest =====")
    
    total_data = 50 * 1024 * 1024  # 50 MB
    
    # text
    data_large = torch.randint(0, 100, (total_data // 8,), dtype=torch.long)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        _ = comm.get().all_gather(data_large)
        end = time.perf_counter()
        times.append((end - start) * 1000)
    single_round_time = statistics.mean(times)
    
    # text(text 8 text)
    num_rounds = 8
    data_small = torch.randint(0, 100, (total_data // 8 // num_rounds,), dtype=torch.long)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(num_rounds):
            _ = comm.get().all_gather(data_small)
        end = time.perf_counter()
        times.append((end - start) * 1000)
    multi_round_time = statistics.mean(times)
    
    if rank == 0:
        print(f"  text 50MB: {single_round_time:.2f} ms")
        print(f"  8text 6.25MB: {multi_round_time:.2f} ms")
        print(f"  text: {multi_round_time - single_round_time:.2f} ms ({(multi_round_time/single_round_time - 1)*100:.1f}%)")
    
    # 3. testsynchronizetext
    print(f"\n[Rank {rank}] ===== synchronizetexttest =====")
    
    # textsynchronize(barrier)
    times = []
    for _ in range(10):
        start = time.perf_counter()
        comm.get().barrier()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    barrier_time = statistics.mean(times)
    
    if rank == 0:
        print(f"  Barrier synchronize: {barrier_time:.3f} ms")
    
    # 4. analysis Millionaire textcommunicationtext
    print(f"\n[Rank {rank}] ===== Millionaire communicationtextanalysis =====")
    
    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    
    # textdata
    if rank == 0:
        plain_values = torch.randn(batch_size)
    else:
        plain_values = torch.zeros(batch_size)
    
    x = crypten.cryptensor(plain_values, precision=16)
    
    # warmup
    _ = x.relu(method="millionaire")
    
    # text
    import crypten.communicator as comm_module
    
    # textcommunication
    comm_log = []
    original_all_gather = comm_module.get().__class__.all_gather
    original_broadcast = comm_module.get().__class__.broadcast
    
    def logged_all_gather(self, tensor, *args, **kwargs):
        start = time.perf_counter()
        result = original_all_gather(self, tensor, *args, **kwargs)
        end = time.perf_counter()
        size = tensor.numel() * tensor.element_size()
        comm_log.append({
            'type': 'all_gather',
            'size_bytes': size,
            'time_ms': (end - start) * 1000
        })
        return result
    
    def logged_broadcast(self, tensor, *args, **kwargs):
        start = time.perf_counter()
        result = original_broadcast(self, tensor, *args, **kwargs)
        end = time.perf_counter()
        size = tensor.numel() * tensor.element_size()
        comm_log.append({
            'type': 'broadcast',
            'size_bytes': size,
            'time_ms': (end - start) * 1000
        })
        return result
    
    # text
    comm_module.get().__class__.all_gather = logged_all_gather
    comm_module.get().__class__.broadcast = logged_broadcast
    
    # texttest
    comm_log.clear()
    if rank == 0:
        plain_values = torch.randn(batch_size)
    else:
        plain_values = torch.zeros(batch_size)
    x = crypten.cryptensor(plain_values, precision=16)
    
    start_total = time.perf_counter()
    _ = x.relu(method="millionaire")
    end_total = time.perf_counter()
    
    total_time = (end_total - start_total) * 1000
    
    # textfunction
    comm_module.get().__class__.all_gather = original_all_gather
    comm_module.get().__class__.broadcast = original_broadcast
    
    if rank == 0:
        # analysiscommunicationtext
        total_comm_time = sum(c['time_ms'] for c in comm_log)
        total_comm_bytes = sum(c['size_bytes'] for c in comm_log)
        num_comms = len(comm_log)
        
        print(f"  textcommunicationtext: {num_comms}")
        print(f"  textcommunication time: {total_comm_time:.2f} ms")
        print(f"  textcommunicationtext: {total_comm_bytes / 1024 / 1024:.2f} MB")
        print(f"  ReLU total time: {total_time:.2f} ms")
        print(f"  textcommunication time: {total_time - total_comm_time:.2f} ms")
        
        # text
        all_gather_count = sum(1 for c in comm_log if c['type'] == 'all_gather')
        all_gather_time = sum(c['time_ms'] for c in comm_log if c['type'] == 'all_gather')
        broadcast_count = sum(1 for c in comm_log if c['type'] == 'broadcast')
        broadcast_time = sum(c['time_ms'] for c in comm_log if c['type'] == 'broadcast')
        
        print(f"\n  communicationtext:")
        print(f"    - all_gather: {all_gather_count} text, {all_gather_time:.2f} ms")
        print(f"    - broadcast: {broadcast_count} text, {broadcast_time:.2f} ms")
        
        # computetextcommunicationtext
        if num_comms > 0:
            avg_size = total_comm_bytes / num_comms / 1024
            avg_time = total_comm_time / num_comms
            print(f"\n  textcommunication:")
            print(f"    - text: {avg_size:.1f} KB")
            print(f"    - text: {avg_time:.2f} ms")
        
        # estimatetext
        fixed_overhead_per_round = avg_time - (avg_size * 1024 / (500 * 1024 * 1024) * 1000)  # assuming 500 MB/s
        print(f"    - estimatetext: {fixed_overhead_per_round:.2f} ms/text")
    
    result_queue.put((rank, {
        'comm_results': comm_results,
        'single_round_time': single_round_time if rank == 0 else None,
        'multi_round_time': multi_round_time if rank == 0 else None,
        'barrier_time': barrier_time,
        'total_time': total_time if rank == 0 else None,
        'comm_log': comm_log if rank == 0 else None
    }))


def main():
    print("=" * 80)
    print("communicationtextanalysis")
    print("=" * 80)
    
    batch_size = 100000  # 10texttest
    
    rendezvous_file = f"/tmp/crypten_comm_analysis_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=detailed_comm_analysis,
                   args=(rank, world_size, result_queue, batch_size))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=300)

    # textresult
    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    # analysisresult
    if 0 in results and results[0]['comm_log']:
        print("\n" + "=" * 80)
        print("text")
        print("=" * 80)
        
        comm_log = results[0]['comm_log']
        total_time = results[0]['total_time']
        total_comm_time = sum(c['time_ms'] for c in comm_log)
        num_comms = len(comm_log)
        
        # computetextcommunicationtext
        sizes = [c['size_bytes'] for c in comm_log]
        times = [c['time_ms'] for c in comm_log]
        
        # textestimatetext
        import numpy as np
        if len(sizes) > 1:
            sizes_arr = np.array(sizes)
            times_arr = np.array(times)
            
            # text: time = fixed + size * rate
            A = np.vstack([sizes_arr, np.ones(len(sizes_arr))]).T
            rate, fixed = np.linalg.lstsq(A, times_arr, rcond=None)[0]
            
            print(f"\ncommunicationmodeltext:")
            print(f"  time(ms) = {fixed:.3f} + size(bytes) × {rate*1e6:.3f} μs/byte")
            print(f"  text: {fixed:.3f} ms/text")
            print(f"  text: {1/rate/1024/1024:.1f} MB/s")
            print(f"  text: {fixed * num_comms:.2f} ms ({num_comms} textcommunication)")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
