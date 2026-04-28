#!/usr/bin/env python3

"""
textdatacommunicationtextanalysis
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def large_scale_comm_analysis(rank, world_size, result_queue, height, width):
    """textdatacommunicationanalysis"""
    batch_size = height * width
    
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_large_comm_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31600"

    import crypten
    import crypten.communicator as comm_module

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    if rank == 0:
        plain_values = torch.randn(height, width)
    else:
        plain_values = torch.zeros(height, width)

    x = crypten.cryptensor(plain_values, precision=16)

    # warmup
    _ = x.relu(method="millionaire")

    # text - textcommunication
    comm_log = []
    original_all_gather = comm_module.get().__class__.all_gather
    
    def logged_all_gather(self, tensor, *args, **kwargs):
        start = time.perf_counter()
        result = original_all_gather(self, tensor, *args, **kwargs)
        end = time.perf_counter()
        size = tensor.numel() * tensor.element_size()
        comm_log.append({
            'type': 'all_gather',
            'size_bytes': size,
            'time_ms': (end - start) * 1000,
            'shape': list(tensor.shape)
        })
        return result
    
    comm_module.get().__class__.all_gather = logged_all_gather

    # test
    comm_log.clear()
    if rank == 0:
        plain_values = torch.randn(height, width)
    else:
        plain_values = torch.zeros(height, width)
    x = crypten.cryptensor(plain_values, precision=16)

    start_total = time.perf_counter()
    _ = x.relu(method="millionaire")
    end_total = time.perf_counter()

    total_time = (end_total - start_total) * 1000

    # text
    comm_module.get().__class__.all_gather = original_all_gather

    if rank == 0:
        print(f"\n===== textdata ({height}×{width} = {batch_size:,}) communicationanalysis =====")
        print(f"\nReLU total time: {total_time:.2f} ms")
        print(f"communicationtext: {len(comm_log)}")
        
        total_comm_time = sum(c['time_ms'] for c in comm_log)
        total_comm_bytes = sum(c['size_bytes'] for c in comm_log)
        
        print(f"textcommunication time: {total_comm_time:.2f} ms ({total_comm_time/total_time*100:.1f}%)")
        print(f"textcommunicationtext: {total_comm_bytes / 1024 / 1024:.2f} MB")
        print(f"textcommunication time: {total_time - total_comm_time:.2f} ms ({(total_time - total_comm_time)/total_time*100:.1f}%)")
        
        print(f"\ntextcommunicationtext:")
        print(f"{'#':>3} {'text(MB)':>10} {'text(ms)':>12} {'text(MB/s)':>12} {'text'}")
        print("-" * 60)
        
        for i, c in enumerate(comm_log):
            size_mb = c['size_bytes'] / 1024 / 1024
            bandwidth = size_mb * 2 / (c['time_ms'] / 1000) if c['time_ms'] > 0 else 0
            print(f"{i+1:>3} {size_mb:>10.2f} {c['time_ms']:>12.2f} {bandwidth:>12.1f} {c['shape']}")
        
        # computetext
        if len(comm_log) > 1:
            # text,text
            sorted_log = sorted(comm_log, key=lambda x: x['size_bytes'])
            small_msgs = sorted_log[:len(sorted_log)//2]
            large_msgs = sorted_log[len(sorted_log)//2:]
            
            avg_small_time = sum(c['time_ms'] for c in small_msgs) / len(small_msgs) if small_msgs else 0
            avg_large_time = sum(c['time_ms'] for c in large_msgs) / len(large_msgs) if large_msgs else 0
            avg_small_size = sum(c['size_bytes'] for c in small_msgs) / len(small_msgs) / 1024 / 1024 if small_msgs else 0
            avg_large_size = sum(c['size_bytes'] for c in large_msgs) / len(large_msgs) / 1024 / 1024 if large_msgs else 0
            
            print(f"\ntext: {avg_small_size:.2f} MB, {avg_small_time:.2f} ms")
            print(f"text: {avg_large_size:.2f} MB, {avg_large_time:.2f} ms")

    result_queue.put((rank, {
        'total_time': total_time,
        'comm_log': comm_log if rank == 0 else None
    }))


def main():
    print("=" * 80)
    print("textdatacommunicationtextanalysis")
    print("=" * 80)
    
    height, width = 10044, 200
    batch_size = height * width
    
    rendezvous_file = f"/tmp/crypten_large_comm_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=large_scale_comm_analysis,
                   args=(rank, world_size, result_queue, height, width))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    if 0 in results and results[0]['comm_log']:
        comm_log = results[0]['comm_log']
        total_time = results[0]['total_time']
        
        total_comm_time = sum(c['time_ms'] for c in comm_log)
        
        print("\n" + "=" * 80)
        print("text")
        print("=" * 80)
        
        non_comm_time = total_time - total_comm_time
        
        print(f"\ntime breakdown:")
        print(f"  total time: {total_time:.2f} ms")
        print(f"  communication time: {total_comm_time:.2f} ms ({total_comm_time/total_time*100:.1f}%)")
        print(f"  textcommunication time: {non_comm_time:.2f} ms ({non_comm_time/total_time*100:.1f}%)")
        
        print(f"\ncommunication overheadanalysis:")
        print(f"  communicationtext: {len(comm_log)}")
        print(f"  text: {total_comm_time/len(comm_log):.2f} ms")
        
        # estimatetext
        avg_time_per_comm = total_comm_time / len(comm_log)
        avg_size_per_comm = sum(c['size_bytes'] for c in comm_log) / len(comm_log) / 1024 / 1024
        effective_bandwidth = avg_size_per_comm * 2 / (avg_time_per_comm / 1000)
        
        print(f"  text: {avg_size_per_comm:.2f} MB")
        print(f"  text: {effective_bandwidth:.1f} MB/s")
        
        # textcommunication timeanalysis
        print(f"\ntextcommunication timetext:")
        print(f"  - Python text")
        print(f"  - text(radixtext,OTtext,ANDtext)")
        print(f"  - text")
        print(f"  - Beaver Triple generate")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
