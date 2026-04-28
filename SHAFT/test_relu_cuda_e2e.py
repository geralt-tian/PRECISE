#!/usr/bin/env python3

"""
test CUDA optimizationtext Millionaire ReLU
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def test_relu_cuda(rank, world_size, result_queue, height, width):
    """test CUDA optimizationtext ReLU"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_relu_cuda_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "32000"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic

    # text CUDA optimization
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=True)

    # textdata
    if rank == 0:
        plain_values = torch.randn(height, width)
    else:
        plain_values = torch.zeros(height, width)

    x = crypten.cryptensor(plain_values, precision=16)

    # warmup
    _ = x.relu(method="millionaire")

    # texttest
    times = []
    for i in range(3):
        if rank == 0:
            plain_values = torch.randn(height, width)
        else:
            plain_values = torch.zeros(height, width)
        x = crypten.cryptensor(plain_values, precision=16)

        start = time.perf_counter()
        result = x.relu(method="millionaire")
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        if rank == 0:
            print(f"  CUDA ReLU #{i+1}: {elapsed:.2f} ms")

    avg_time = sum(times) / len(times)

    # verifycorrecttext
    if rank == 0:
        test_values = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0])
    else:
        test_values = torch.zeros(5)
    x_test = crypten.cryptensor(test_values, precision=16)
    relu_result = x_test.relu(method="millionaire").get_plain_text()
    expected = torch.tensor([0.0, 0.0, 0.0, 1.0, 100.0])
    correct = torch.allclose(relu_result, expected, atol=0.1)

    if rank == 0:
        print(f"\n  text: {avg_time:.2f} ms")
        print(f"  correcttext: {'PASS' if correct else 'FAIL'}")

    result_queue.put((rank, {'avg_time': avg_time, 'correct': correct}))


def test_relu_cpu(rank, world_size, result_queue, height, width):
    """test CPU text ReLU"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_relu_cpu_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "32001"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic

    # text CPU text
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=False)

    # textdata
    if rank == 0:
        plain_values = torch.randn(height, width)
    else:
        plain_values = torch.zeros(height, width)

    x = crypten.cryptensor(plain_values, precision=16)

    # warmup
    _ = x.relu(method="millionaire")

    # texttest
    times = []
    for i in range(3):
        if rank == 0:
            plain_values = torch.randn(height, width)
        else:
            plain_values = torch.zeros(height, width)
        x = crypten.cryptensor(plain_values, precision=16)

        start = time.perf_counter()
        result = x.relu(method="millionaire")
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        if rank == 0:
            print(f"  CPU ReLU #{i+1}: {elapsed:.2f} ms")

    avg_time = sum(times) / len(times)

    if rank == 0:
        print(f"\n  text: {avg_time:.2f} ms")

    result_queue.put((rank, {'avg_time': avg_time}))


def run_test(test_func, height, width, name):
    """runtest"""
    batch_size = height * width

    # cleanup
    for suffix in ['cuda', 'cpu']:
        path = f"/tmp/crypten_relu_{suffix}_{batch_size}"
        if os.path.exists(path):
            os.remove(path)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=test_func, args=(rank, world_size, result_queue, height, width))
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
    print("=" * 80)
    print("CUDA optimization Millionaire ReLU texttest")
    print("=" * 80)

    height, width = 10044, 200
    batch_size = height * width

    print(f"\ntesttext: {height} × {width} = {batch_size:,}")

    # CPU test
    print("\n" + "-" * 40)
    print("CPU text:")
    print("-" * 40)
    cpu_results = run_test(test_relu_cpu, height, width, "CPU")

    # CUDA test
    print("\n" + "-" * 40)
    print("CUDA text:")
    print("-" * 40)
    cuda_results = run_test(test_relu_cuda, height, width, "CUDA")

    # comparison
    if 0 in cpu_results and 0 in cuda_results:
        cpu_time = cpu_results[0]['avg_time']
        cuda_time = cuda_results[0]['avg_time']

        print("\n" + "=" * 80)
        print("comparisonresult")
        print("=" * 80)
        print(f"\n  CPU ReLU:  {cpu_time:.2f} ms")
        print(f"  CUDA ReLU: {cuda_time:.2f} ms")
        print(f"  speedup:    {cpu_time/cuda_time:.2f}x")
        print(f"  text:  {cpu_time - cuda_time:.2f} ms")

        if cuda_results[0].get('correct', True):
            print("\n  ✓ correcttextverifypassed")
        else:
            print("\n  ✗ correcttextverifyfailed!")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
