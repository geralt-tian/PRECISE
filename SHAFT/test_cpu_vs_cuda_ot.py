#!/usr/bin/env python3

"""
comparisontest:text CPU OT vs CUDA optimization OT
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def test_cuda_ot(rank, world_size, result_queue, height, width):
    """test CUDA optimizationtext OT"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_cuda_ot_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31900"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_ot_cuda import DealerOTProtocolCUDA
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction

    config = MillionaireConfig(bitwidth=64, radix_base=4)

    # text CUDA OT
    cuda_ot = DealerOTProtocolCUDA(bitwidth=64, radix_base=4, shared_seed=12345)
    register_ot_protocol(cuda_ot)

    if rank == 0:
        print(f"\n===== CUDA OT test ({height}×{width} = {batch_size:,}) =====")
        print(f"CUDA text: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    # textdata
    x_share = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    num_digits = config.num_digits

    # warmup
    cuda_ot.reset_indices()
    digits = extract_radix_digits(x_share[:1000], config)
    cmp_masks = torch.randint(0, 2, (num_digits, 1000), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (num_digits, 1000), dtype=torch.uint8)

    all_messages = batch_set_leaf_ot_messages(
        digits=digits.flatten().to(torch.long),
        N=config.beta_pow,
        cmp_masks=cmp_masks.flatten(),
        eq_masks=eq_masks.flatten(),
        greater_than=True
    )

    selections = torch.randint(0, config.beta_pow, (num_digits * 1000,), dtype=torch.long)
    if rank == 0:
        _ = cuda_ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        _ = cuda_ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)

    # texttest
    cuda_ot.reset_indices()
    timings = {}

    # 1. Radix text
    start = time.perf_counter()
    digits = extract_radix_digits(x_share, config)
    timings['radix_decompose'] = (time.perf_counter() - start) * 1000

    # 2. generate OT text
    start = time.perf_counter()
    cmp_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    all_messages = batch_set_leaf_ot_messages(
        digits=digits.flatten().to(torch.long),
        N=config.beta_pow,
        cmp_masks=cmp_masks.flatten(),
        eq_masks=eq_masks.flatten(),
        greater_than=True
    )
    timings['ot_message_gen'] = (time.perf_counter() - start) * 1000

    # 3. OT text
    selections = torch.randint(0, config.beta_pow, (num_digits * batch_size,), dtype=torch.long)

    start = time.perf_counter()
    if rank == 0:
        ot_results = cuda_ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        ot_results = cuda_ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)
    timings['ot_execute'] = (time.perf_counter() - start) * 1000

    # 4. AND text
    cmp_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    start = time.perf_counter()
    final_cmp = and_tree_reduction(cmp_shares, eq_shares, config)
    timings['and_tree'] = (time.perf_counter() - start) * 1000

    # text CUDA text
    cuda_stats = cuda_ot.get_timing_stats()

    if rank == 0:
        print(f"\ntext:")
        print("-" * 60)
        total = sum(timings.values())
        for name, t in sorted(timings.items(), key=lambda x: -x[1]):
            print(f"  {name:<25}: {t:>10.2f} ms ({t/total*100:>5.1f}%)")
        print("-" * 60)
        print(f"  {'total':<25}: {total:>10.2f} ms")

        print(f"\nCUDA OT text:")
        print(f"  random generation(GPU): {cuda_stats['offline_time']:.2f} ms")
        print(f"  GPU compute: {cuda_stats['compute_time']:.2f} ms")
        print(f"  GPU-CPU text: {cuda_stats['transfer_time']:.2f} ms")

    result_queue.put((rank, {
        'timings': timings,
        'cuda_stats': cuda_stats
    }))


def test_cpu_ot(rank, world_size, result_queue, height, width):
    """testtext CPU OT"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_cpu_ot_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31901"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction

    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    ot = get_ot_protocol()
    config = MillionaireConfig(bitwidth=64, radix_base=4)

    if rank == 0:
        print(f"\n===== CPU OT test ({height}×{width} = {batch_size:,}) =====")

    # textdata
    x_share = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    num_digits = config.num_digits

    # warmup
    ot.reset_indices()

    # texttest
    timings = {}

    # 1. Radix text
    start = time.perf_counter()
    digits = extract_radix_digits(x_share, config)
    timings['radix_decompose'] = (time.perf_counter() - start) * 1000

    # 2. generate OT text
    start = time.perf_counter()
    cmp_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    all_messages = batch_set_leaf_ot_messages(
        digits=digits.flatten().to(torch.long),
        N=config.beta_pow,
        cmp_masks=cmp_masks.flatten(),
        eq_masks=eq_masks.flatten(),
        greater_than=True
    )
    timings['ot_message_gen'] = (time.perf_counter() - start) * 1000

    # 3. OT text
    selections = torch.randint(0, config.beta_pow, (num_digits * batch_size,), dtype=torch.long)

    start = time.perf_counter()
    if rank == 0:
        ot_results = ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        ot_results = ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)
    timings['ot_execute'] = (time.perf_counter() - start) * 1000

    # 4. AND text
    cmp_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    start = time.perf_counter()
    final_cmp = and_tree_reduction(cmp_shares, eq_shares, config)
    timings['and_tree'] = (time.perf_counter() - start) * 1000

    if rank == 0:
        print(f"\ntext:")
        print("-" * 60)
        total = sum(timings.values())
        for name, t in sorted(timings.items(), key=lambda x: -x[1]):
            print(f"  {name:<25}: {t:>10.2f} ms ({t/total*100:>5.1f}%)")
        print("-" * 60)
        print(f"  {'total':<25}: {total:>10.2f} ms")

    result_queue.put((rank, {'timings': timings}))


def run_test(test_func, height, width, name):
    """runtest"""
    batch_size = height * width

    # cleanup rendezvous text
    for suffix in ['cuda', 'cpu']:
        path = f"/tmp/crypten_{suffix}_ot_{batch_size}"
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
    print("CPU OT vs CUDA OT comparisontest")
    print("=" * 80)

    height, width = 10044, 200

    # test CPU text
    cpu_results = run_test(test_cpu_ot, height, width, "CPU")

    # test CUDA text
    cuda_results = run_test(test_cuda_ot, height, width, "CUDA")

    # comparison
    if 0 in cpu_results and 0 in cuda_results:
        cpu_timings = cpu_results[0]['timings']
        cuda_timings = cuda_results[0]['timings']

        print("\n" + "=" * 80)
        print("comparisonresult")
        print("=" * 80)

        print(f"\n{'text':<25} {'CPU (ms)':<15} {'CUDA (ms)':<15} {'speedup'}")
        print("-" * 70)

        cpu_total = sum(cpu_timings.values())
        cuda_total = sum(cuda_timings.values())

        for step in ['ot_execute', 'and_tree', 'ot_message_gen', 'radix_decompose']:
            cpu_t = cpu_timings.get(step, 0)
            cuda_t = cuda_timings.get(step, 0)
            speedup = cpu_t / cuda_t if cuda_t > 0 else 0
            print(f"{step:<25} {cpu_t:<15.2f} {cuda_t:<15.2f} {speedup:.2f}x")

        print("-" * 70)
        print(f"{'total':<25} {cpu_total:<15.2f} {cuda_total:<15.2f} {cpu_total/cuda_total:.2f}x")

        # CUDA text
        if 'cuda_stats' in cuda_results[0]:
            stats = cuda_results[0]['cuda_stats']
            print(f"\nCUDA text:")
            print(f"  random generation(GPU): {stats['offline_time']:.2f} ms")
            print(f"  GPU compute: {stats['compute_time']:.2f} ms")
            print(f"  GPU-CPU text: {stats['transfer_time']:.2f} ms")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
