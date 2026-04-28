#!/usr/bin/env python3

"""
detailed analysis CUDA optimizationtext Millionaire ReLU textdistribution
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def analyze_cuda_breakdown(rank, world_size, result_queue, height, width):
    """detailed analysis CUDA textdistribution"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_analyze_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31800"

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
        print(f"\n{'='*70}")
        print(f"CUDA Millionaire textanalysis ({height}×{width} = {batch_size:,})")
        print(f"{'='*70}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # textdata
    x_share = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    num_digits = config.num_digits

    # warmup
    cuda_ot.reset_indices()
    _ = extract_radix_digits(x_share[:1000], config)
    torch.cuda.synchronize()

    timings = {}
    sub_timings = {}

    # ========== 1. Radix text ==========
    cuda_ot.reset_indices()

    start = time.perf_counter()
    digits = extract_radix_digits(x_share, config)
    timings['1_radix_decompose'] = (time.perf_counter() - start) * 1000

    # ========== 2. OT textgenerate ==========
    start = time.perf_counter()
    cmp_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    sub_timings['2a_random_masks'] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    eq_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    sub_timings['2b_random_eq_masks'] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    all_messages = batch_set_leaf_ot_messages(
        digits=digits.flatten().to(torch.long),
        N=config.beta_pow,
        cmp_masks=cmp_masks.flatten(),
        eq_masks=eq_masks.flatten(),
        greater_than=True
    )
    sub_timings['2c_set_ot_messages'] = (time.perf_counter() - start) * 1000

    timings['2_ot_message_gen'] = sub_timings['2a_random_masks'] + sub_timings['2b_random_eq_masks'] + sub_timings['2c_set_ot_messages']

    # ========== 3. OT text ==========
    selections = torch.randint(0, config.beta_pow, (num_digits * batch_size,), dtype=torch.long)

    # resettext
    cuda_ot.reset_indices()
    cuda_ot.offline_time = 0
    cuda_ot.compute_time = 0
    cuda_ot.transfer_time = 0

    start = time.perf_counter()
    if rank == 0:
        ot_results = cuda_ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        ot_results = cuda_ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)
    timings['3_ot_execute'] = (time.perf_counter() - start) * 1000

    # OT text
    sub_timings['3a_ot_random_gen'] = cuda_ot.offline_time * 1000
    sub_timings['3b_ot_compute'] = cuda_ot.compute_time * 1000
    sub_timings['3c_ot_transfer'] = cuda_ot.transfer_time * 1000
    sub_timings['3d_ot_comm'] = timings['3_ot_execute'] - sub_timings['3a_ot_random_gen'] - sub_timings['3b_ot_compute'] - sub_timings['3c_ot_transfer']

    # ========== 4. AND text ==========
    cmp_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    # resettext
    cuda_ot.reset_indices()
    cuda_ot.offline_time = 0
    cuda_ot.compute_time = 0
    cuda_ot.transfer_time = 0

    start = time.perf_counter()
    final_cmp = and_tree_reduction(cmp_shares, eq_shares, config)
    timings['4_and_tree'] = (time.perf_counter() - start) * 1000

    # AND text
    sub_timings['4a_and_random_gen'] = cuda_ot.offline_time * 1000
    sub_timings['4b_and_compute'] = cuda_ot.compute_time * 1000
    sub_timings['4c_and_transfer'] = cuda_ot.transfer_time * 1000
    sub_timings['4d_and_comm'] = timings['4_and_tree'] - sub_timings['4a_and_random_gen'] - sub_timings['4b_and_compute'] - sub_timings['4c_and_transfer']

    if rank == 0:
        total = sum(timings.values())

        print(f"\n{'='*70}")
        print("text")
        print(f"{'='*70}")
        for name, t in sorted(timings.items()):
            print(f"  {name:<25}: {t:>10.2f} ms ({t/total*100:>5.1f}%)")
        print(f"  {'-'*50}")
        print(f"  {'total':<25}: {total:>10.2f} ms")

        print(f"\n{'='*70}")
        print("text")
        print(f"{'='*70}")

        print(f"\n[OT textgenerate] total: {timings['2_ot_message_gen']:.2f} ms")
        for name, t in sorted(sub_timings.items()):
            if name.startswith('2'):
                print(f"    {name}: {t:.2f} ms")

        print(f"\n[OT text] total: {timings['3_ot_execute']:.2f} ms")
        for name, t in sorted(sub_timings.items()):
            if name.startswith('3'):
                print(f"    {name}: {t:.2f} ms")

        print(f"\n[AND text] total: {timings['4_and_tree']:.2f} ms")
        for name, t in sorted(sub_timings.items()):
            if name.startswith('4'):
                print(f"    {name}: {t:.2f} ms")

        # text
        print(f"\n{'='*70}")
        print("text")
        print(f"{'='*70}")

        random_gen = sub_timings['3a_ot_random_gen'] + sub_timings['4a_and_random_gen']
        compute = sub_timings['3b_ot_compute'] + sub_timings['4b_and_compute']
        transfer = sub_timings['3c_ot_transfer'] + sub_timings['4c_and_transfer']
        comm_time = sub_timings['3d_ot_comm'] + sub_timings['4d_and_comm']
        msg_gen = timings['2_ot_message_gen']
        radix = timings['1_radix_decompose']

        print(f"  random generation (GPU):     {random_gen:>10.2f} ms ({random_gen/total*100:>5.1f}%)")
        print(f"  GPU compute:            {compute:>10.2f} ms ({compute/total*100:>5.1f}%)")
        print(f"  GPU-CPU text:        {transfer:>10.2f} ms ({transfer/total*100:>5.1f}%)")
        print(f"  textcommunication:            {comm_time:>10.2f} ms ({comm_time/total*100:>5.1f}%)")
        print(f"  OT textgenerate:         {msg_gen:>10.2f} ms ({msg_gen/total*100:>5.1f}%)")
        print(f"  Radix text:          {radix:>10.2f} ms ({radix/total*100:>5.1f}%)")
        print(f"  {'-'*50}")
        print(f"  total:                {total:>10.2f} ms")

    result_queue.put((rank, {'timings': timings, 'sub_timings': sub_timings}))


def run_test(height, width):
    """runtest"""
    batch_size = height * width

    # cleanup
    path = f"/tmp/crypten_analyze_{batch_size}"
    if os.path.exists(path):
        os.remove(path)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=analyze_cuda_breakdown, args=(rank, world_size, result_queue, height, width))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)

    height, width = 10044, 200
    run_test(height, width)
