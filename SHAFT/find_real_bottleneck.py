#!/usr/bin/env python3

"""
textbottleneck
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def profile_millionaire_steps(rank, world_size, result_queue, height, width):
    """detailed analysistext"""
    batch_size = height * width
    
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_profile_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31700"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction

    # text OT protocol
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    ot = get_ot_protocol()
    config = MillionaireConfig(bitwidth=64, radix_base=4)

    if rank == 0:
        print(f"\n===== textanalysis ({height}×{width} = {batch_size:,}) =====")

    # textdata
    x_share = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)

    # warmup
    comm.get().reset_communication_stats()

    # text
    timings = {}

    # 1. Radix text
    start = time.perf_counter()
    digits = extract_radix_digits(x_share, config)
    timings['radix_decompose'] = (time.perf_counter() - start) * 1000

    # 2. generaterandomtext
    start = time.perf_counter()
    num_digits = config.num_digits
    cmp_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    timings['generate_masks'] = (time.perf_counter() - start) * 1000

    # 3. OT textgenerate
    start = time.perf_counter()
    all_messages = batch_set_leaf_ot_messages(
        digits=digits.flatten().to(torch.long),
        N=config.beta_pow,
        cmp_masks=cmp_masks.flatten(),
        eq_masks=eq_masks.flatten(),
        greater_than=True
    )
    timings['ot_message_gen'] = (time.perf_counter() - start) * 1000

    # 4. OT text(includescommunication)
    selections = torch.randint(0, config.beta_pow, (num_digits * batch_size,), dtype=torch.long)

    start = time.perf_counter()
    rank = comm.get().get_rank()
    if rank == 0:
        ot_results = ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        ot_results = ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)
    timings['ot_execute'] = (time.perf_counter() - start) * 1000

    # 5. AND text(includes Beaver Triple textcommunication)
    # text AND texttestcreatetextdata(text OT result)
    cmp_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    start = time.perf_counter()
    final_cmp = and_tree_reduction(cmp_shares, eq_shares, config)
    timings['and_tree'] = (time.perf_counter() - start) * 1000

    # 6. test Beaver Triple generate
    start = time.perf_counter()
    triples = ot._generate_triple_material_dynamic(batch_size)
    timings['beaver_triple_gen'] = (time.perf_counter() - start) * 1000

    # 7. test batch_bit_and(text)
    x_test = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    y_test = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    
    start = time.perf_counter()
    _ = ot.batch_bit_and(x_test, y_test, bitwidth=1)
    timings['single_batch_and'] = (time.perf_counter() - start) * 1000

    if rank == 0:
        print(f"\ntext:")
        print("-" * 60)
        
        total = sum(timings.values())
        for name, t in sorted(timings.items(), key=lambda x: -x[1]):
            print(f"  {name:<25}: {t:>10.2f} ms ({t/total*100:>5.1f}%)")
        
        print("-" * 60)
        print(f"  {'total':<25}: {total:>10.2f} ms")
        
        # analysis batch_bit_and
        print(f"\ntext batch_bit_and analysis:")
        print(f"  text: {batch_size:,}")
        print(f"  total time: {timings['single_batch_and']:.2f} ms")
        print(f"  text: {timings['single_batch_and']/batch_size*1000:.3f} μs")
        
        # AND textanalysis
        and_tree_rounds = int(torch.log2(torch.tensor(num_digits)).item())
        print(f"\nAND textanalysis:")
        print(f"  text: {and_tree_rounds}")
        print(f"  total time: {timings['and_tree']:.2f} ms")
        print(f"  text: {timings['and_tree']/and_tree_rounds:.2f} ms")
        
        # Beaver Triple analysis
        print(f"\nBeaver Triple generateanalysis:")
        print(f"  text: {batch_size:,}")
        print(f"  generatetext: {timings['beaver_triple_gen']:.2f} ms")
        print(f"  text triple: {timings['beaver_triple_gen']/batch_size*1000:.3f} μs")

    result_queue.put((rank, timings))


def main():
    print("=" * 80)
    print("textbottleneckanalysis")
    print("=" * 80)
    
    height, width = 10044, 200
    batch_size = height * width
    
    rendezvous_file = f"/tmp/crypten_profile_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=profile_millionaire_steps,
                   args=(rank, world_size, result_queue, height, width))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    if 0 in results:
        timings = results[0]
        
        print("\n" + "=" * 80)
        print("text")
        print("=" * 80)
        
        # textbottleneck
        max_step = max(timings.items(), key=lambda x: x[1])
        total = sum(timings.values())
        
        print(f"\ntextbottleneck: {max_step[0]}")
        print(f"  text: {max_step[1]:.2f} ms ({max_step[1]/total*100:.1f}%)")
        
        # text
        compute_steps = ['radix_decompose', 'generate_masks', 'ot_message_gen']
        comm_steps = ['ot_execute', 'and_tree', 'single_batch_and']
        
        compute_time = sum(timings.get(s, 0) for s in compute_steps)
        comm_time = sum(timings.get(s, 0) for s in comm_steps)
        
        print(f"\ntext:")
        print(f"  textcompute: {compute_time:.2f} ms ({compute_time/total*100:.1f}%)")
        print(f"  textcommunication: {comm_time:.2f} ms ({comm_time/total*100:.1f}%)")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
