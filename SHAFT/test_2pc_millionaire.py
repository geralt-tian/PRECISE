#!/usr/bin/env python3

"""
text 2PC texttest Millionaire ReLU

text:
  text 0: python test_2pc_millionaire.py --rank 0 --master_addr <IP> --master_port 29500
  text 1: python test_2pc_millionaire.py --rank 1 --master_addr <IP> --master_port 29500

text:
  text 1: python test_2pc_millionaire.py --rank 0 --master_addr 127.0.0.1 --master_port 29500
  text 2: python test_2pc_millionaire.py --rank 1 --master_addr 127.0.0.1 --master_port 29500
"""

import os
import sys
import time
import argparse
import torch


def run_test(rank, world_size, master_addr, master_port, height, width, use_cuda):
    """run 2PC test"""
    batch_size = height * width

    # text
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    import crypten
    import crypten.communicator as comm
    from crypten import cfg

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction

    config = MillionaireConfig(bitwidth=64, radix_base=4)

    # text OT protocol
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=use_cuda)
    ot = get_ot_protocol()

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"2PC Millionaire test ({height}×{width} = {batch_size:,})")
        print(f"{'='*70}")
        print(f"Master: {master_addr}:{master_port}")
        print(f"CUDA: {use_cuda and torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    # synchronize
    comm.get().barrier()

    # textdata
    x_share = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    num_digits = config.num_digits

    # warmup
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    _ = extract_radix_digits(x_share[:1000], config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    if rank == 0:
        print(f"\nstarttest...")

    timings = {}
    sub_timings = {}

    # ========== 1. Radix text ==========
    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()

    comm.get().barrier()
    start = time.perf_counter()
    digits = extract_radix_digits(x_share, config)
    timings['1_radix_decompose'] = (time.perf_counter() - start) * 1000

    # ========== 2. OT textgenerate ==========
    comm.get().barrier()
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
    timings['2_ot_message_gen'] = (time.perf_counter() - start) * 1000

    # ========== 3. OT text ==========
    selections = torch.randint(0, config.beta_pow, (num_digits * batch_size,), dtype=torch.long)

    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    if hasattr(ot, 'offline_time'):
        ot.offline_time = 0
        ot.compute_time = 0
        ot.transfer_time = 0

    comm.get().barrier()
    start = time.perf_counter()
    if rank == 0:
        ot_results = ot.batch_one_out_of_n_ot(all_messages, None, config.beta_pow, 2, is_sender=True)
    else:
        ot_results = ot.batch_one_out_of_n_ot(None, selections, config.beta_pow, 2, is_sender=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings['3_ot_execute'] = (time.perf_counter() - start) * 1000

    # OT text
    if hasattr(ot, 'offline_time'):
        sub_timings['3a_ot_random_gen'] = ot.offline_time * 1000
        sub_timings['3b_ot_compute'] = ot.compute_time * 1000
        sub_timings['3c_ot_transfer'] = ot.transfer_time * 1000
        sub_timings['3d_ot_comm'] = timings['3_ot_execute'] - sub_timings['3a_ot_random_gen'] - sub_timings['3b_ot_compute'] - sub_timings['3c_ot_transfer']

    # ========== 4. AND text ==========
    cmp_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
    eq_shares = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

    if hasattr(ot, 'reset_indices'):
        ot.reset_indices()
    if hasattr(ot, 'offline_time'):
        ot.offline_time = 0
        ot.compute_time = 0
        ot.transfer_time = 0

    comm.get().barrier()
    start = time.perf_counter()
    final_cmp = and_tree_reduction(cmp_shares, eq_shares, config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings['4_and_tree'] = (time.perf_counter() - start) * 1000

    if hasattr(ot, 'offline_time'):
        sub_timings['4a_and_random_gen'] = ot.offline_time * 1000
        sub_timings['4b_and_compute'] = ot.compute_time * 1000
        sub_timings['4c_and_transfer'] = ot.transfer_time * 1000
        sub_timings['4d_and_comm'] = timings['4_and_tree'] - sub_timings['4a_and_random_gen'] - sub_timings['4b_and_compute'] - sub_timings['4c_and_transfer']

    # outputresult
    if rank == 0:
        total = sum(timings.values())

        print(f"\n{'='*70}")
        print("text")
        print(f"{'='*70}")
        for name, t in sorted(timings.items()):
            print(f"  {name:<25}: {t:>10.2f} ms ({t/total*100:>5.1f}%)")
        print(f"  {'-'*50}")
        print(f"  {'total':<25}: {total:>10.2f} ms")

        if sub_timings:
            print(f"\n{'='*70}")
            print("text")
            print(f"{'='*70}")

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

            random_gen = sub_timings.get('3a_ot_random_gen', 0) + sub_timings.get('4a_and_random_gen', 0)
            compute = sub_timings.get('3b_ot_compute', 0) + sub_timings.get('4b_and_compute', 0)
            transfer = sub_timings.get('3c_ot_transfer', 0) + sub_timings.get('4c_and_transfer', 0)
            comm_time = sub_timings.get('3d_ot_comm', 0) + sub_timings.get('4d_and_comm', 0)
            msg_gen = timings['2_ot_message_gen']
            radix = timings['1_radix_decompose']

            print(f"  random generation:           {random_gen:>10.2f} ms ({random_gen/total*100:>5.1f}%)")
            print(f"  GPU/CPU compute:         {compute:>10.2f} ms ({compute/total*100:>5.1f}%)")
            print(f"  GPU-CPU text:         {transfer:>10.2f} ms ({transfer/total*100:>5.1f}%)")
            print(f"  textcommunication:             {comm_time:>10.2f} ms ({comm_time/total*100:>5.1f}%)")
            print(f"  OT textgenerate:          {msg_gen:>10.2f} ms ({msg_gen/total*100:>5.1f}%)")
            print(f"  Radix text:           {radix:>10.2f} ms ({radix/total*100:>5.1f}%)")

    # synchronizetext
    comm.get().barrier()
    if rank == 0:
        print(f"\ntestcomplete")


def main():
    parser = argparse.ArgumentParser(description='2PC Millionaire test')
    parser.add_argument('--rank', type=int, required=True, help='text rank (0 text 1)')
    parser.add_argument('--master_addr', type=str, default='127.0.0.1', help='Master text IP text')
    parser.add_argument('--master_port', type=int, default=29500, help='Master text')
    parser.add_argument('--height', type=int, default=10044, help='datatext')
    parser.add_argument('--width', type=int, default=200, help='datatext')
    parser.add_argument('--use_cuda', action='store_true', help='text CUDA text')

    args = parser.parse_args()

    run_test(
        rank=args.rank,
        world_size=2,
        master_addr=args.master_addr,
        master_port=args.master_port,
        height=args.height,
        width=args.width,
        use_cuda=args.use_cuda
    )


if __name__ == "__main__":
    main()
