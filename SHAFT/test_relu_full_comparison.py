#!/usr/bin/env python3
"""
text ReLU textcomparisontest

comparison:
1. CrypTen text ReLU (text A2B text)
2. Millionaire ReLU (text OT protocol + PRZS textgenerate)
"""

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc import run_multiprocess


def full_comparison_test():
    """textcomparisontest"""
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    from crypten.mpc.primitives.millionaire.dealer_relu import (
        relu_millionaire_dealer,
        setup_dealer_relu_dynamic,
        get_millionaire_offline_time,
        reset_millionaire_stats
    )
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

    # textgeneratetext
    DealerOTProtocolPacked._init_shared_generator()

    # text Millionaire ReLU
    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    if rank == 0:
        print("=" * 70)
        print(f"ReLU textcomparison (world_size={world_size})")
        print("=" * 70)

    batch_sizes = [100, 1000, 10000]

    for batch_size in batch_sizes:
        # createtestdata
        if rank == 0:
            x = torch.randn(batch_size) * 10
            expected = torch.relu(x)
        else:
            x = torch.zeros(batch_size)
            expected = None

        x_enc = crypten.cryptensor(x, src=0)
        comm.get().barrier()

        # ========== CrypTen text ReLU ==========
        # warmup
        _ = x_enc.relu()
        _ = x_enc.relu().get_plain_text()
        comm.get().barrier()

        num_runs = 3
        t0 = time.time()
        for _ in range(num_runs):
            result_original = x_enc.relu()
        t1 = time.time()
        original_time = (t1 - t0) / num_runs * 1000

        # verify
        original_plain = result_original.get_plain_text()
        comm.get().barrier()

        # ========== Millionaire ReLU ==========
        # warmup
        ot_protocol.reset_indices()
        DealerOTProtocolPacked.reset_shared_generator()
        reset_millionaire_stats()
        _ = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
        _ = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4).get_plain_text()
        comm.get().barrier()

        # texttest
        ot_protocol.reset_indices()
        DealerOTProtocolPacked.reset_shared_generator()
        reset_millionaire_stats()

        t2 = time.time()
        for _ in range(num_runs):
            ot_protocol.reset_indices()
            DealerOTProtocolPacked.reset_shared_generator()
            result_millionaire = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
        t3 = time.time()
        millionaire_time = (t3 - t2) / num_runs * 1000

        # textofflinetext
        offline_time = get_millionaire_offline_time() / num_runs * 1000
        online_time = millionaire_time - offline_time

        # verify
        millionaire_plain = result_millionaire.get_plain_text()
        comm.get().barrier()

        if rank == 0:
            original_error = (original_plain - expected).abs().max().item()
            millionaire_error = (millionaire_plain - expected).abs().max().item()

            print(f"\nbatch_size = {batch_size}")
            print("-" * 50)
            print(f"CrypTen text ReLU:    {original_time:>8.3f} ms  (error: {original_error:.6f})")
            print(f"Millionaire ReLU:     {millionaire_time:>8.3f} ms  (error: {millionaire_error:.6f})")
            print(f"  - offline (textgenerate):  {offline_time:>8.3f} ms")
            print(f"  - online (OT text):   {online_time:>8.3f} ms")
            print(f"text: {millionaire_time / original_time:.2f}x")

    comm.get().barrier()
    if rank == 0:
        print("\n" + "=" * 70)
        print("testcomplete")
        print("=" * 70)


if __name__ == "__main__":
    @run_multiprocess(world_size=2)
    def run_test():
        full_comparison_test()

    run_test()
