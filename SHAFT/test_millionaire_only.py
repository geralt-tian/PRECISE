#!/usr/bin/env python3
"""
text Millionaire ReLU test
"""

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc import run_multiprocess


def millionaire_only_test():
    """texttest Millionaire ReLU"""
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    from crypten.mpc.primitives.millionaire.dealer_relu import (
        relu_millionaire_dealer,
        setup_dealer_relu_dynamic,
        get_millionaire_offline_time,
        reset_millionaire_stats
    )
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

    # textgeneratetext(textcommunicationsynchronizetext)
    DealerOTProtocolPacked._init_shared_generator()

    # text Millionaire ReLU
    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    if rank == 0:
        print("=" * 70)
        print(f"Millionaire ReLU texttest (world_size={world_size})")
        print("=" * 70)

    batch_sizes = [100, 1000, 10000]

    for batch_size in batch_sizes:
        # Party 0 textdata
        if rank == 0:
            x = torch.randn(batch_size) * 10
            expected = torch.relu(x)
        else:
            x = torch.zeros(batch_size)
            expected = None

        x_enc = crypten.cryptensor(x, src=0)

        comm.get().barrier()

        # warmup
        ot_protocol.reset_indices()
        reset_millionaire_stats()
        try:
            _ = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
        except Exception as e:
            if rank == 0:
                print(f"warmupfailed: {e}")
                import traceback
                traceback.print_exc()
            continue

        comm.get().barrier()

        # texttest
        num_runs = 3
        ot_protocol.reset_indices()
        reset_millionaire_stats()

        t0 = time.time()
        for _ in range(num_runs):
            ot_protocol.reset_indices()
            result = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
        t1 = time.time()
        total_time = (t1 - t0) / num_runs * 1000
        offline_time = get_millionaire_offline_time() / num_runs * 1000
        online_time = total_time - offline_time

        if rank == 0:
            result_plain = result.get_plain_text()
            max_error = (result_plain - expected).abs().max().item()

            print(f"\nbatch_size = {batch_size}")
            print("-" * 50)
            print(f"  total time:     {total_time:>8.3f} ms")
            print(f"  offlinetext:   {offline_time:>8.3f} ms (textgenerate)")
            print(f"  online time:   {online_time:>8.3f} ms (OT text)")
            print(f"  text:   {max_error:.6f}")


if __name__ == "__main__":
    @run_multiprocess(world_size=2)
    def run_test():
        millionaire_only_test()

    run_test()
