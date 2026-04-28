#!/usr/bin/env python3
"""
text CrypTen text run_multiprocess text ReLU comparisontest
"""

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc import run_multiprocess


def relu_comparison_worker():
    """text ReLU comparisontest"""
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    from crypten.mpc.primitives.millionaire.dealer_relu import (
        relu_millionaire_dealer,
        setup_dealer_relu_dynamic
    )

    # text Millionaire ReLU
    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    batch_sizes = [100, 1000, 10000]

    if rank == 0:
        print("=" * 70)
        print(f"text ReLU textcomparison (world_size={world_size})")
        print("=" * 70)

    for batch_size in batch_sizes:
        # Party 0 textdata
        if rank == 0:
            x = torch.randn(batch_size) * 10
        else:
            x = torch.zeros(batch_size)

        x_enc = crypten.cryptensor(x, src=0)

        # warmup
        _ = x_enc.relu()
        ot_protocol.reset_indices()
        try:
            _ = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
        except Exception as e:
            if rank == 0:
                print(f"Millionaire ReLU warmupfailed: {e}")

        comm.get().barrier()

        # CrypTen text ReLU
        num_runs = 3
        t0 = time.time()
        for _ in range(num_runs):
            result_original = x_enc.relu()
        t1 = time.time()
        original_time = (t1 - t0) / num_runs * 1000

        comm.get().barrier()

        # Millionaire ReLU
        millionaire_time = 0
        millionaire_error = float('nan')
        try:
            t2 = time.time()
            for _ in range(num_runs):
                ot_protocol.reset_indices()
                result_millionaire = relu_millionaire_dealer(x_enc, bitwidth=64, radix_base=4)
            t3 = time.time()
            millionaire_time = (t3 - t2) / num_runs * 1000

            if rank == 0:
                millionaire_plain = result_millionaire.get_plain_text()
                expected = torch.relu(x)
                millionaire_error = (millionaire_plain - expected).abs().max().item()
        except Exception as e:
            if rank == 0:
                print(f"Millionaire ReLU failed: {e}")
                import traceback
                traceback.print_exc()

        if rank == 0:
            original_plain = result_original.get_plain_text()
            expected = torch.relu(x)
            original_error = (original_plain - expected).abs().max().item()

            print(f"\nbatch_size = {batch_size}")
            print("-" * 50)
            print(f"CrypTen text ReLU:    {original_time:>8.3f} ms  (max error: {original_error:.6f})")
            print(f"Millionaire ReLU:     {millionaire_time:>8.3f} ms  (max error: {millionaire_error:.6f})")
            if millionaire_time > 0:
                print(f"text: {millionaire_time / original_time:.2f}x")


def detailed_breakdown_worker():
    """texttime breakdown (text)"""
    rank = comm.get().get_rank()

    from crypten.mpc.primitives.millionaire.dealer_relu import (
        setup_dealer_relu_dynamic,
        get_millionaire_offline_time,
        reset_millionaire_stats
    )
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb

    ot_protocol = setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    batch_size = 10000

    if rank == 0:
        x = torch.randn(batch_size) * 10
    else:
        x = torch.zeros(batch_size)

    x_enc = crypten.cryptensor(x, src=0)

    if rank == 0:
        print("\n" + "=" * 70)
        print("texttime breakdown (text)")
        print("=" * 70)
        print(f"\nbatch_size = {batch_size}")
        print("-" * 50)

    comm.get().barrier()

    # CrypTen text ReLU text
    t0 = time.time()
    ltz_result = x_enc._ltz()
    t1 = time.time()

    t2 = time.time()
    one_minus_ltz = 1 - ltz_result
    result = x_enc * one_minus_ltz
    t3 = time.time()

    if rank == 0:
        print("\nCrypTen text ReLU text:")
        print(f"  _ltz (text A2B text):     {(t1-t0)*1000:.3f} ms")
        print(f"  text (x * sign):        {(t3-t2)*1000:.3f} ms")
        print(f"  total:                   {(t3-t0)*1000:.3f} ms")

    comm.get().barrier()

    # Millionaire ReLU text
    reset_millionaire_stats()

    arith_tensor = x_enc._tensor
    t4 = time.time()
    msb_xor = millionaire_msb(arith_tensor, bitwidth=64, radix_base=4)
    t5 = time.time()
    offline_time = get_millionaire_offline_time()
    online_time = (t5 - t4) * 1000 - offline_time * 1000

    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    t6 = time.time()
    msb_binary = BinarySharedTensor.from_shares(msb_xor.share, precision=0)
    msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1, precision=0)
    t7 = time.time()

    t8 = time.time()
    if rank == 0:
        one_share = torch.ones_like(msb_arith.share)
    else:
        one_share = torch.zeros_like(msb_arith.share)
    sign_share = one_share - msb_arith.share
    scale = x_enc.encoder.scale
    sign_scaled = sign_share * scale
    from crypten.mpc import MPCTensor
    sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
    sign_mpc.encoder = x_enc.encoder
    final_result = x_enc * sign_mpc
    t9 = time.time()

    if rank == 0:
        print("\nMillionaire ReLU text:")
        print(f"  MSB compute:")
        print(f"    - textgenerate (offline):   {offline_time*1000:.3f} ms")
        print(f"    - OT text (online):    {online_time:.3f} ms")
        print(f"    - total:              {(t5-t4)*1000:.3f} ms")
        print(f"  B2A text:               {(t7-t6)*1000:.3f} ms")
        print(f"  text (x * sign):        {(t9-t8)*1000:.3f} ms")
        total_millionaire = (t5 - t4 + t7 - t6 + t9 - t8) * 1000
        print(f"  total:                   {total_millionaire:.3f} ms")


def main_worker():
    """texttesttext"""
    relu_comparison_worker()
    detailed_breakdown_worker()


if __name__ == "__main__":
    # text CrypTen text run_multiprocess text
    @run_multiprocess(world_size=2)
    def run_test():
        main_worker()

    run_test()
