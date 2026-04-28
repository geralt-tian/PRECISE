#!/usr/bin/env python3
"""
text Millionaire MSB protocol
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc import MPCTensor
from crypten.mpc.primitives import ArithmeticSharedTensor

from crypten.mpc.primitives.millionaire import (
    millionaire_msb,
    register_dealer_ot,
)

from multiprocess_launcher import MultiProcessLauncher


def run_test():
    party = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    if party == 0:
        print(f"\nParty {party}/{world_size} - text millionaire_msb")

    # testtext
    test_values = [-10.0, -1.0, -0.01, 0.0, 0.01, 1.0, 10.0]

    register_dealer_ot(bitwidth=64, radix_base=4, batch_size=100)

    if party == 0:
        print(f"\n{'x':>10} | {'expectedMSB':>10} | {'share_sum':>12} | {'share_xor':>12} | {'text'}")
        print("-" * 65)

    for val in test_values:
        torch.manual_seed(42)
        x_plain = torch.tensor([val], dtype=torch.float)

        # expectedtext MSB
        expected_msb = 1 if val < 0 else 0

        # text
        x_enc = crypten.cryptensor(x_plain)
        arith_tensor = x_enc._tensor

        # text millionaire_msb
        register_dealer_ot(bitwidth=64, radix_base=4, batch_size=10)
        msb_result = millionaire_msb(arith_tensor, bitwidth=64, radix_base=4)

        # text MSB result
        msb_share = msb_result.share.item()

        # text all_gather text share
        msb_tensor = torch.tensor([msb_share], dtype=torch.long)
        all_shares = comm.get().all_gather(msb_tensor)

        share_0 = all_shares[0].item()
        share_1 = all_shares[1].item()

        # text
        share_sum = (share_0 + share_1) % 2  # textshare mod 2
        share_xor = share_0 ^ share_1  # XOR share

        status_sum = "✓" if share_sum == expected_msb else "✗"
        status_xor = "✓" if share_xor == expected_msb else "✗"

        if party == 0:
            print(f"{val:>10.4f} | {expected_msb:>10} | {share_sum:>10} {status_sum} | {share_xor:>10} {status_xor} |")


def main():
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
