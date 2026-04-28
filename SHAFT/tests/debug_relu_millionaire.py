#!/usr/bin/env python3
"""
text Millionaire ReLU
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
    millionaire_ge_public,
    register_dealer_ot,
)

from multiprocess_launcher import MultiProcessLauncher


def run_test():
    party = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    if party == 0:
        print(f"\nParty {party}/{world_size} - text relu_millionaire")

    # textmodule
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    # testtext
    test_values = [5.0, -5.0]

    register_dealer_ot(bitwidth=64, radix_base=4, batch_size=100)

    for val in test_values:
        torch.manual_seed(42)
        x_plain = torch.tensor([val], dtype=torch.float)

        if party == 0:
            print(f"\n{'='*60}")
            print(f"test x = {val}")
            print(f"{'='*60}")

        # text
        x_enc = crypten.cryptensor(x_plain)
        arith_tensor = x_enc._tensor
        scale = x_enc.encoder.scale

        # text millionaire_msb got XOR share
        register_dealer_ot(bitwidth=64, radix_base=4, batch_size=10)
        msb_xor = millionaire_msb(arith_tensor, bitwidth=64, radix_base=4)

        if party == 0:
            print(f"\n--- millionaire_msb (XOR share) ---")
            print(f"msb_xor.share = {msb_xor.share.item()}")

        # text1: text XOR share text BinarySharedTensor,text
        msb_binary = BinarySharedTensor.from_shares(msb_xor.share)
        msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1)

        # verifytext
        msb_arith_shares = comm.get().all_gather(msb_arith.share.clone())
        msb_sum = (msb_arith_shares[0].item() + msb_arith_shares[1].item()) % (1 << 64)

        if party == 0:
            print(f"\n--- B2A text ---")
            print(f"msb_arith.share (party 0) = {msb_arith_shares[0].item()}")
            print(f"msb_arith.share (party 1) = {msb_arith_shares[1].item()}")
            print(f"msb (sum) = {msb_sum}")

        # compute sign = 1 - msb (textshare)
        if party == 0:
            one_share = torch.ones_like(msb_arith.share)
        else:
            one_share = torch.zeros_like(msb_arith.share)

        sign_share = one_share - msb_arith.share

        # verify sign
        sign_shares = comm.get().all_gather(sign_share.clone())
        sign_sum = (sign_shares[0].item() + sign_shares[1].item()) % (1 << 64)
        expected_sign = 1 if val >= 0 else 0

        if party == 0:
            print(f"\n--- sign = 1 - msb ---")
            print(f"sign (sum) = {sign_sum}")
            print(f"expected sign = {expected_sign}")

        # text
        sign_scaled = sign_share * scale
        sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
        sign_mpc.encoder = x_enc.encoder

        result = x_enc * sign_mpc
        result_revealed = result.get_plain_text().item()
        expected_relu = max(0, val)

        if party == 0:
            print(f"\n--- ReLU result ---")
            print(f"x * sign = {result_revealed}")
            print(f"expected ReLU = {expected_relu}")
            print(f"text = {abs(result_revealed - expected_relu)}")


def main():
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
