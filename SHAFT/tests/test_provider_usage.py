#!/usr/bin/env python3
"""
test DealerProvider textcorrecttext
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc.primitives.millionaire import Dealer, relu_millionaire_dealer, setup_dealer_relu
from crypten.mpc.primitives.millionaire.dealer_provider import DealerProvider
from multiprocess_launcher import MultiProcessLauncher


def run():
    party = comm.get().get_rank()
    batch_size = 100
    bitwidth = 64
    radix_base = 4

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    # generatetext
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1

    # textprotocol
    setup_dealer_relu(mat, bitwidth, radix_base)

    # text provider textcorrecttext
    import crypten.mpc as mpc
    from crypten.config import cfg

    if party == 0:
        print(f"text provider: {cfg.mpc.provider}")
        print(f"Provider text: {type(mpc.get_default_provider())}")

        provider = mpc.get_default_provider()
        if isinstance(provider, DealerProvider):
            print("✓ DealerProvider textcorrecttext")
            print(f"  B2A text: {provider.rA.numel() if provider.rA is not None else 0}")
            print(f"  text: {provider.mul_a.numel() if provider.mul_a is not None else 0}")
        else:
            print("✗ text DealerProvider")

    # test ReLU
    x_enc = crypten.cryptensor(x_plain)
    result = relu_millionaire_dealer(x_enc, bitwidth, radix_base)

    # text
    if party == 0:
        provider = mpc.get_default_provider()
        if isinstance(provider, DealerProvider):
            print(f"\ntext:")
            print(f"  B2A text: {provider.b2a_idx}")
            print(f"  text: {provider.mul_idx}")

            if provider.b2a_idx > 0:
                print("✓ B2A text")
            else:
                print("✗ B2A text")

            if provider.mul_idx > 0:
                print("✓ text")
            else:
                print("✗ text")


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
