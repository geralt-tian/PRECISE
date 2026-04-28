#!/usr/bin/env python3
"""
test ReLU text
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc.primitives.millionaire import Dealer, setup_dealer_relu
from multiprocess_launcher import MultiProcessLauncher


def run():
    party = comm.get().get_rank()
    batch_size = 100
    bitwidth = 64
    radix_base = 4

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10
    expected = torch.relu(x_plain)

    if party == 0:
        print("=" * 60)
        print("ReLU texttest")
        print("=" * 60)

    # ===== test 1: text ReLU =====
    x_enc = crypten.cryptensor(x_plain)
    result_orig = x_enc.relu(method="original")
    result_orig_plain = result_orig.get_plain_text()

    if party == 0:
        max_err = (result_orig_plain - expected).abs().max().item()
        print(f"\n[text ReLU] method='original'")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓ passed' if max_err < 0.001 else '✗ failed'}")

    # ===== test 2: Millionaire ReLU =====
    # text Dealer text
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1
    setup_dealer_relu(mat, bitwidth, radix_base)

    x_enc = crypten.cryptensor(x_plain)
    result_mill = x_enc.relu(method="millionaire")
    result_mill_plain = result_mill.get_plain_text()

    if party == 0:
        max_err = (result_mill_plain - expected).abs().max().item()
        print(f"\n[Millionaire ReLU] method='millionaire'")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓ passed' if max_err < 0.001 else '✗ failed'}")

    # ===== test 3: textparameters (text) =====
    x_enc = crypten.cryptensor(x_plain)
    result_default = x_enc.relu()  # textparameters
    result_default_plain = result_default.get_plain_text()

    if party == 0:
        max_err = (result_default_plain - expected).abs().max().item()
        print(f"\n[text ReLU] relu() textparameters")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓ passed' if max_err < 0.001 else '✗ failed'}")

        print("\n" + "=" * 60)
        print("testcomplete")
        print("=" * 60)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
