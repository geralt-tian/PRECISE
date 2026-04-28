#!/usr/bin/env python3
"""
test ReLU text - passedconfigurationtextparameters
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.config import cfg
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

    # text Dealer text(Millionaire text)
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1
    setup_dealer_relu(mat, bitwidth, radix_base)

    # ===== test 1: textconfiguration (original) =====
    if party == 0:
        print(f"\ntextconfiguration: cfg.functions.relu_method = '{cfg.functions.relu_method}'")

    x_enc = crypten.cryptensor(x_plain)
    result = x_enc.relu()  # textconfiguration
    result_plain = result.get_plain_text()

    if party == 0:
        max_err = (result_plain - expected).abs().max().item()
        print(f"\n[test1] text relu()")
        print(f"  text: {cfg.functions.relu_method}")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓' if max_err < 0.001 else '✗'}")

    # ===== test 2: textconfigurationtext millionaire =====
    cfg.functions.relu_method = "millionaire"

    if party == 0:
        print(f"\ntextconfiguration: cfg.functions.relu_method = '{cfg.functions.relu_method}'")

    # textgeneratetext
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1
    setup_dealer_relu(mat, bitwidth, radix_base)

    x_enc = crypten.cryptensor(x_plain)
    result = x_enc.relu()  # textconfiguration(millionaire)
    result_plain = result.get_plain_text()

    if party == 0:
        max_err = (result_plain - expected).abs().max().item()
        print(f"\n[test2] configurationtext relu()")
        print(f"  text: millionaire")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓' if max_err < 0.001 else '✗'}")

    # ===== test 3: parameterstextconfiguration =====
    x_enc = crypten.cryptensor(x_plain)
    result = x_enc.relu(method="original")  # parameterstextconfiguration
    result_plain = result.get_plain_text()

    if party == 0:
        max_err = (result_plain - expected).abs().max().item()
        print(f"\n[test3] parameterstext: relu(method='original')")
        print(f"  configurationtext: {cfg.functions.relu_method}")
        print(f"  text: original (parameterstext)")
        print(f"  text: {max_err:.6f}")
        print(f"  text: {'✓' if max_err < 0.001 else '✗'}")

    # textconfiguration
    cfg.functions.relu_method = "original"

    if party == 0:
        print("\n" + "=" * 60)
        print("testcomplete")
        print("=" * 60)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
