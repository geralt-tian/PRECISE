#!/usr/bin/env python3
"""
testtext ReLU correcttext
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc import MPCTensor

from crypten.mpc.primitives.millionaire import (
    Dealer,
    relu_millionaire_dealer,
    setup_dealer_relu,
)

from multiprocess_launcher import MultiProcessLauncher


def run_test():
    party = comm.get().get_rank()
    bitwidth = 64
    radix_base = 4
    batch_size = 100

    if party == 0:
        print(f"\n{'='*60}")
        print("text ReLU correcttexttest")
        print(f"{'='*60}")

    # testtext
    test_values = [-10.0, -5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 5.0, 10.0]

    if party == 0:
        print(f"\n1. texttest:")
        print(f"{'x':>10} | {'text':>10} | {'Millionaire':>12} | {'text'}")
        print("-" * 50)

    all_correct = True
    for val in test_values:
        torch.manual_seed(42)
        x_plain = torch.tensor([val], dtype=torch.float)
        x_enc = crypten.cryptensor(x_plain)
        relu_true = max(0.0, val)

        # text
        p0_material, p1_material = Dealer.generate_for_relu_packed(bitwidth, radix_base, 10)
        material = p0_material if party == 0 else p1_material
        setup_dealer_relu(material, bitwidth, radix_base)
        relu_mill = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text().item()

        error = abs(relu_mill - relu_true)
        correct = error < 0.01
        if not correct:
            all_correct = False
        status = "✓" if correct else "✗"

        if party == 0:
            print(f"{val:>10.4f} | {relu_true:>10.4f} | {relu_mill:>12.4f} | {status}")

    if party == 0:
        print("-" * 50)
        print(f"texttest: {'textpassed ✓' if all_correct else 'texterror ✗'}")

    # testtext
    if party == 0:
        print(f"\n2. texttest (batch_size={batch_size}):")

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10
    relu_true = torch.relu(x_plain)

    x_enc = crypten.cryptensor(x_plain)

    # text
    p0_material, p1_material = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    material = p0_material if party == 0 else p1_material
    setup_dealer_relu(material, bitwidth, radix_base)
    relu_mill = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text()

    error_mill = (relu_mill - relu_true).abs()

    if party == 0:
        print(f"  text: {error_mill.max():.6f}")
        print(f"  text: {error_mill.mean():.6f}")

        sign_correct = ((relu_mill > 0) == (relu_true > 0)).float().mean()
        print(f"  textcorrecttext: {sign_correct*100:.2f}%")

        batch_ok = error_mill.max() < 0.1 and sign_correct > 0.99
        print(f"  texttest: {'passed ✓' if batch_ok else 'failed ✗'}")

    # textrandomtest
    large_batch = 1000
    num_rounds = 10
    if party == 0:
        print(f"\n3. textrandomtest ({num_rounds} text x {large_batch} text = {num_rounds * large_batch} text):")

    total_correct = 0
    total_samples = 0
    max_error_all = 0.0
    total_error = 0.0

    for round_idx in range(num_rounds):
        torch.manual_seed(round_idx * 1000 + 123)
        x_plain = torch.randn(large_batch) * 100  # largertext [-300, 300]
        relu_true = torch.relu(x_plain)

        x_enc = crypten.cryptensor(x_plain)

        p0_mat, p1_mat = Dealer.generate_for_relu_packed(bitwidth, radix_base, large_batch)
        mat = p0_mat if party == 0 else p1_mat
        setup_dealer_relu(mat, bitwidth, radix_base)
        relu_mill = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text()

        error = (relu_mill - relu_true).abs()
        sign_match = ((relu_mill > 0) == (relu_true > 0))

        total_correct += sign_match.sum().item()
        total_samples += large_batch
        max_error_all = max(max_error_all, error.max().item())
        total_error += error.sum().item()

        if party == 0:
            print(f"  text {round_idx + 1}: textcorrect {sign_match.sum().item()}/{large_batch}, text {error.max():.6f}")

    if party == 0:
        accuracy = total_correct / total_samples * 100
        avg_error = total_error / total_samples
        print(f"\n  total: {total_correct}/{total_samples} ({accuracy:.2f}%)")
        print(f"  text: {max_error_all:.6f}")
        print(f"  text: {avg_error:.6f}")
        print(f"  texttest: {'passed ✓' if accuracy > 99.9 else 'failed ✗'}")

    if party == 0:
        print(f"\n{'='*60}")
        print("testcomplete")
        print(f"{'='*60}")


def main():
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
