#!/usr/bin/env python3
"""textFouriertext"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import math
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("texttest: text abs_x < 4 textcomparisontextprecision")
        print("=" * 70)

    # testtext
    test_values = torch.tensor([
        -4.5, -4.2, -4.1, -4.05, -4.01, -4.001, -4.0001,
        -4.0, -3.9999, -3.999, -3.99, -3.95, -3.9, -3.8, -3.5, -3.0
    ])

    y_true = torch.nn.functional.gelu(test_values, approximate="none")

    # textruntextrandomtext
    for run in range(3):
        x_enc = crypten.cryptensor(test_values)
        y_enc = x_enc.gelu(approximate="none")
        y_result = y_enc.get_plain_text()

        if crypten.comm.get().get_rank() == 0:
            print(f"\nrun {run+1}:")
            print(f"{'x':>10} | {'text':>12} | {'2PCresult':>12} | {'text':>12} | text")
            print("-" * 70)
            for i, x_val in enumerate(test_values):
                err = y_result[i].item() - y_true[i].item()
                # text
                if (y_result[i].item() > 0 and y_true[i].item() < 0) or (y_result[i].item() < 0 and y_true[i].item() > 0):
                    status = "text!"
                elif abs(err) > 0.01:
                    status = "text"
                else:
                    status = "text"
                print(f"{x_val.item():>10.4f} | {y_true[i].item():>12.6f} | {y_result[i].item():>12.6f} | {err:>12.6f} | {status}")

    # text abs_x < width comparisontext
    if crypten.comm.get().get_rank() == 0:
        print("\n" + "=" * 70)
        print("texttestMPCcomparisontext: abs_x < 4")
        print("=" * 70)

    abs_test_values = torch.tensor([3.8, 3.9, 3.95, 3.99, 3.999, 4.0, 4.001, 4.01, 4.1])
    for run in range(3):
        abs_enc = crypten.cryptensor(abs_test_values)
        comparison = abs_enc.lt(4.0)
        comparison_result = comparison.get_plain_text()

        if crypten.comm.get().get_rank() == 0:
            print(f"\nrun {run+1}:")
            print(f"{'abs_x':>10} | {'abs_x < 4 (expected)':>20} | {'MPC result':>15}")
            print("-" * 50)
            for i, val in enumerate(abs_test_values):
                expected = 1.0 if val.item() < 4.0 else 0.0
                result = comparison_result[i].item()
                match = "✓" if abs(expected - result) < 0.1 else "✗"
                print(f"{val.item():>10.4f} | {expected:>20.1f} | {result:>15.4f} {match}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
