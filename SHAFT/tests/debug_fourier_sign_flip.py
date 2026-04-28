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

    # testtext x = -0.52
    test_x = torch.tensor([-0.52, -0.5, -0.48, 0.0, 0.5, 0.52])

    # textGELUtext
    y_true = torch.nn.functional.gelu(test_x, approximate="none")

    # 2PCcompute
    x_enc = crypten.cryptensor(test_x)
    y_enc = x_enc.gelu(approximate="none")
    y_result = y_enc.get_plain_text()

    errors = y_result - y_true

    if crypten.comm.get().get_rank() == 0:
        print("=" * 60)
        print("Fouriertext")
        print("=" * 60)
        print(f"{'x':>8} | {'text':>12} | {'2PCresult':>12} | {'text':>12}")
        print("-" * 60)
        for i, x_val in enumerate(test_x):
            print(f"{x_val.item():>8.4f} | {y_true[i].item():>12.6f} | {y_result[i].item():>12.6f} | {errors[i].item():>12.6f}")

        print("\n" + "=" * 60)
        print("plaintextFouriercomputeverify")
        print("=" * 60)

        # textcomputeFouriertext(plaintext)
        period = 8
        terms = 8
        beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])

        for x_val in test_x:
            x = x_val.item()
            relu_x = max(x, 0)
            abs_x = abs(x)
            do_fs = 1.0 if abs_x < 4 else 0.0

            # Fouriertext
            fs_sum = 0.0
            print(f"\nx = {x:.4f}, abs_x = {abs_x:.4f}")
            for k in range(1, terms + 1):
                freq = k * 2 * math.pi / period
                sin_term = math.sin(freq * abs_x)
                contribution = beta_sin[k-1].item() * sin_term
                fs_sum += contribution
                print(f"  k={k}: sin({freq:.4f}*{abs_x:.4f}) = sin({freq*abs_x:.4f}) = {sin_term:.6f}, beta={beta_sin[k-1].item():.4f}, contrib={contribution:.6f}")

            result = relu_x + do_fs * fs_sum
            print(f"  relu_x={relu_x:.4f}, fs_sum={fs_sum:.6f}, result={result:.6f}")
            print(f"  textGELU({x:.4f}) = {torch.nn.functional.gelu(torch.tensor([x]), approximate='none')[0].item():.6f}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
