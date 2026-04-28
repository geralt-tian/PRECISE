#!/usr/bin/env python3
"""text"""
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

    # textrandomtext
    torch.manual_seed(42)
    x_large = torch.rand(10000, 768) * 10 - 5  # [-5, 5]
    y_true = torch.nn.functional.gelu(x_large, approximate='none')

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    # computeGELU
    x_enc = crypten.cryptensor(x_large)
    y_enc = x_enc.gelu(approximate="none")
    y_result = y_enc.get_plain_text()

    errors = (y_result - y_true).abs()

    # text
    center_mask = x_large.abs() < 3.5
    center_large_err = center_mask & (errors > 0.1)
    center_large_count = center_large_err.sum().item()

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("textanalysis")
        print("=" * 70)
        print(f"text(|x|<3.5)text(>0.1)text: {center_large_count}")

        if center_large_count > 0:
            # textbittext
            indices = center_large_err.nonzero()

            print(f"\n{'idx':>4} | {'row':>5} | {'col':>5} | {'x':>10} | {'true':>12} | {'result':>12} | {'error':>10}")
            print("-" * 80)

            for i in range(min(20, len(indices))):
                row, col = indices[i].tolist()
                x_val = x_large[row, col].item()
                true_val = y_true[row, col].item()
                result_val = y_result[row, col].item()
                err = errors[row, col].item()
                sign_flip = "↔" if (true_val < 0 and result_val > 0) or (true_val > 0 and result_val < 0) else ""
                print(f"{i+1:>4} | {row:>5} | {col:>5} | {x_val:>10.4f} | {true_val:>12.6f} | {result_val:>12.6f} | {err:>10.6f} {sign_flip}")

    # textruntext,textrandomtext
    if center_large_count > 0:
        indices = center_large_err.nonzero()
        row, col = indices[0].tolist()
        problem_x = x_large[row, col]

        if crypten.comm.get().get_rank() == 0:
            print(f"\n" + "=" * 70)
            print(f"text x={problem_x.item():.6f} textruntest")
            print("=" * 70)

        test_x = torch.tensor([problem_x.item()])
        true_val = torch.nn.functional.gelu(test_x, approximate='none')[0].item()

        results = []
        for i in range(20):
            x_enc = crypten.cryptensor(test_x)
            y_enc = x_enc.gelu(approximate="none")
            result = y_enc.get_plain_text()[0].item()
            err = result - true_val
            results.append((result, err))

        if crypten.comm.get().get_rank() == 0:
            print(f"text: {true_val:.6f}")
            print(f"\n{'run':>4} | {'result':>12} | {'error':>12}")
            print("-" * 35)
            for i, (result, err) in enumerate(results):
                sign_flip = "↔" if (true_val < 0 and result > 0) or (true_val > 0 and result < 0) else ""
                print(f"{i+1:>4} | {result:>12.6f} | {err:>12.6f} {sign_flip}")

            # text
            large_err_count = sum(1 for _, e in results if abs(e) > 0.1)
            print(f"\ntextruntext: {large_err_count} / 20")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
