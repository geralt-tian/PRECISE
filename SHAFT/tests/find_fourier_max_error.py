#!/usr/bin/env python3
"""textFouriertext2PCtextbittext"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8

    # generatetestdata
    torch.manual_seed(42)
    x = torch.rand(10000, 768) * 10 - 5  # [-5, 5]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_result = y_enc.get_plain_text()

    errors = (y_result - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        # textbittext
        max_err = errors.max().item()
        max_idx = errors.argmax().item()
        row = max_idx // 768
        col = max_idx % 768

        max_x = x[row, col].item()
        true_val = y_true[row, col].item()
        result_val = y_result[row, col].item()

        print(f"text: {max_err:.6f}")
        print(f"bittext: row={row}, col={col}")
        print(f"inputtext x = {max_x:.6f}")
        print(f"textGELU(x) = {true_val:.6f}")
        print(f"Fourierresult = {result_val:.6f}")

        # text20text
        flat_errors = errors.flatten()
        flat_x = x.flatten()
        flat_true = y_true.flatten()
        flat_result = y_result.flatten()

        top_indices = torch.argsort(flat_errors, descending=True)[:20]

        print("\ntext20text:")
        print(f"{'idx':>4} | {'x':>10} | {'true':>10} | {'result':>10} | {'error':>10}")
        print("-" * 55)
        for i, idx in enumerate(top_indices):
            print(f"{i+1:>4} | {flat_x[idx].item():>10.4f} | {flat_true[idx].item():>10.6f} | "
                  f"{flat_result[idx].item():>10.6f} | {flat_errors[idx].item():>10.6f}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
