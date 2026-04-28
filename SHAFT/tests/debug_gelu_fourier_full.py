#!/usr/bin/env python3
"""textGELU Fouriertext"""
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

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("GELU Fourier text")
        print("=" * 70)

    # textGELU Fourier,text
    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    period = 8
    width = 4
    terms = 8
    beta_sin = torch.tensor([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])

    # text1: textx
    x_enc = crypten.cryptensor(x_large)

    # text2: computerelu_x
    relu_x_enc = x_enc.relu()
    relu_x = relu_x_enc.get_plain_text()
    relu_x_true = torch.relu(x_large)
    relu_err = (relu_x - relu_x_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntext1: ReLU")
        print(f"  text: {relu_err.mean().item():.6f}")
        print(f"  text: {relu_err.max().item():.6f}")

    # text3: computeabs_x = 2 * relu_x - x
    abs_x_enc = 2 * relu_x_enc - x_enc
    abs_x = abs_x_enc.get_plain_text()
    abs_x_true = x_large.abs()
    abs_err = (abs_x - abs_x_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntext2: |x| = 2*relu(x) - x")
        print(f"  text: {abs_err.mean().item():.6f}")
        print(f"  text: {abs_err.max().item():.6f}")

    # text4: computedo_fs = abs_x < width
    do_fs_enc = abs_x_enc.lt(width)
    do_fs = do_fs_enc.get_plain_text()
    do_fs_true = (abs_x_true < width).float()
    do_fs_err = (do_fs - do_fs_true).abs()

    if crypten.comm.get().get_rank() == 0:
        mismatch = (do_fs_err > 0.5).sum().item()
        print(f"\ntext3: |x| < 4 comparison")
        print(f"  text: {mismatch} / {do_fs.numel()}")

    # text5: text_fourier_series
    # textGELUcompute
    y_enc = x_enc.gelu(approximate="none")
    y_result = y_enc.get_plain_text()

    # analysistext
    errors = (y_result - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntext4: textGELUresult")
        print(f"  text: {errors.mean().item():.6f}")
        print(f"  text: {errors.max().item():.6f}")

        # textanalysis
        sign_flips = ((y_result > 0) & (y_true < 0)) | ((y_result < 0) & (y_true > 0))
        flip_count = sign_flips.sum().item()
        print(f"\ntextanalysis:")
        print(f"  text: {flip_count} / {x_large.numel()} ({flip_count/x_large.numel()*100:.4f}%)")

        if flip_count > 0:
            flip_x = x_large[sign_flips]
            flip_err = errors[sign_flips]
            print(f"  textxtext: [{flip_x.min().item():.4f}, {flip_x.max().item():.4f}]")
            print(f"  text: [{flip_err.min().item():.6f}, {flip_err.max().item():.6f}]")

            # analysistext
            flip_in_boundary = ((flip_x.abs() > 3.5) & (flip_x.abs() < 4.5)).sum().item()
            print(f"  text(|x|∈[3.5,4.5])text: {flip_in_boundary} / {flip_count}")

        # analysistext
        large_err = errors > 0.1
        large_count = large_err.sum().item()
        print(f"\ntext (>0.1) analysis:")
        print(f"  text: {large_count} / {x_large.numel()}")

        if large_count > 0:
            large_x = x_large[large_err]
            print(f"  textxtext: [{large_x.min().item():.4f}, {large_x.max().item():.4f}]")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
