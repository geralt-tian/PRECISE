#!/usr/bin/env python3
"""
2PCtest:comparisonrk8textfouriertext,communicationtextcommunicationtext
"""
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

    # testdata
    torch.manual_seed(42)
    test_sizes = [
        (128, 768),    # text
        (1024, 768),   # text
        (10000, 768),  # text
    ]

    if crypten.comm.get().get_rank() == 0:
        print("=" * 90)
        print("GELU textcomparison: rk8 vs Fourier (2PC)")
        print("=" * 90)

    for size in test_sizes:
        x = torch.rand(size) * 10 - 5  # [-5, 5]
        y_true = torch.nn.functional.gelu(x, approximate="none")

        if crypten.comm.get().get_rank() == 0:
            print(f"\n{'='*90}")
            print(f"testtext: {size[0]} × {size[1]} = {size[0]*size[1]:,} text")
            print(f"{'='*90}")
            print(f"{'text':<10} | {'text':>12} | {'text':>12} | {'communicationtext':>10} | {'communicationtext(MB)':>12}")
            print("-" * 70)

        # test rk8 text
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = 2.8

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats_rk8 = crypten.get_communication_stats()
        y_rk8 = y_enc.get_plain_text()

        err_rk8 = (y_rk8 - y_true).abs()
        mean_err_rk8 = err_rk8.mean().item()
        max_err_rk8 = err_rk8.max().item()

        if crypten.comm.get().get_rank() == 0:
            print(f"{'rk8':<10} | {mean_err_rk8:>12.6f} | {max_err_rk8:>12.6f} | "
                  f"{stats_rk8['rounds']:>10} | {stats_rk8['bytes']/1024/1024:>12.2f}")

        # test fourier text
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats_fourier = crypten.get_communication_stats()
        y_fourier = y_enc.get_plain_text()

        err_fourier = (y_fourier - y_true).abs()
        mean_err_fourier = err_fourier.mean().item()
        max_err_fourier = err_fourier.max().item()

        if crypten.comm.get().get_rank() == 0:
            print(f"{'fourier':<10} | {mean_err_fourier:>12.6f} | {max_err_fourier:>12.6f} | "
                  f"{stats_fourier['rounds']:>10} | {stats_fourier['bytes']/1024/1024:>12.2f}")

            # comparisonanalysis
            print(f"\ncomparisonanalysis:")
            print(f"  text: fourier/rk8 = {mean_err_fourier/mean_err_rk8:.2f}x")
            print(f"  text: fourier/rk8 = {max_err_fourier/max_err_rk8:.2f}x")
            print(f"  communicationtext: fourier/rk8 = {stats_fourier['rounds']/stats_rk8['rounds']:.2f}x")
            print(f"  communicationtext:   fourier/rk8 = {stats_fourier['bytes']/stats_rk8['bytes']:.2f}x")

            # text
            sign_flip_fourier = ((y_fourier > 0) & (y_true < 0)) | ((y_fourier < 0) & (y_true > 0))
            sign_flip_rk8 = ((y_rk8 > 0) & (y_true < 0)) | ((y_rk8 < 0) & (y_true > 0))
            print(f"\ntext:")
            print(f"  rk8:     {sign_flip_rk8.sum().item():>8} / {x.numel()} ({sign_flip_rk8.sum().item()/x.numel()*100:.4f}%)")
            print(f"  fourier: {sign_flip_fourier.sum().item():>8} / {x.numel()} ({sign_flip_fourier.sum().item()/x.numel()*100:.4f}%)")

    # text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*90}")
        print("text")
        print(f"{'='*90}")
        print("""
rk8text:
  - text: text,text,text
  - text: communicationtextcommunicationtext

fouriertext:
  - text: communicationtext(text)
  - text: textdecode bugtext,text0.3+

text: fouriertextCrypTen decodefunctiontextbug,text
""")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
