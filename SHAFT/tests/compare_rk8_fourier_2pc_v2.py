#!/usr/bin/env python3
"""
2PCtest:comparisonrk8textfouriertext
textrandomdata,textdatadistributiontext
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

    torch.manual_seed(42)

    # testconfiguration
    size = (10000, 768)
    x_range = (-5, 5)

    # randomgeneratedata (textdistribution)
    x = torch.rand(size) * (x_range[1] - x_range[0]) + x_range[0]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    if crypten.comm.get().get_rank() == 0:
        print("=" * 80)
        print("GELU textcomparison: rk8 vs Fourier (2PC)")
        print("=" * 80)

        print(f"\n[datadistributiontext]")
        print(f"  text: {size[0]} × {size[1]} = {size[0]*size[1]:,} text")
        print(f"  text: [{x_range[0]}, {x_range[1]}]")
        print(f"  text: {x.min().item():.6f}")
        print(f"  text: {x.max().item():.6f}")
        print(f"  mean: {x.mean().item():.6f}")
        print(f"  standard deviation: {x.std().item():.6f}")

        # text
        print(f"\n  textdistribution:")
        intervals = [(-5,-4), (-4,-3), (-3,-2), (-2,-1), (-1,0), (0,1), (1,2), (2,3), (3,4), (4,5)]
        for lo, hi in intervals:
            count = ((x >= lo) & (x < hi)).sum().item()
            pct = count / x.numel() * 100
            print(f"    [{lo:>2}, {hi:>2}): {count:>7} ({pct:.1f}%)")

    # test rk8 text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*80}")
        print("[rk8 text]")
        print(f"{'='*80}")

    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 2.8

    x_enc = crypten.cryptensor(x)
    crypten.reset_communication_stats()
    y_enc = x_enc.gelu(approximate="none")
    stats_rk8 = crypten.get_communication_stats()
    y_rk8 = y_enc.get_plain_text()

    err_rk8 = (y_rk8 - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"  text: {err_rk8.mean().item():.6f}")
        print(f"  text: {err_rk8.max().item():.6f}")
        print(f"  communicationtext: {stats_rk8['rounds']}")
        print(f"  communicationtext: {stats_rk8['bytes']/1024/1024:.2f} MB")

        # text
        sign_flip = ((y_rk8 > 0) & (y_true < 0)) | ((y_rk8 < 0) & (y_true > 0))
        print(f"  text: {sign_flip.sum().item()} ({sign_flip.sum().item()/x.numel()*100:.4f}%)")

    # test fourier text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*80}")
        print("[fourier text]")
        print(f"{'='*80}")

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    x_enc = crypten.cryptensor(x)
    crypten.reset_communication_stats()
    y_enc = x_enc.gelu(approximate="none")
    stats_fourier = crypten.get_communication_stats()
    y_fourier = y_enc.get_plain_text()

    err_fourier = (y_fourier - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        print(f"  text: {err_fourier.mean().item():.6f}")
        print(f"  text: {err_fourier.max().item():.6f}")
        print(f"  communicationtext: {stats_fourier['rounds']}")
        print(f"  communicationtext: {stats_fourier['bytes']/1024/1024:.2f} MB")

        # text
        sign_flip = ((y_fourier > 0) & (y_true < 0)) | ((y_fourier < 0) & (y_true > 0))
        print(f"  text: {sign_flip.sum().item()} ({sign_flip.sum().item()/x.numel()*100:.4f}%)")

        # analysistextdistribution
        large_err = err_fourier > 0.1
        if large_err.sum().item() > 0:
            large_x = x[large_err]
            print(f"\n  text(>0.1)analysis:")
            print(f"    text: {large_err.sum().item()}")
            print(f"    xtext: [{large_x.min().item():.4f}, {large_x.max().item():.4f}]")

    # comparisontext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*80}")
        print("[comparisontext]")
        print(f"{'='*80}")
        print(f"{'metric':<15} | {'rk8':>15} | {'fourier':>15} | {'text':>10}")
        print("-" * 65)
        print(f"{'text':<15} | {err_rk8.mean().item():>15.6f} | {err_fourier.mean().item():>15.6f} | {err_fourier.mean().item()/err_rk8.mean().item():>10.2f}x")
        print(f"{'text':<15} | {err_rk8.max().item():>15.6f} | {err_fourier.max().item():>15.6f} | {err_fourier.max().item()/err_rk8.max().item():>10.2f}x")
        print(f"{'communicationtext':<15} | {stats_rk8['rounds']:>15} | {stats_fourier['rounds']:>15} | {stats_fourier['rounds']/stats_rk8['rounds']:>10.2f}x")
        print(f"{'communicationtext(MB)':<15} | {stats_rk8['bytes']/1024/1024:>15.2f} | {stats_fourier['bytes']/1024/1024:>15.2f} | {stats_fourier['bytes']/stats_rk8['bytes']:>10.2f}x")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
