#!/usr/bin/env python3
"""
2PCtest:comparison bolt, rk8, fourier textGELUtext
textcompute [-2.7, 2.7] text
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
    test_sizes = [
        (128, 3072),
        (128, 4096),
    ]
    x_range = (-5, 5)
    err_range = 2.7  # textcomputetext

    all_results = []

    for size in test_sizes:
        # randomgeneratedata
        x = torch.rand(size) * (x_range[1] - x_range[0]) + x_range[0]
        y_true = torch.nn.functional.gelu(x, approximate="none")

        # textcomputetextmask
        err_mask = (x >= -err_range) & (x <= err_range)

        if crypten.comm.get().get_rank() == 0:
            print(f"\n{'='*70}")
            print(f"datatext: {size[0]} × {size[1]} = {size[0]*size[1]:,} text")
            print(f"textcomputetext: [-{err_range}, {err_range}]")
            print(f"text: {err_mask.sum().item():,}")
            print(f"{'='*70}")

        results = {'size': size}

        # test bolt text
        cfg.functions.gelu_method = "bolt"

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats = crypten.get_communication_stats()
        y_pred = y_enc.get_plain_text()

        err = (y_pred - y_true).abs()
        err_in_range = err[err_mask]

        results['bolt'] = {
            'mean_err': err_in_range.mean().item(),
            'max_err': err_in_range.max().item(),
            'rounds': stats['rounds'],
            'bytes': stats['bytes'],
        }

        # test rk8 text
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = 2.8

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats = crypten.get_communication_stats()
        y_pred = y_enc.get_plain_text()

        err = (y_pred - y_true).abs()
        err_in_range = err[err_mask]

        results['rk8'] = {
            'mean_err': err_in_range.mean().item(),
            'max_err': err_in_range.max().item(),
            'rounds': stats['rounds'],
            'bytes': stats['bytes'],
        }

        # test fourier text
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats = crypten.get_communication_stats()
        y_pred = y_enc.get_plain_text()

        err = (y_pred - y_true).abs()
        err_in_range = err[err_mask]

        results['fourier'] = {
            'mean_err': err_in_range.mean().item(),
            'max_err': err_in_range.max().item(),
            'rounds': stats['rounds'],
            'bytes': stats['bytes'],
        }

        all_results.append(results)

        # textresult
        if crypten.comm.get().get_rank() == 0:
            print(f"\n{'metric':<12} | {'bolt':>12} | {'rk8':>12} | {'fourier':>12}")
            print("-" * 56)
            print(f"{'text':<12} | {results['bolt']['mean_err']:>12.6f} | {results['rk8']['mean_err']:>12.6f} | {results['fourier']['mean_err']:>12.6f}")
            print(f"{'text':<12} | {results['bolt']['max_err']:>12.6f} | {results['rk8']['max_err']:>12.6f} | {results['fourier']['max_err']:>12.6f}")
            print(f"{'communicationtext':<12} | {results['bolt']['rounds']:>12} | {results['rk8']['rounds']:>12} | {results['fourier']['rounds']:>12}")
            print(f"{'communicationtext(MB)':<12} | {results['bolt']['bytes']/1024/1024:>12.2f} | {results['rk8']['bytes']/1024/1024:>12.2f} | {results['fourier']['bytes']/1024/1024:>12.2f}")

    # textsummary table
    if crypten.comm.get().get_rank() == 0:
        print(f"\n\n{'='*90}")
        print("[summary table]textcomputetext: x ∈ [-2.7, 2.7]")
        print(f"{'='*90}")

        for res in all_results:
            size = res['size']
            print(f"\n## text: {size[0]} × {size[1]}")
            print(f"| metric | bolt | rk8 | fourier |")
            print(f"|------|------|-----|---------|")
            print(f"| text | {res['bolt']['mean_err']:.6f} | {res['rk8']['mean_err']:.6f} | {res['fourier']['mean_err']:.6f} |")
            print(f"| text | {res['bolt']['max_err']:.6f} | {res['rk8']['max_err']:.6f} | {res['fourier']['max_err']:.6f} |")
            print(f"| communicationtext | {res['bolt']['rounds']} | {res['rk8']['rounds']} | {res['fourier']['rounds']} |")
            print(f"| communicationtext(MB) | {res['bolt']['bytes']/1024/1024:.2f} | {res['rk8']['bytes']/1024/1024:.2f} | {res['fourier']['bytes']/1024/1024:.2f} |")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
