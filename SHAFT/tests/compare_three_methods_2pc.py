#!/usr/bin/env python3
"""
2PCtest:comparison bolt, rk8, fourier textGELUtext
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

    # randomgeneratedata
    x = torch.rand(size) * (x_range[1] - x_range[0]) + x_range[0]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    if crypten.comm.get().get_rank() == 0:
        print("=" * 90)
        print("GELU textcomparison: bolt vs rk8 vs Fourier (2PC)")
        print("=" * 90)
        print(f"datatext: {size[0]} × {size[1]} = {size[0]*size[1]:,} text")
        print(f"datatext: [{x_range[0]}, {x_range[1]}]")

    results = {}

    # test bolt text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*90}")
        print("[bolt text]")
        print(f"{'='*90}")

    cfg.functions.gelu_method = "bolt"

    x_enc = crypten.cryptensor(x)
    crypten.reset_communication_stats()
    y_enc = x_enc.gelu(approximate="none")
    stats_bolt = crypten.get_communication_stats()
    y_bolt = y_enc.get_plain_text()

    err_bolt = (y_bolt - y_true).abs()
    results['bolt'] = {
        'mean_err': err_bolt.mean().item(),
        'max_err': err_bolt.max().item(),
        'rounds': stats_bolt['rounds'],
        'bytes': stats_bolt['bytes'],
    }

    if crypten.comm.get().get_rank() == 0:
        sign_flip = ((y_bolt > 0) & (y_true < 0)) | ((y_bolt < 0) & (y_true > 0))
        results['bolt']['sign_flip'] = sign_flip.sum().item()
        print(f"  text: {err_bolt.mean().item():.6f}")
        print(f"  text: {err_bolt.max().item():.6f}")
        print(f"  communicationtext: {stats_bolt['rounds']}")
        print(f"  communicationtext: {stats_bolt['bytes']/1024/1024:.2f} MB")
        print(f"  text: {sign_flip.sum().item()} ({sign_flip.sum().item()/x.numel()*100:.4f}%)")

    # test rk8 text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*90}")
        print("[rk8 text]")
        print(f"{'='*90}")

    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 2.8

    x_enc = crypten.cryptensor(x)
    crypten.reset_communication_stats()
    y_enc = x_enc.gelu(approximate="none")
    stats_rk8 = crypten.get_communication_stats()
    y_rk8 = y_enc.get_plain_text()

    err_rk8 = (y_rk8 - y_true).abs()
    results['rk8'] = {
        'mean_err': err_rk8.mean().item(),
        'max_err': err_rk8.max().item(),
        'rounds': stats_rk8['rounds'],
        'bytes': stats_rk8['bytes'],
    }

    if crypten.comm.get().get_rank() == 0:
        sign_flip = ((y_rk8 > 0) & (y_true < 0)) | ((y_rk8 < 0) & (y_true > 0))
        results['rk8']['sign_flip'] = sign_flip.sum().item()
        print(f"  text: {err_rk8.mean().item():.6f}")
        print(f"  text: {err_rk8.max().item():.6f}")
        print(f"  communicationtext: {stats_rk8['rounds']}")
        print(f"  communicationtext: {stats_rk8['bytes']/1024/1024:.2f} MB")
        print(f"  text: {sign_flip.sum().item()} ({sign_flip.sum().item()/x.numel()*100:.4f}%)")

    # test fourier text
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*90}")
        print("[fourier text]")
        print(f"{'='*90}")

    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    cfg.functions.gelu_fs_period = 8

    x_enc = crypten.cryptensor(x)
    crypten.reset_communication_stats()
    y_enc = x_enc.gelu(approximate="none")
    stats_fourier = crypten.get_communication_stats()
    y_fourier = y_enc.get_plain_text()

    err_fourier = (y_fourier - y_true).abs()
    results['fourier'] = {
        'mean_err': err_fourier.mean().item(),
        'max_err': err_fourier.max().item(),
        'rounds': stats_fourier['rounds'],
        'bytes': stats_fourier['bytes'],
    }

    if crypten.comm.get().get_rank() == 0:
        sign_flip = ((y_fourier > 0) & (y_true < 0)) | ((y_fourier < 0) & (y_true > 0))
        results['fourier']['sign_flip'] = sign_flip.sum().item()
        print(f"  text: {err_fourier.mean().item():.6f}")
        print(f"  text: {err_fourier.max().item():.6f}")
        print(f"  communicationtext: {stats_fourier['rounds']}")
        print(f"  communicationtext: {stats_fourier['bytes']/1024/1024:.2f} MB")
        print(f"  text: {sign_flip.sum().item()} ({sign_flip.sum().item()/x.numel()*100:.4f}%)")

    # comparisontext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n{'='*90}")
        print("[comparisontext]")
        print(f"{'='*90}")
        print(f"{'metric':<12} | {'bolt':>12} | {'rk8':>12} | {'fourier':>12}")
        print("-" * 60)
        print(f"{'text':<12} | {results['bolt']['mean_err']:>12.6f} | {results['rk8']['mean_err']:>12.6f} | {results['fourier']['mean_err']:>12.6f}")
        print(f"{'text':<12} | {results['bolt']['max_err']:>12.6f} | {results['rk8']['max_err']:>12.6f} | {results['fourier']['max_err']:>12.6f}")
        print(f"{'communicationtext':<12} | {results['bolt']['rounds']:>12} | {results['rk8']['rounds']:>12} | {results['fourier']['rounds']:>12}")
        print(f"{'communicationtext(MB)':<12} | {results['bolt']['bytes']/1024/1024:>12.2f} | {results['rk8']['bytes']/1024/1024:>12.2f} | {results['fourier']['bytes']/1024/1024:>12.2f}")
        print(f"{'text':<12} | {results['bolt']['sign_flip']:>12} | {results['rk8']['sign_flip']:>12} | {results['fourier']['sign_flip']:>12}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
