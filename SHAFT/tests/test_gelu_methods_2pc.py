#!/usr/bin/env python3
"""
text2PCtestGELUtextrk8texttautext
"""
import pathlib

import sys
import os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    if crypten.comm.get().get_rank() == 0:
        print("=" * 80)
        print("rk8texttautext2PCtest (inputtext: [-5, 5], text: 10000x768)")
        print("=" * 80)
        print(f"{'tau':>6} | {'Mean Error':>12} | {'Max Error':>12} | Rounds | Bytes")
        print("-" * 80)

    # generatetestdata
    torch.manual_seed(42)
    x = torch.rand(10000, 768) * 10 - 5  # [-5, 5]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    # testtexttautext
    tau_values = [2.7, 2.8, 2.86, 2.9, 3.0]
    results = []

    for tau in tau_values:
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = tau

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.gelu(approximate="none")
        stats = crypten.get_communication_stats()
        y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()
        results.append((tau, mean_err, max_err, stats['rounds'], stats['bytes']))

        if crypten.comm.get().get_rank() == 0:
            print(f"  {tau:.2f} | mean={mean_err:.6f} | max={max_err:.6f} | "
                  f"rounds={stats['rounds']:4d} | bytes={stats['bytes']/1024/1024:.1f}MB")

    if crypten.comm.get().get_rank() == 0:
        print("=" * 80)
        # texttau
        best = min(results, key=lambda x: x[1])
        print(f"\\ntexttau: {best[0]:.2f}, Mean Error: {best[1]:.6f}")
        baseline = results[0][1]  # tau=2.7
        print(f"texttau=2.7text: {(1 - best[1]/baseline)*100:.2f}%")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
