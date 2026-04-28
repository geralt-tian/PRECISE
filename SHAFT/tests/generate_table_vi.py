#!/usr/bin/env python3
"""
generate TABLE VI text
COST OF SECURE GELU (TIME IN S, COMM. IN MB)
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import time
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    torch.manual_seed(42)

    test_sizes = [
        (128, 3072),
        (128, 4096),
    ]

    all_results = []

    for size in test_sizes:
        x = torch.rand(size) * 10 - 5  # [-5, 5]

        results = {'size': size}

        # BOLT [13] - bolt method
        cfg.functions.gelu_method = "bolt"
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()

        start = time.time()
        y_enc = x_enc.gelu(approximate="none")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        results['bolt'] = {
            'time': elapsed,
            'comm': stats['bytes'] / 1024 / 1024,
            'rounds': stats['rounds'],
        }

        # SecFormer [14] - fourier method
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()

        start = time.time()
        y_enc = x_enc.gelu(approximate="none")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        results['fourier'] = {
            'time': elapsed,
            'comm': stats['bytes'] / 1024 / 1024,
            'rounds': stats['rounds'],
        }

        # SHAFT - rk8 method
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = 2.8
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()

        start = time.time()
        y_enc = x_enc.gelu(approximate="none")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        results['rk8'] = {
            'time': elapsed,
            'comm': stats['bytes'] / 1024 / 1024,
            'rounds': stats['rounds'],
        }

        all_results.append(results)

    # text
    if crypten.comm.get().get_rank() == 0:
        print("\n" + "=" * 70)
        print("TABLE VI")
        print("COST OF SECURE GELU (TIME IN S, COMM. IN MB)")
        print("=" * 70)

        # Header
        print(f"\n{'Framework':<15} |", end="")
        for res in all_results:
            size = res['size']
            print(f"      ({size[0]}, {size[1]})      |", end="")
        print()

        print(f"{'':<15} |", end="")
        for _ in all_results:
            print(f"  Time   Comm.   Rd. |", end="")
        print()

        print("-" * 70)

        # BOLT
        print(f"{'BOLT [13]':<15} |", end="")
        for res in all_results:
            r = res['bolt']
            print(f" {r['time']:>6.4f}  {r['comm']:>6.1f}  {r['rounds']:>3} |", end="")
        print()

        # SecFormer
        print(f"{'SecFormer [14]':<15} |", end="")
        for res in all_results:
            r = res['fourier']
            print(f" {r['time']:>6.4f}  {r['comm']:>6.1f}  {r['rounds']:>3} |", end="")
        print()

        # SHAFT
        print(f"{'SHAFT':<15} |", end="")
        for res in all_results:
            r = res['rk8']
            print(f" {r['time']:>6.4f}  {r['comm']:>6.1f}  {r['rounds']:>3} |", end="")
        print()

        print("-" * 70)

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
