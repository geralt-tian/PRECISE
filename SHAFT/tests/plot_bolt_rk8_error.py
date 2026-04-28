#!/usr/bin/env python3
"""
text BOLT vs RK8 textcomparisontext
text: [-2.7, 2.7]
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher

results = {}

def main():
    crypten.init()

    torch.manual_seed(42)

    size = (10000, 768)
    x = torch.rand(size) * 5.4 - 2.7  # [-2.7, 2.7]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    # test BOLT
    cfg.functions.gelu_method = "bolt"
    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_bolt = y_enc.get_plain_text()
    err_bolt = (y_bolt - y_true).abs()

    # test RK8
    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 2.8
    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_rk8 = y_enc.get_plain_text()
    err_rk8 = (y_rk8 - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        results['x'] = x.numpy().flatten()
        results['err_bolt'] = err_bolt.numpy().flatten()
        results['err_rk8'] = err_rk8.numpy().flatten()
        results['bolt_max'] = err_bolt.max().item()
        results['rk8_max'] = err_rk8.max().item()
        results['bolt_mean'] = err_bolt.mean().item()
        results['rk8_mean'] = err_rk8.mean().item()

        print(f"BOLT - text: {err_bolt.mean().item():.6f}, text: {err_bolt.max().item():.6f}")
        print(f"RK8  - text: {err_rk8.mean().item():.6f}, text: {err_rk8.max().item():.6f}")

        plot_curves()

def plot_curves():
    x = results['x']
    err_bolt = results['err_bolt']
    err_rk8 = results['err_rk8']

    # textxtext
    x_sorted_idx = np.argsort(x)
    x_sorted = x[x_sorted_idx]
    err_bolt_sorted = err_bolt[x_sorted_idx]
    err_rk8_sorted = err_rk8[x_sorted_idx]

    # text200textbincomputetext
    n_bins = 200
    bin_size = len(x) // n_bins

    x_curve = []
    err_bolt_mean = []
    err_bolt_max = []
    err_rk8_mean = []
    err_rk8_max = []

    for i in range(n_bins):
        start = i * bin_size
        end = (i + 1) * bin_size
        x_curve.append(x_sorted[start:end].mean())
        err_bolt_mean.append(err_bolt_sorted[start:end].mean())
        err_bolt_max.append(err_bolt_sorted[start:end].max())
        err_rk8_mean.append(err_rk8_sorted[start:end].mean())
        err_rk8_max.append(err_rk8_sorted[start:end].max())

    x_curve = np.array(x_curve)

    # text1: text
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(x_curve, err_bolt_mean, 'r-', linewidth=2, label='BOLT')
    ax1.plot(x_curve, err_rk8_mean, 'b-', linewidth=2, label='Ours')
    ax1.fill_between(x_curve, 0, err_bolt_mean, alpha=0.3, color='red')
    ax1.fill_between(x_curve, 0, err_rk8_mean, alpha=0.3, color='blue')
    ax1.set_xlabel('x', fontsize=14)
    ax1.set_ylabel('Absolute Error', fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-2.7, 2.7)
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'bolt_rk8_mean_error.png'), dpi=150, bbox_inches='tight')
    print("textsave: SHAFT/tests/bolt_rk8_mean_error.png")
    plt.close()

    # text2: text
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(x_curve, err_bolt_max, 'r-', linewidth=2, label=f'BOLT (global max: {results["bolt_max"]:.4f})')
    ax2.plot(x_curve, err_rk8_max, 'b-', linewidth=2, label=f'Ours (global max: {results["rk8_max"]:.4f})')
    ax2.fill_between(x_curve, 0, err_bolt_max, alpha=0.3, color='red')
    ax2.fill_between(x_curve, 0, err_rk8_max, alpha=0.3, color='blue')
    ax2.set_xlabel('x', fontsize=14)
    ax2.set_ylabel('Max Absolute Error (per bin)', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-2.7, 2.7)
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'bolt_rk8_max_error.png'), dpi=150, bbox_inches='tight')
    print("textsave: SHAFT/tests/bolt_rk8_max_error.png")
    plt.close()

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
