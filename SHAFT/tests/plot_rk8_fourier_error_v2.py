#!/usr/bin/env python3
"""
text rk8 vs fourier textcomparisontext - text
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
    x = torch.rand(size) * 10 - 5  # [-5, 5]
    y_true = torch.nn.functional.gelu(x, approximate="none")

    # test rk8
    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 2.8
    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_rk8 = y_enc.get_plain_text()
    err_rk8 = (y_rk8 - y_true).abs()

    # test fourier
    cfg.functions.gelu_method = "fourier"
    cfg.functions.gelu_fs_terms = 8
    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_fourier = y_enc.get_plain_text()
    err_fourier = (y_fourier - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        results['x'] = x.numpy().flatten()
        results['err_rk8'] = err_rk8.numpy().flatten()
        results['err_fourier'] = err_fourier.numpy().flatten()
        plot_comparison()

def plot_comparison():
    x = results['x']
    err_rk8 = results['err_rk8']
    err_fourier = results['err_fourier']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. text:text vs x
    ax1 = axes[0, 0]
    idx = np.random.choice(len(x), size=min(30000, len(x)), replace=False)
    ax1.scatter(x[idx], err_rk8[idx], alpha=0.4, s=2, label='rk8', c='blue')
    ax1.scatter(x[idx], err_fourier[idx], alpha=0.4, s=2, label='fourier', c='red')
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('Absolute Error', fontsize=12)
    ax1.set_title('Error vs Input (Scatter)', fontsize=14)
    ax1.legend()
    ax1.set_ylim(0, 0.35)
    ax1.grid(True, alpha=0.3)

    # 2. text:textxtext
    ax2 = axes[0, 1]
    # textxtextbincomputetext
    x_sorted_idx = np.argsort(x)
    bin_size = len(x) // 100
    x_bins = []
    err_rk8_mean = []
    err_fourier_mean = []

    for i in range(100):
        start = i * bin_size
        end = (i + 1) * bin_size
        idx_bin = x_sorted_idx[start:end]
        x_bins.append(x[idx_bin].mean())
        err_rk8_mean.append(err_rk8[idx_bin].mean())
        err_fourier_mean.append(err_fourier[idx_bin].mean())

    ax2.plot(x_bins, err_rk8_mean, 'b-', linewidth=2, label='rk8', marker='o', markersize=3)
    ax2.plot(x_bins, err_fourier_mean, 'r-', linewidth=2, label='fourier', marker='s', markersize=3)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('Mean Absolute Error', fontsize=12)
    ax2.set_title('Mean Error vs Input (Line)', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. text:text
    ax3 = axes[1, 0]
    err_rk8_max = []
    err_fourier_max = []

    for i in range(100):
        start = i * bin_size
        end = (i + 1) * bin_size
        idx_bin = x_sorted_idx[start:end]
        err_rk8_max.append(err_rk8[idx_bin].max())
        err_fourier_max.append(err_fourier[idx_bin].max())

    ax3.plot(x_bins, err_rk8_max, 'b-', linewidth=2, label='rk8', marker='o', markersize=3)
    ax3.plot(x_bins, err_fourier_max, 'r-', linewidth=2, label='fourier', marker='s', markersize=3)
    ax3.set_xlabel('x', fontsize=12)
    ax3.set_ylabel('Max Absolute Error', fontsize=12)
    ax3.set_title('Max Error vs Input (Line)', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5)

    # 4. text
    ax4 = axes[1, 1]
    ax4.semilogy(x_bins, err_rk8_max, 'b-', linewidth=2, label='rk8', marker='o', markersize=3)
    ax4.semilogy(x_bins, err_fourier_max, 'r-', linewidth=2, label='fourier', marker='s', markersize=3)
    ax4.set_xlabel('x', fontsize=12)
    ax4.set_ylabel('Max Absolute Error (log)', fontsize=12)
    ax4.set_title('Max Error vs Input (Log Scale)', fontsize=14)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5)

    plt.suptitle('GELU Error Comparison: rk8 vs Fourier (2PC, x∈[-5,5])', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'rk8_fourier_error_line.png'), dpi=150, bbox_inches='tight')
    print("textsave: SHAFT/tests/rk8_fourier_error_line.png")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
