#!/usr/bin/env python3
"""
text rk8 vs fourier textcomparisontext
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
        plot_curves()

def plot_curves():
    x = results['x']
    err_rk8 = results['err_rk8']
    err_fourier = results['err_fourier']

    # text [-2.7, 2.7] textdata
    x_range = 2.7
    mask = (x >= -x_range) & (x <= x_range)
    x = x[mask]
    err_rk8 = err_rk8[mask]
    err_fourier = err_fourier[mask]

    # textxtextcomputetext
    x_sorted_idx = np.argsort(x)
    x_sorted = x[x_sorted_idx]
    err_rk8_sorted = err_rk8[x_sorted_idx]
    err_fourier_sorted = err_fourier[x_sorted_idx]

    # text200textbincomputetext
    n_bins = 200
    bin_size = len(x) // n_bins

    x_curve = []
    err_rk8_mean = []
    err_rk8_max = []
    err_fourier_mean = []
    err_fourier_max = []

    for i in range(n_bins):
        start = i * bin_size
        end = (i + 1) * bin_size
        x_curve.append(x_sorted[start:end].mean())
        err_rk8_mean.append(err_rk8_sorted[start:end].mean())
        err_rk8_max.append(err_rk8_sorted[start:end].max())
        err_fourier_mean.append(err_fourier_sorted[start:end].mean())
        err_fourier_max.append(err_fourier_sorted[start:end].max())

    x_curve = np.array(x_curve)

    # text:text
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # text
    ax1 = axes[0]
    ax1.plot(x_curve, err_rk8_mean, 'b-', linewidth=2, label='rk8')
    ax1.plot(x_curve, err_fourier_mean, 'r-', linewidth=2, label='fourier')
    ax1.fill_between(x_curve, 0, err_rk8_mean, alpha=0.3, color='blue')
    ax1.fill_between(x_curve, 0, err_fourier_mean, alpha=0.3, color='red')
    ax1.set_xlabel('x', fontsize=14)
    ax1.set_ylabel('Mean Absolute Error', fontsize=14)
    ax1.set_title('Mean Error Curve', fontsize=16)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-2.7, 2.7)

    # text
    ax2 = axes[1]
    ax2.plot(x_curve, err_rk8_max, 'b-', linewidth=2, label='rk8')
    ax2.plot(x_curve, err_fourier_max, 'r-', linewidth=2, label='fourier')
    ax2.fill_between(x_curve, 0, err_rk8_max, alpha=0.3, color='blue')
    ax2.fill_between(x_curve, 0, err_fourier_max, alpha=0.3, color='red')
    ax2.set_xlabel('x', fontsize=14)
    ax2.set_ylabel('Max Absolute Error', fontsize=14)
    ax2.set_title('Max Error Curve', fontsize=16)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-2.7, 2.7)
    ax2.axhline(y=0.1, color='gray', linestyle='--', alpha=0.7, label='threshold=0.1')

    plt.suptitle('GELU Approximation Error: rk8 vs Fourier (2PC, x ∈ [-2.7, 2.7])', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'rk8_fourier_error_curve.png'), dpi=150, bbox_inches='tight')
    print("textsave: SHAFT/tests/rk8_fourier_error_curve.png")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
