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

# textresult
results = {}

def main():
    crypten.init()

    torch.manual_seed(42)

    # generatetestdata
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
    cfg.functions.gelu_fs_period = 8

    x_enc = crypten.cryptensor(x)
    y_enc = x_enc.gelu(approximate="none")
    y_fourier = y_enc.get_plain_text()
    err_fourier = (y_fourier - y_true).abs()

    if crypten.comm.get().get_rank() == 0:
        # save resultstext
        results['x'] = x.numpy().flatten()
        results['err_rk8'] = err_rk8.numpy().flatten()
        results['err_fourier'] = err_fourier.numpy().flatten()
        results['y_true'] = y_true.numpy().flatten()
        results['y_rk8'] = y_rk8.numpy().flatten()
        results['y_fourier'] = y_fourier.numpy().flatten()

        # text
        plot_comparison()

def plot_comparison():
    x = results['x']
    err_rk8 = results['err_rk8']
    err_fourier = results['err_fourier']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. text vs x text
    ax1 = axes[0, 0]
    # randomtext
    idx = np.random.choice(len(x), size=min(50000, len(x)), replace=False)
    ax1.scatter(x[idx], err_rk8[idx], alpha=0.3, s=1, label='rk8', c='blue')
    ax1.scatter(x[idx], err_fourier[idx], alpha=0.3, s=1, label='fourier', c='red')
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('Absolute Error', fontsize=12)
    ax1.set_title('Error vs Input Value', fontsize=14)
    ax1.legend()
    ax1.set_ylim(0, 0.35)
    ax1.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5)
    ax1.grid(True, alpha=0.3)

    # 2. textdistributiontext
    ax2 = axes[0, 1]
    bins = np.linspace(0, 0.02, 50)
    ax2.hist(err_rk8, bins=bins, alpha=0.7, label=f'rk8 (mean={err_rk8.mean():.6f})', color='blue')
    ax2.hist(err_fourier[err_fourier < 0.02], bins=bins, alpha=0.7, label=f'fourier (mean={err_fourier.mean():.6f})', color='red')
    ax2.set_xlabel('Absolute Error', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Error Distribution (zoomed to <0.02)', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. textxtext
    ax3 = axes[1, 0]
    x_bins = np.linspace(-5, 5, 21)
    x_centers = (x_bins[:-1] + x_bins[1:]) / 2

    mean_err_rk8 = []
    mean_err_fourier = []
    max_err_rk8 = []
    max_err_fourier = []

    for i in range(len(x_bins) - 1):
        mask = (x >= x_bins[i]) & (x < x_bins[i+1])
        mean_err_rk8.append(err_rk8[mask].mean())
        mean_err_fourier.append(err_fourier[mask].mean())
        max_err_rk8.append(err_rk8[mask].max())
        max_err_fourier.append(err_fourier[mask].max())

    width = 0.2
    ax3.bar(x_centers - width/2, mean_err_rk8, width, label='rk8 mean', color='blue', alpha=0.7)
    ax3.bar(x_centers + width/2, mean_err_fourier, width, label='fourier mean', color='red', alpha=0.7)
    ax3.set_xlabel('x', fontsize=12)
    ax3.set_ylabel('Mean Absolute Error', fontsize=12)
    ax3.set_title('Mean Error by Input Range', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. textcomparison(text)
    ax4 = axes[1, 1]
    ax4.bar(x_centers - width/2, max_err_rk8, width, label='rk8 max', color='blue', alpha=0.7)
    ax4.bar(x_centers + width/2, max_err_fourier, width, label='fourier max', color='red', alpha=0.7)
    ax4.set_xlabel('x', fontsize=12)
    ax4.set_ylabel('Max Absolute Error', fontsize=12)
    ax4.set_title('Max Error by Input Range', fontsize=14)
    ax4.legend()
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5, label='threshold=0.1')

    plt.suptitle('GELU Approximation Error: rk8 vs Fourier (2PC)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'rk8_fourier_error_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"textsavetext: SHAFT/tests/rk8_fourier_error_comparison.png")

    # text:text
    fig2, ax = plt.subplots(figsize=(12, 5))

    y_true = results['y_true']
    y_fourier = results['y_fourier']

    # text
    sign_flip = ((y_fourier > 0) & (y_true < 0)) | ((y_fourier < 0) & (y_true > 0))

    # text
    idx_normal = np.random.choice(np.where(~sign_flip)[0], size=min(10000, (~sign_flip).sum()), replace=False)
    idx_flip = np.where(sign_flip)[0]

    ax.scatter(x[idx_normal], err_fourier[idx_normal], alpha=0.2, s=1, c='blue', label='Normal')
    ax.scatter(x[idx_flip], err_fourier[idx_flip], alpha=0.5, s=3, c='red', label=f'Sign Flip ({len(idx_flip):,})')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('Absolute Error', fontsize=12)
    ax.set_title('Fourier Method: Sign Flip Distribution', fontsize=14)
    ax.legend()
    ax.set_ylim(0, 0.35)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'fourier_sign_flip.png'), dpi=150, bbox_inches='tight')
    print(f"textsavetext: SHAFT/tests/fourier_sign_flip.png")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
