#!/usr/bin/env python3
"""
testGELUtextFouriertext(textterms)textrk8textprecision
"""
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy.special import erf

def gelu_true(x):
    """textGELU (exact)"""
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))

def _fourier_series(x, terms, period, beta_sin):
    """Fouriertextcompute"""
    k = np.arange(1, terms + 1)
    freq = 2 * np.pi / period

    result = np.zeros_like(x)
    for i, ki in enumerate(k):
        if i < len(beta_sin):
            result += beta_sin[i] * np.sin(ki * freq * x)
    return result

def gelu_fourier(x, terms):
    """GELU Fouriertext"""
    period = 8  # text
    width = period / 2

    # textcomputetext (8text)
    beta_sin_full = np.array([-0.0818, -0.0809, -0.0424, -0.0176, -0.0079, -0.0043, -0.0026, -0.0017])
    beta_sin = beta_sin_full[:terms]

    relu_x = np.maximum(x, 0)
    abs_x = np.abs(x)
    do_fs = (abs_x < width).astype(float)

    fs_result = _fourier_series(abs_x, terms, period, beta_sin)
    out = relu_x + do_fs * fs_result
    return out

def gelu_rk8(x):
    """GELU rk8text (8text)"""
    tau = 2.7  # text

    # text (k/65536 text)
    c0 = 60/65536
    c1 = 32768/65536
    c2 = 25716/65536
    c4 = -3778/65536
    c6 = 378/65536
    c8 = -16/65536

    # text
    b1 = (x > tau).astype(float)
    b2 = (x > -tau).astype(float)

    # textcompute
    s = x * x  # x²
    s2 = s * s  # x⁴
    A = s * (c6 + c8 * s)
    B = s2 * (c4 + A)
    P_x = c0 + c2 * s + B + c1 * x

    # textfunction: x > tau -> x, x < -tau -> 0, else -> P(x)
    x_minus_P = x - P_x
    result = b1 * x_minus_P + b2 * P_x

    return result

def compute_errors():
    """computetext"""
    np.random.seed(42)

    # generatetestdata: [-4, 4]textcomparison (Fouriertextrk8text)
    num_samples = 10000
    seq_len = 768
    x = np.random.uniform(-4, 4, (num_samples, seq_len))

    # textGELU
    y_true = gelu_true(x)

    # Fouriertext - textterms
    terms_values = [2, 3, 4, 5, 6, 7, 8]
    fourier_mean_errors = []
    fourier_max_errors = []

    print("=" * 70)
    print("Fouriertext (textterms)")
    print("=" * 70)
    print(f"{'terms':>6} | {'Mean Error':>14} | {'Max Error':>14}")
    print("-" * 45)

    for terms in terms_values:
        y_fourier = gelu_fourier(x, terms)
        errors = np.abs(y_fourier - y_true)
        mean_err = np.mean(errors)
        max_err = np.max(errors)
        fourier_mean_errors.append(mean_err)
        fourier_max_errors.append(max_err)
        print(f"{terms:>6} | {mean_err:>14.8f} | {max_err:>14.8f}")

    # rk8text
    print("\n" + "=" * 70)
    print("rk8text")
    print("=" * 70)
    y_rk8 = gelu_rk8(x)
    errors_rk8 = np.abs(y_rk8 - y_true)
    rk8_mean_err = np.mean(errors_rk8)
    rk8_max_err = np.max(errors_rk8)
    print(f"rk8    | {rk8_mean_err:>14.8f} | {rk8_max_err:>14.8f}")

    return terms_values, fourier_mean_errors, fourier_max_errors, rk8_mean_err, rk8_max_err

def plot_errors(terms_values, fourier_mean, fourier_max, rk8_mean, rk8_max):
    """textcomparisontext"""
    # text1: text
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(terms_values, fourier_mean, 'b-o', label='Fourier', markersize=8, linewidth=2)
    ax1.axhline(y=rk8_mean, color='r', linestyle='--', linewidth=2, label=f'rk8 ({rk8_mean:.6f})')
    ax1.set_xlabel('Fourier Terms', fontsize=12)
    ax1.set_ylabel('Mean Error', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(terms_values)
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'gelu_fourier_rk8_mean_error.png'), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("\ntextsavetext: SHAFT/tests/gelu_fourier_rk8_mean_error.png")

    # text2: text
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(terms_values, fourier_max, 'b-o', label='Fourier', markersize=8, linewidth=2)
    ax2.axhline(y=rk8_max, color='r', linestyle='--', linewidth=2, label=f'rk8 ({rk8_max:.6f})')
    ax2.set_xlabel('Fourier Terms', fontsize=12)
    ax2.set_ylabel('Max Error', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(terms_values)
    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'gelu_fourier_rk8_max_error.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("textsavetext: SHAFT/tests/gelu_fourier_rk8_max_error.png")

def plot_function_comparison():
    """textfunctiontextcomparisontext"""
    x = np.linspace(-4, 4, 1000)
    y_true = gelu_true(x)
    y_fourier_4 = gelu_fourier(x, 4)
    y_fourier_8 = gelu_fourier(x, 8)
    y_rk8 = gelu_rk8(x)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # text: functiontext
    ax1 = axes[0]
    ax1.plot(x, y_true, 'k-', label='True GELU', linewidth=2)
    ax1.plot(x, y_fourier_4, 'g--', label='Fourier (4 terms)', linewidth=1.5, alpha=0.8)
    ax1.plot(x, y_fourier_8, 'b--', label='Fourier (8 terms)', linewidth=1.5, alpha=0.8)
    ax1.plot(x, y_rk8, 'r:', label='rk8', linewidth=1.5, alpha=0.8)
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('GELU(x)', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title('GELU Approximation Comparison')

    # text: text
    ax2 = axes[1]
    ax2.plot(x, np.abs(y_fourier_4 - y_true), 'g-', label='Fourier (4 terms)', linewidth=1.5)
    ax2.plot(x, np.abs(y_fourier_8 - y_true), 'b-', label='Fourier (8 terms)', linewidth=1.5)
    ax2.plot(x, np.abs(y_rk8 - y_true), 'r-', label='rk8', linewidth=1.5)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('|Error|', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Approximation Error')

    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'gelu_function_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("textsavetext: SHAFT/tests/gelu_function_comparison.png")

if __name__ == "__main__":
    print("testGELU Fouriertextrk8textprecision")
    print("input: textdistribution [-4, 4], text: 10000, text: 768")
    print()

    terms_values, fourier_mean, fourier_max, rk8_mean, rk8_max = compute_errors()

    print("\n" + "=" * 70)
    print("comparisonanalysis")
    print("=" * 70)
    print(f"Fourier (8 terms) vs rk8:")
    print(f"  text: Fourier/rk8 = {fourier_mean[-1]/rk8_mean:.4f}")
    print(f"  text: Fourier/rk8 = {fourier_max[-1]/rk8_max:.4f}")

    # textrk8precisiontextFourier termstext
    for i, t in enumerate(terms_values):
        if fourier_mean[i] <= rk8_mean:
            print(f"\nFouriertext {t} texttermstextrk8textprecision")
            break

    print("\ngeneratetextcomparisontext...")
    plot_errors(terms_values, fourier_mean, fourier_max, rk8_mean, rk8_max)

    print("\ngeneratefunctiontextcomparisontext...")
    plot_function_comparison()

    print("\n" + "=" * 70)
    print("complete!")
    print("=" * 70)
