#!/usr/bin/env python3
"""
optimizationtextGELU
text: text[-4, 4]textGELUtext
"""
import pathlib

import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.special import erf
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def gelu_true(x):
    """textGELU"""
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))

def poly_eval(x, coeffs):
    """text: c0 + c1*x + c2*x² + c3*x³ + ..."""
    result = np.zeros_like(x)
    for i, c in enumerate(coeffs):
        result += c * (x ** i)
    return result

def loss_max(coeffs, x, y_true):
    """text"""
    y_pred = poly_eval(x, coeffs)
    return np.max(np.abs(y_pred - y_true))

def loss_mse(coeffs, x, y_true):
    """text"""
    y_pred = poly_eval(x, coeffs)
    return np.mean((y_pred - y_true) ** 2)

def optimize_poly(degree, tau=4.0):
    """optimizationtext"""
    # text
    x = np.linspace(-tau, tau, 10000)
    y_true = gelu_true(x)

    # textnumpytext
    initial_coeffs = np.polyfit(x, y_true, degree)[::-1]

    print(f"\n{'='*60}")
    print(f"text: {degree}, text: [-{tau}, {tau}]")
    print(f"{'='*60}")

    # computetext
    y_pred = poly_eval(x, initial_coeffs)
    mean_err = np.mean(np.abs(y_pred - y_true))
    max_err = np.max(np.abs(y_pred - y_true))

    print(f"Mean Error: {mean_err:.8f}")
    print(f"Max Error:  {max_err:.8f}")

    return initial_coeffs, mean_err, max_err

def main():
    print("optimizationtextGELU")
    print("=" * 60)

    tau = 4.0
    degrees = [6, 8, 10, 12, 14, 16]

    results = []
    for deg in degrees:
        coeffs, mean_err, max_err = optimize_poly(deg, tau)
        results.append((deg, mean_err, max_err, coeffs))

    # text
    print("\n" + "=" * 60)
    print("text")
    print("=" * 60)
    print(f"{'text':>6} | {'Mean Error':>14} | {'Max Error':>14}")
    print("-" * 45)
    for deg, mean_err, max_err, _ in results:
        print(f"{deg:>6} | {mean_err:>14.8f} | {max_err:>14.8f}")

    # text (textprecisiontext)
    # text max_error < 0.01 text
    print("\n" + "=" * 60)
    print("textconfiguration (max_error < 0.01)")
    print("=" * 60)

    for deg, mean_err, max_err, coeffs in results:
        if max_err < 0.01:
            print(f"\ntext {deg} text:")
            print(f"  Mean Error: {mean_err:.8f}")
            print(f"  Max Error:  {max_err:.8f}")
            print("\ntext (textx^0textx^{deg}):")
            for i, c in enumerate(coeffs):
                print(f"  c{i} = {c:.12f}")
            break

    # textcomparison
    x_plot = np.linspace(-tau, tau, 1000)
    y_true = gelu_true(x_plot)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # text: functiontext
    ax1 = axes[0]
    ax1.plot(x_plot, y_true, 'k-', label='True GELU', linewidth=2)
    colors = ['b', 'g', 'r', 'c', 'm', 'y']
    for i, (deg, _, _, coeffs) in enumerate(results):
        y_pred = poly_eval(x_plot, coeffs)
        ax1.plot(x_plot, y_pred, '--', color=colors[i], label=f'Poly-{deg}', linewidth=1.5, alpha=0.7)
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('GELU(x)', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Polynomial Approximation of GELU')

    # text: text
    ax2 = axes[1]
    for i, (deg, _, _, coeffs) in enumerate(results):
        y_pred = poly_eval(x_plot, coeffs)
        ax2.plot(x_plot, np.abs(y_pred - y_true), '-', color=colors[i], label=f'Poly-{deg}', linewidth=1.5)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('|Error|', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Approximation Error')
    ax2.set_ylim([0, 0.1])

    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parent / 'gelu_poly_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("\ntextsavetext: SHAFT/tests/gelu_poly_comparison.png")

if __name__ == "__main__":
    main()
