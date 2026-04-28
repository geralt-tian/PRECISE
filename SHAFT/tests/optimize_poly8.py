#!/usr/bin/env python3
"""
optimizationtext,text [-2.7, 2.7] text GELU textprecision
"""

import numpy as np
from scipy.optimize import minimize
import torch

# text RK8 text (k/65536 text)
current_coeffs = {
    'c0': 60/65536,
    'c1': 32768/65536,  # 0.5
    'c2': 25716/65536,
    'c4': -3778/65536,
    'c6': 378/65536,
    'c8': -16/65536,
}

def gelu_true(x):
    """text GELU text"""
    return x * 0.5 * (1 + torch.erf(x / np.sqrt(2)))

def poly8(x, c0, c1, c2, c4, c6, c8):
    """text: c0 + c1*x + c2*x² + c4*x⁴ + c6*x⁶ + c8*x⁸"""
    x2 = x * x
    x4 = x2 * x2
    x6 = x4 * x2
    x8 = x4 * x4
    return c0 + c1 * x + c2 * x2 + c4 * x4 + c6 * x6 + c8 * x8

def compute_error(coeffs, x, y_true):
    """computetext"""
    c0, c1, c2, c4, c6, c8 = coeffs
    y_pred = poly8(x, c0, c1, c2, c4, c6, c8)
    return np.abs(y_pred - y_true)

def objective_mean(coeffs, x, y_true):
    """textfunction: text"""
    err = compute_error(coeffs, x, y_true)
    return np.mean(err)

def objective_max(coeffs, x, y_true):
    """textfunction: text"""
    err = compute_error(coeffs, x, y_true)
    return np.max(err)

def objective_combined(coeffs, x, y_true, alpha=0.5):
    """textfunction: text + alpha * text"""
    err = compute_error(coeffs, x, y_true)
    return np.mean(err) + alpha * np.max(err)

def main():
    # generatetextdata
    np.random.seed(42)
    x_train = np.linspace(-2.7, 2.7, 10000)
    x_tensor = torch.tensor(x_train, dtype=torch.float64)
    y_true = gelu_true(x_tensor).numpy()

    # text
    c_current = [
        current_coeffs['c0'], current_coeffs['c1'], current_coeffs['c2'],
        current_coeffs['c4'], current_coeffs['c6'], current_coeffs['c8']
    ]

    print("=" * 70)
    print("text RK8 text:")
    print("=" * 70)
    err_current = compute_error(c_current, x_train, y_true)
    print(f"  text: {np.mean(err_current):.8f}")
    print(f"  text: {np.max(err_current):.8f}")
    print(f"  text: c0={c_current[0]:.8f}, c1={c_current[1]:.8f}, c2={c_current[2]:.8f}")
    print(f"         c4={c_current[3]:.8f}, c6={c_current[4]:.8f}, c8={c_current[5]:.8f}")

    # text1: text
    print("\n" + "=" * 70)
    print("optimizationtext1: text")
    print("=" * 70)
    result1 = minimize(objective_mean, c_current, args=(x_train, y_true),
                       method='Nelder-Mead', options={'maxiter': 10000})
    c_opt1 = result1.x
    err_opt1 = compute_error(c_opt1, x_train, y_true)
    print(f"  text: {np.mean(err_opt1):.8f} (text {(1 - np.mean(err_opt1)/np.mean(err_current))*100:.1f}%)")
    print(f"  text: {np.max(err_opt1):.8f}")
    print(f"  text: c0={c_opt1[0]:.8f}, c1={c_opt1[1]:.8f}, c2={c_opt1[2]:.8f}")
    print(f"         c4={c_opt1[3]:.8f}, c6={c_opt1[4]:.8f}, c8={c_opt1[5]:.8f}")

    # text2: text (minimax)
    print("\n" + "=" * 70)
    print("optimizationtext2: text (Minimax)")
    print("=" * 70)
    result2 = minimize(objective_max, c_current, args=(x_train, y_true),
                       method='Nelder-Mead', options={'maxiter': 10000})
    c_opt2 = result2.x
    err_opt2 = compute_error(c_opt2, x_train, y_true)
    print(f"  text: {np.mean(err_opt2):.8f}")
    print(f"  text: {np.max(err_opt2):.8f} (text {(1 - np.max(err_opt2)/np.max(err_current))*100:.1f}%)")
    print(f"  text: c0={c_opt2[0]:.8f}, c1={c_opt2[1]:.8f}, c2={c_opt2[2]:.8f}")
    print(f"         c4={c_opt2[3]:.8f}, c6={c_opt2[4]:.8f}, c8={c_opt2[5]:.8f}")

    # text3: textoptimization
    print("\n" + "=" * 70)
    print("optimizationtext3: textoptimization (text + 0.5*text)")
    print("=" * 70)
    result3 = minimize(objective_combined, c_current, args=(x_train, y_true, 0.5),
                       method='Nelder-Mead', options={'maxiter': 10000})
    c_opt3 = result3.x
    err_opt3 = compute_error(c_opt3, x_train, y_true)
    print(f"  text: {np.mean(err_opt3):.8f}")
    print(f"  text: {np.max(err_opt3):.8f}")
    print(f"  text: c0={c_opt3[0]:.8f}, c1={c_opt3[1]:.8f}, c2={c_opt3[2]:.8f}")
    print(f"         c4={c_opt3[3]:.8f}, c6={c_opt3[4]:.8f}, c8={c_opt3[5]:.8f}")

    # text k/65536 text
    print("\n" + "=" * 70)
    print("text (k/65536 text,text MPC):")
    print("=" * 70)

    best_coeffs = c_opt3  # textoptimizationresult
    print("# textoptimizationresult:")
    print(f"c0 = {int(round(best_coeffs[0] * 65536))}/65536  # {best_coeffs[0]:.8f}")
    print(f"c1 = {int(round(best_coeffs[1] * 65536))}/65536  # {best_coeffs[1]:.8f}")
    print(f"c2 = {int(round(best_coeffs[2] * 65536))}/65536  # {best_coeffs[2]:.8f}")
    print(f"c4 = {int(round(best_coeffs[3] * 65536))}/65536  # {best_coeffs[3]:.8f}")
    print(f"c6 = {int(round(best_coeffs[4] * 65536))}/65536  # {best_coeffs[4]:.8f}")
    print(f"c8 = {int(round(best_coeffs[5] * 65536))}/65536  # {best_coeffs[5]:.8f}")

    # verifytextprecision
    print("\n" + "=" * 70)
    print("textprecisionverify:")
    print("=" * 70)
    c_quantized = [int(round(c * 65536))/65536 for c in best_coeffs]
    err_quantized = compute_error(c_quantized, x_train, y_true)
    print(f"  text: {np.mean(err_quantized):.8f}")
    print(f"  text: {np.max(err_quantized):.8f}")

if __name__ == "__main__":
    main()
