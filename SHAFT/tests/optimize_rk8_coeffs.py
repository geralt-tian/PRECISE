#!/usr/bin/env python3
"""
optimizationrk8text
text: text[-4, 4]textGELUtext
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

def gelu_true(x):
    """textGELU"""
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))

def gelu_rk8_poly(x, c0, c1, c2, c4, c6, c8):
    """rk8text: P(x) = c0 + c1*x + c2*x² + c4*x⁴ + c6*x⁶ + c8*x⁸"""
    s = x * x  # x²
    s2 = s * s  # x⁴
    A = s * (c6 + c8 * s)  # c6*x² + c8*x⁴ -> textx²text c6*x⁴ + c8*x⁶
    # text: A = c6*s + c8*s² = c6*x² + c8*x⁴
    # B = s2 * (c4 + A) = x⁴ * (c4 + c6*x² + c8*x⁴) = c4*x⁴ + c6*x⁶ + c8*x⁸
    B = s2 * (c4 + A)
    P_x = c0 + c2 * s + B + c1 * x
    return P_x

def gelu_rk8_full(x, tau, c0, c1, c2, c4, c6, c8):
    """textrk8text,includestext"""
    b1 = (x > tau).astype(float)
    b2 = (x > -tau).astype(float)

    P_x = gelu_rk8_poly(x, c0, c1, c2, c4, c6, c8)

    x_minus_P = x - P_x
    result = b1 * x_minus_P + b2 * P_x
    return result

def loss_function(coeffs, x, y_true):
    """text"""
    c0, c1, c2, c4, c6, c8 = coeffs
    y_pred = gelu_rk8_poly(x, c0, c1, c2, c4, c6, c8)
    mse = np.mean((y_pred - y_true) ** 2)
    return mse

def optimize_coefficients(tau=4.0):
    """optimizationtext"""
    # text[-tau, tau]text
    x = np.linspace(-tau, tau, 10000)
    y_true = gelu_true(x)

    # text (text)
    c0_init = 60/65536
    c1_init = 32768/65536
    c2_init = 25716/65536
    c4_init = -3778/65536
    c6_init = 378/65536
    c8_init = -16/65536

    initial_coeffs = [c0_init, c1_init, c2_init, c4_init, c6_init, c8_init]

    print(f"optimizationtext: [-{tau}, {tau}]")
    print(f"\ntext (tau=2.7):")
    print(f"  c0 = {c0_init:.10f} ({c0_init*65536:.1f}/65536)")
    print(f"  c1 = {c1_init:.10f} ({c1_init*65536:.1f}/65536)")
    print(f"  c2 = {c2_init:.10f} ({c2_init*65536:.1f}/65536)")
    print(f"  c4 = {c4_init:.10f} ({c4_init*65536:.1f}/65536)")
    print(f"  c6 = {c6_init:.10f} ({c6_init*65536:.1f}/65536)")
    print(f"  c8 = {c8_init:.10f} ({c8_init*65536:.1f}/65536)")

    # computetext
    y_pred_orig = gelu_rk8_poly(x, *initial_coeffs)
    orig_mean_err = np.mean(np.abs(y_pred_orig - y_true))
    orig_max_err = np.max(np.abs(y_pred_orig - y_true))
    print(f"\ntext[-{tau}, {tau}]text:")
    print(f"  Mean Error: {orig_mean_err:.8f}")
    print(f"  Max Error:  {orig_max_err:.8f}")

    # optimization
    print("\ntextoptimization...")
    result = minimize(
        loss_function,
        initial_coeffs,
        args=(x, y_true),
        method='L-BFGS-B',
        options={'maxiter': 10000, 'ftol': 1e-12}
    )

    optimized_coeffs = result.x
    c0, c1, c2, c4, c6, c8 = optimized_coeffs

    print(f"\noptimizationtext (tau={tau}):")
    print(f"  c0 = {c0:.10f} ({c0*65536:.1f}/65536)")
    print(f"  c1 = {c1:.10f} ({c1*65536:.1f}/65536)")
    print(f"  c2 = {c2:.10f} ({c2*65536:.1f}/65536)")
    print(f"  c4 = {c4:.10f} ({c4*65536:.1f}/65536)")
    print(f"  c6 = {c6:.10f} ({c6*65536:.1f}/65536)")
    print(f"  c8 = {c8:.10f} ({c8*65536:.1f}/65536)")

    # computeoptimizationtext
    y_pred_opt = gelu_rk8_poly(x, *optimized_coeffs)
    opt_mean_err = np.mean(np.abs(y_pred_opt - y_true))
    opt_max_err = np.max(np.abs(y_pred_opt - y_true))
    print(f"\noptimizationtext[-{tau}, {tau}]text:")
    print(f"  Mean Error: {opt_mean_err:.8f}")
    print(f"  Max Error:  {opt_max_err:.8f}")

    print(f"\ntext:")
    print(f"  Mean Error text: {(1 - opt_mean_err/orig_mean_err)*100:.2f}%")
    print(f"  Max Error text:  {(1 - opt_max_err/orig_max_err)*100:.2f}%")

    # output16-bittext
    print("\n" + "=" * 60)
    print("16-bittext (k/65536 text):")
    print("=" * 60)
    print(f"c0 = {round(c0*65536)}/65536  # {round(c0*65536)}")
    print(f"c1 = {round(c1*65536)}/65536  # {round(c1*65536)}")
    print(f"c2 = {round(c2*65536)}/65536  # {round(c2*65536)}")
    print(f"c4 = {round(c4*65536)}/65536  # {round(c4*65536)}")
    print(f"c6 = {round(c6*65536)}/65536  # {round(c6*65536)}")
    print(f"c8 = {round(c8*65536)}/65536  # {round(c8*65536)}")

    return optimized_coeffs

if __name__ == "__main__":
    print("=" * 60)
    print("optimizationrk8text")
    print("=" * 60)

    coeffs = optimize_coefficients(tau=4.0)
