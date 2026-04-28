#!/usr/bin/env python3
"""Debug polynomial evaluation."""
import pathlib

import torch
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Test polynomial evaluation in plaintext first
SCALE = 65536
F = 16

# Polynomial coefficients for rsqrt(u) on [1, 2), degree 4
POLY_COEFFS = [
    0.050265,   # u^4
    -0.385289,  # u^3
    1.190773,   # u^2
    -1.921912,  # u^1
    2.066016,   # u^0
]

POLY_FP = [int(c * SCALE) for c in POLY_COEFFS]

# Piecewise polynomial coefficients for [1, 2), [2, 4), ..., [64, 128)
PIECE_COEFFS = [
    # [1, 2): c3*x^3 + c2*x^2 + c1*x + c0
    [-8.376963e-02, 5.233937e-01, -1.276446e+00, 1.835983e+00],
    # [2, 4)
    [-7.404259e-03, 9.252381e-02, -4.512917e-01, 1.298236e+00],
    # [4, 8)
    [-6.544502e-04, 1.635605e-02, -1.595557e-01, 9.179917e-01],
    # [8, 16)
    [-5.784578e-05, 2.891369e-03, -5.641146e-02, 6.491181e-01],
    # [16, 32)
    [-5.112893e-06, 5.111266e-04, -1.994446e-02, 4.589958e-01],
    # [32, 64)
    [-4.519201e-07, 9.035528e-05, -7.051432e-03, 3.245591e-01],
    # [64, 128)
    [-3.994447e-08, 1.597271e-05, -2.493058e-03, 2.294979e-01],
]

def eval_poly_float(u, coeffs):
    """Evaluate polynomial in floating point."""
    result = 0
    for i, c in enumerate(coeffs):
        power = len(coeffs) - 1 - i
        result += c * (u ** power)
    return result

def eval_poly_horner_float(u, coeffs):
    """Horner's method in floating point."""
    result = coeffs[0]
    for c in coeffs[1:]:
        result = result * u + c
    return result

def eval_poly_fp(u_int, coeffs_fp):
    """Evaluate polynomial in fixed-point (simulating MPC)."""
    # Horner's method: p(u) = (((c0*u + c1)*u + c2)*u + c3)*u + c4
    # All values are in Q48.16

    # Start with c0 * u
    p = u_int * coeffs_fp[0]  # Q48.32
    p = p // SCALE  # Truncate to Q48.16
    p = p + coeffs_fp[1]

    for c in coeffs_fp[2:]:
        p = p * u_int  # Q48.32
        p = p // SCALE  # Q48.16
        p = p + c

    return p

print("=" * 60)
print("Polynomial Evaluation Debug")
print("=" * 60)

# Test values
test_u = [1.0, 1.5, 1.5625, 2.0]

print("\n--- Floating Point Evaluation ---")
print(f"{'u':>8} | {'Direct':>12} | {'Horner':>12} | {'Expected':>12}")
print("-" * 55)
for u in test_u:
    direct = eval_poly_float(u, POLY_COEFFS)
    horner = eval_poly_horner_float(u, POLY_COEFFS)
    expected = 1.0 / (u ** 0.5)
    print(f"{u:>8.4f} | {direct:>12.6f} | {horner:>12.6f} | {expected:>12.6f}")

print("\n--- Fixed-Point Evaluation ---")
print(f"Coefficients (fp): {POLY_FP}")
print(f"{'u':>8} | {'u_int':>10} | {'p_fp':>12} | {'p_real':>12} | {'Expected':>12} | {'Error':>10}")
print("-" * 75)
for u in test_u:
    u_int = int(u * SCALE)
    p_fp = eval_poly_fp(u_int, POLY_FP)
    p_real = p_fp / SCALE
    expected = 1.0 / (u ** 0.5)
    error = abs(p_real - expected) / expected * 100
    print(f"{u:>8.4f} | {u_int:>10} | {p_fp:>12} | {p_real:>12.6f} | {expected:>12.6f} | {error:>9.2f}%")

# Test complete rsqrt pipeline
print("\n--- Complete rsqrt Pipeline (Plaintext Simulation) ---")
test_x = [1.0, 4.0, 50.0, 100.0]

print(f"{'x':>8} | {'x_int':>12} | {'k':>4} | {'u_int':>10} | {'p_fp':>12} | {'scale':>10} | {'result':>12} | {'Expected':>12}")
print("-" * 110)

for x in test_x:
    x_int = int(x * SCALE)

    # Find MSNZB
    k = 0
    for i in range(63, -1, -1):
        if x_int & (1 << i):
            k = i
            break

    # Normalize to [1, 2)
    shift = k - F
    if shift >= 0:
        u_int = x_int >> shift
    else:
        u_int = x_int << (-shift)

    # Evaluate polynomial
    p_fp = eval_poly_fp(u_int, POLY_FP)

    # Scale factor: 2^(-(k-16)/2)
    real_exp = k - F
    scale_factor = int(2 ** (-real_exp / 2.0) * SCALE)

    # Final result
    result_fp = (p_fp * scale_factor) // SCALE
    result_real = result_fp / SCALE

    expected = 1.0 / (x ** 0.5)

    print(f"{x:>8.1f} | {x_int:>12} | {k:>4} | {u_int:>10} | {p_fp:>12} | {scale_factor:>10} | {result_real:>12.6f} | {expected:>12.6f}")


# Test piecewise polynomial
print("\n" + "=" * 70)
print("Piecewise Polynomial Test")
print("=" * 70)


def eval_piecewise_float(x, coeffs):
    """Evaluate cubic polynomial: c3*x^3 + c2*x^2 + c1*x + c0"""
    return coeffs[0] * x**3 + coeffs[1] * x**2 + coeffs[2] * x + coeffs[3]


def eval_piecewise_fp(x_int, coeffs_fp):
    """Evaluate piecewise polynomial in fixed-point using Horner's method."""
    # Horner: ((c3*x + c2)*x + c1)*x + c0
    p = x_int * coeffs_fp[0]
    p = p // SCALE
    p = p + coeffs_fp[1]

    p = p * x_int
    p = p // SCALE
    p = p + coeffs_fp[2]

    p = p * x_int
    p = p // SCALE
    p = p + coeffs_fp[3]

    return p


print("\n--- Floating Point Piecewise Evaluation ---")
test_x = [1.0, 1.5, 2.0, 3.0, 4.0, 7.0, 8.0, 15.0, 16.0, 31.0, 32.0, 50.0, 64.0, 100.0]

for x in test_x:
    expected = 1.0 / (x ** 0.5)

    # Find piece index
    import math
    if x < 1:
        piece_idx = 0
    else:
        k = int(math.log2(x))
        piece_idx = min(k, 6)

    coeffs = PIECE_COEFFS[piece_idx]
    approx = eval_piecewise_float(x, coeffs)
    err = abs(approx - expected) / expected * 100
    print(f"x={x:>6.1f}, piece={piece_idx}, approx={approx:.6f}, expected={expected:.6f}, err={err:.4f}%")


print("\n--- Fixed-Point Piecewise Evaluation (Simulating MPC) ---")
for x in test_x:
    x_int = int(x * SCALE)
    expected = 1.0 / (x ** 0.5)

    # Find piece index (same as MSNZB logic)
    # For Q48.16, bit 16 = 1.0
    # x_real in [2^k, 2^(k+1)) -> MSB at bit (k + 16)
    k = 0
    for i in range(63, -1, -1):
        if x_int & (1 << i):
            k = i
            break

    # piece_idx = k - 16, but clamp to [0, 6]
    piece_idx = max(0, min(k - 16, 6))

    coeffs = PIECE_COEFFS[piece_idx]
    coeffs_fp = [int(c * SCALE) for c in coeffs]

    # Evaluate polynomial
    result_fp = eval_piecewise_fp(x_int, coeffs_fp)
    result_real = result_fp / SCALE

    err = abs(result_real - expected) / expected * 100

    print(f"x={x:>6.1f}, x_int={x_int:>10}, k={k:>2}, piece={piece_idx}, result={result_real:.6f}, expected={expected:.6f}, err={err:.4f}%")
