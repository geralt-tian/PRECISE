#!/usr/bin/env python3
"""
Test fixed-scale normalization for rsqrt.

Approach: u = x / 128, then rsqrt(x) = rsqrt(u) / sqrt(128)

Advantages:
- No MSNZB needed
- Division by 128 is just right shift by 7 (local, no communication)
- Only need polynomial on (0, 1]

Challenge:
- rsqrt(u) → ∞ as u → 0, hard to fit polynomial near 0
- Need practical lower bound on x (e.g., from layernorm variance + eps)
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

def fit_polynomial(degree, x_range, num_points=1000):
    x_min, x_max = x_range
    x = np.linspace(x_min, x_max, num_points)
    y = rsqrt_exact(x)
    coeffs = np.polyfit(x, y, degree)
    return coeffs

def eval_polynomial(coeffs, x):
    return np.polyval(coeffs, x)

print("=" * 70)
print("Fixed-Scale Normalization: u = x / 128")
print("rsqrt(x) = rsqrt(u) / sqrt(128)")
print("=" * 70)

# Different lower bounds for u
# If x ∈ [x_min, 128], then u ∈ [x_min/128, 1]
test_cases = [
    (0.01, "x ≥ 0.01 (u ≥ 0.000078)"),
    (0.1, "x ≥ 0.1 (u ≥ 0.00078)"),
    (1.0, "x ≥ 1.0 (u ≥ 0.0078)"),
    (4.0, "x ≥ 4.0 (u ≥ 0.03125)"),
    (8.0, "x ≥ 8.0 (u ≥ 0.0625)"),
]

print("\n--- Polynomial Fitting on Different Ranges ---")
for x_min, desc in test_cases:
    u_min = x_min / 128.0
    u_range = (u_min, 1.0)

    print(f"\n{desc}:")
    print(f"  u range: [{u_min:.6f}, 1.0]")
    print(f"  {'Degree':<8} {'Max Rel Err':<15}")
    print(f"  {'-'*25}")

    for degree in [3, 4, 5, 6, 7, 8]:
        try:
            coeffs = fit_polynomial(degree, u_range)
            u_test = np.linspace(u_min, 1.0, 500)
            y_approx = eval_polynomial(coeffs, u_test)
            y_exact = rsqrt_exact(u_test)
            rel_err = np.abs(y_approx - y_exact) / y_exact * 100
            max_err = np.max(rel_err)
            print(f"  {degree:<8} {max_err:>12.4f}%")
        except Exception as e:
            print(f"  {degree:<8} Failed")

# Best case analysis: x ≥ 1 (common for layernorm variance)
print("\n" + "=" * 70)
print("Detailed Analysis: x ∈ [1, 128], u ∈ [0.0078, 1]")
print("=" * 70)

x_min = 1.0
u_min = x_min / 128.0
u_range = (u_min, 1.0)

# Find best degree
print("\nFinding optimal degree:")
for degree in range(3, 12):
    coeffs = fit_polynomial(degree, u_range)
    u_test = np.linspace(u_min, 1.0, 1000)
    y_approx = eval_polynomial(coeffs, u_test)
    y_exact = rsqrt_exact(u_test)
    rel_err = np.abs(y_approx - y_exact) / y_exact * 100
    max_err = np.max(rel_err)
    mean_err = np.mean(rel_err)
    print(f"  Degree {degree}: max_err = {max_err:.4f}%, mean_err = {mean_err:.4f}%")
    if max_err < 1.0:
        print(f"  → Degree {degree} achieves < 1% error!")
        break

# Generate coefficients for degree 6
print("\n--- Degree 6 Polynomial Coefficients ---")
degree = 6
coeffs = fit_polynomial(degree, u_range)
print("rsqrt(u) ≈")
for i, c in enumerate(coeffs):
    power = degree - i
    print(f"  {c:>20.12e} * u^{power}")

# Verification
print("\n--- Verification ---")
SQRT_128_INV = 1.0 / np.sqrt(128)  # ≈ 0.0884
print(f"1/sqrt(128) = {SQRT_128_INV:.6f}")

test_x = [1.0, 2.0, 4.0, 10.0, 50.0, 100.0, 128.0]
print(f"\n{'x':>8} | {'u':>10} | {'rsqrt(u)':>12} | {'rsqrt(x)':>12} | {'Expected':>12} | {'Error':>10}")
print("-" * 80)

for x in test_x:
    u = x / 128.0
    rsqrt_u = eval_polynomial(coeffs, u)
    rsqrt_x = rsqrt_u * SQRT_128_INV
    expected = rsqrt_exact(x)
    err = abs(rsqrt_x - expected) / expected * 100
    print(f"{x:>8.1f} | {u:>10.6f} | {rsqrt_u:>12.6f} | {rsqrt_x:>12.6f} | {expected:>12.6f} | {err:>9.4f}%")

# Fixed-point simulation
print("\n" + "=" * 70)
print("Fixed-Point Simulation (Q48.16)")
print("=" * 70)

SCALE = 65536  # 2^16

def eval_poly_fp_horner(u_int, coeffs_fp):
    """Horner's method in fixed-point."""
    p = coeffs_fp[0]  # Start with highest degree coeff
    for c in coeffs_fp[1:]:
        p = p * u_int // SCALE + c
    return p

# Scale coefficients
coeffs_fp = [int(c * SCALE) for c in coeffs]
print(f"Scaled coefficients: {coeffs_fp}")

# Constant: 1/sqrt(128) in Q48.16
SQRT_128_INV_FP = int(SQRT_128_INV * SCALE)
print(f"1/sqrt(128) in Q48.16: {SQRT_128_INV_FP}")

print(f"\n{'x':>8} | {'x_int':>12} | {'u_int':>10} | {'result':>12} | {'Expected':>12} | {'Error':>10}")
print("-" * 80)

for x in test_x:
    x_int = int(x * SCALE)
    # u = x / 128 = x >> 7 (but we need to be careful about fixed-point)
    # x_int = x * SCALE, so u_int = x_int / 128 = x_int >> 7
    # But u_int should be u * SCALE, so:
    # u = x / 128, u_int = u * SCALE = x * SCALE / 128 = x_int / 128
    u_int = x_int >> 7  # Divide by 128

    # Evaluate polynomial
    rsqrt_u_fp = eval_poly_fp_horner(u_int, coeffs_fp)

    # Multiply by 1/sqrt(128)
    rsqrt_x_fp = rsqrt_u_fp * SQRT_128_INV_FP // SCALE
    rsqrt_x_real = rsqrt_x_fp / SCALE

    expected = rsqrt_exact(x)
    err = abs(rsqrt_x_real - expected) / expected * 100

    print(f"{x:>8.1f} | {x_int:>12} | {u_int:>10} | {rsqrt_x_real:>12.6f} | {expected:>12.6f} | {err:>9.4f}%")

# Communication cost analysis
print("\n" + "=" * 70)
print("Communication Cost Analysis")
print("=" * 70)
print("""
Operations for fixed-scale rsqrt:
1. u = x >> 7          : Local (no communication)
2. Polynomial (deg 6)  : 6 multiplications = 6 rounds
3. * (1/sqrt(128))     : Local (multiply by constant)

Total: ~6 rounds, ~6 * 16 = 96 bytes per element

Comparison:
- CrypTen NR (iters=2): 14 rounds, 288 bytes
- InvertSqrt (MSNZB):   18 rounds, 1120 bytes
- This method:          ~6 rounds, ~96 bytes  ← Much better!
""")
