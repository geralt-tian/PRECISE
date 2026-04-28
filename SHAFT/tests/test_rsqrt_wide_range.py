#!/usr/bin/env python3
"""
Test rsqrt on a wide range of inputs: [0.0001, 128]
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from crypten.mpc.primitives.rsqrt_fixed_lut import rsqrt_fixed_lut_plaintext

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

print("=" * 70)
print("Testing Fixed-Range LUT + NR rsqrt on wide range [0.0001, 128]")
print("=" * 70)

# Test specific values across the range
test_x = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]

print("\nTest with 2 NR iterations:")
print(f"{'x':>10} | {'u=x/128':>12} | {'q':>5} | {'exact':>12} | {'approx':>12} | {'error':>10}")
print("-" * 75)

for x in test_x:
    exact = rsqrt_exact(x)
    approx = rsqrt_fixed_lut_plaintext(x, nr_iters=2)

    # Calculate q for analysis
    u = x / 128.0
    q = int(256 * u)
    q = max(0, min(q, 255))

    err = abs(approx - exact) / exact * 100
    print(f"{x:>10.4f} | {u:>12.6f} | {q:>5} | {exact:>12.6f} | {approx:>12.6f} | {err:>9.4f}%")

# Test error distribution
print("\n" + "=" * 70)
print("Error distribution across different ranges")
print("=" * 70)

ranges = [
    (0.0001, 0.001, "Very small (0.0001-0.001)"),
    (0.001, 0.01, "Small (0.001-0.01)"),
    (0.01, 0.1, "Medium-small (0.01-0.1)"),
    (0.1, 1.0, "Medium (0.1-1.0)"),
    (1.0, 10.0, "Normal (1.0-10.0)"),
    (10.0, 100.0, "Large (10.0-100.0)"),
    (100.0, 128.0, "Very large (100.0-128.0)"),
]

print(f"\n{'Range':<30} | {'Max Error (0NR)':>15} | {'Max Error (1NR)':>15} | {'Max Error (2NR)':>15}")
print("-" * 85)

for x_min, x_max, desc in ranges:
    test_points = np.linspace(x_min, x_max, 100)
    max_err = [0, 0, 0]

    for x in test_points:
        exact = rsqrt_exact(x)
        for nr in range(3):
            approx = rsqrt_fixed_lut_plaintext(x, nr_iters=nr)
            err = abs(approx - exact) / exact * 100
            max_err[nr] = max(max_err[nr], err)

    print(f"{desc:<30} | {max_err[0]:>14.4f}% | {max_err[1]:>14.4f}% | {max_err[2]:>14.4f}%")

# Problem analysis for small values
print("\n" + "=" * 70)
print("Analysis: Why small values have high error")
print("=" * 70)

print("""
For x < 1/128 = 0.0078125:
  u = x / 128 < 1/128^2 = 0.000061
  256 * u < 0.0156
  q = floor(256 * u) = 0

All values x < 0.0078 map to the same bucket (q=0)!
This causes the LUT approximation to be very poor for small x.

The LUT is designed for x ∈ [1, 128], not for x < 1.
""")

# Check the actual bucket usage
print("\nBucket usage analysis:")
print(f"{'x':>10} | {'u':>12} | {'256u':>12} | {'q':>5} | {'u_bucket':>12}")
print("-" * 60)

for x in [0.0001, 0.001, 0.005, 0.0078, 0.01, 0.1, 1.0]:
    u = x / 128.0
    t = 256 * u
    q = int(t)
    q = max(0, min(q, 255))
    u_bucket = (q + 0.5) / 256
    print(f"{x:>10.4f} | {u:>12.8f} | {t:>12.6f} | {q:>5} | {u_bucket:>12.8f}")

# Solution: Extend the range
print("\n" + "=" * 70)
print("Solution: Extend input range support")
print("=" * 70)

print("""
Option 1: Increase LUT size
  - Use 1024 or 4096 buckets
  - Covers smaller u values with finer granularity

Option 2: Use smaller divisor
  - Instead of u = x / 128, use u = x / X_MAX
  - Where X_MAX is the actual maximum input

Option 3: Two-stage approach
  - First: normalize x to [1, 128] using bit shifts
  - Then: apply the fixed-range algorithm
  - This is essentially the MSNZB approach

Option 4: Adjust the algorithm parameters
  - Change divisor from 128 to a larger value (e.g., 16384)
  - This maps x ∈ [0.0001, 128] to u ∈ [6.1e-9, 0.0078]
  - But then u is always very small, need different LUT design
""")

# Test with adjusted parameters for wider range
print("\n" + "=" * 70)
print("Testing with extended range parameters")
print("=" * 70)

def rsqrt_extended_range(x_real, nr_iters=2):
    """
    Extended range rsqrt for x ∈ [0.0001, 128].
    Uses u = x / 16384, so u ∈ [6.1e-9, 0.0078].
    Then uses 256 buckets to cover this range.
    """
    import math

    SCALE = 65536
    DIV_FACTOR = 16384  # Larger divisor for wider input range
    N = 256

    if x_real <= 0:
        return 0

    x_int = int(round(x_real * SCALE))

    # u = x / DIV_FACTOR
    u_int = x_int * SCALE // DIV_FACTOR  # Keep more precision

    # q = floor(N * u / u_max) where u_max = 128 / DIV_FACTOR = 0.0078125
    # Simplified: q = floor(N * x / 128)
    q = (N * x_int) // (128 * SCALE)
    q = max(0, min(q, N - 1))

    # LUT for this range
    u_max = 128.0 / DIV_FACTOR  # 0.0078125
    u_bucket = (q + 0.5) / N * u_max
    y0 = 1.0 / math.sqrt(u_bucket)
    y0_int = int(round(y0 * SCALE))

    # Newton-Raphson
    u_real = x_real / DIV_FACTOR
    y_int = y0_int
    for _ in range(nr_iters):
        u_scaled = int(u_real * SCALE)
        y2 = y_int * y_int
        uy2 = (u_scaled * y2) >> (2 * 16)
        three = 3 * SCALE
        w = three - uy2
        z = y_int * w
        y_int = (z >> 16) >> 1

    # Scale back
    c_div = 1.0 / math.sqrt(DIV_FACTOR)
    c_div_int = int(round(c_div * SCALE))
    result_int = (y_int * c_div_int) >> 16

    return result_int / SCALE

print("\nTest extended range algorithm:")
print(f"{'x':>10} | {'exact':>12} | {'approx':>12} | {'error':>10}")
print("-" * 55)

for x in [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 128.0]:
    exact = rsqrt_exact(x)
    approx = rsqrt_extended_range(x, nr_iters=2)
    err = abs(approx - exact) / exact * 100 if approx > 0 else float('inf')
    print(f"{x:>10.4f} | {exact:>12.6f} | {approx:>12.6f} | {err:>9.4f}%")

# Summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("""
For the original algorithm (u = x / 128):
  - Works well for x ∈ [1, 128]: max error ~0.05% with 2 NR
  - For x < 1: error increases as x decreases
  - For x < 0.01: error can exceed 50%

Reason:
  - LUT designed for u ∈ [1/128, 1]
  - For x < 1, u < 1/128, all map to bucket 0

For LayerNorm applications:
  - Input is variance + epsilon, typically > 1e-5
  - After summing squared values, usually > 0.01
  - The [1, 128] range is typically sufficient

If wider range is needed:
  - Option 1: Use MSNZB-based normalization (more rounds)
  - Option 2: Adjust divisor based on expected input range
  - Option 3: Use piecewise LUT for different magnitude ranges
""")
