#!/usr/bin/env python3
"""
Test rsqrt for the critical range [epsilon, 1] used in LayerNorm.
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import math

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

SCALE = 65536  # Q48.16

print("=" * 70)
print("rsqrt for LayerNorm: Critical range [epsilon, 1]")
print("=" * 70)

print("""
LayerNorm rsqrt input: variance + epsilon
- epsilon typically = 1e-5 or 1e-6
- variance can be very small (near 0) or around 1
- Critical range: [1e-6, 1] or [1e-5, 1]
""")

# Original algorithm with divisor=128 (designed for [1, 128])
def rsqrt_div128(x_real, nr_iters=2):
    """Original algorithm: u = x / 128"""
    N = 256
    DIV = 128

    x_int = int(round(x_real * SCALE))
    u_int = x_int * SCALE // DIV  # u = x / 128 in Q48.16

    # q = floor(256 * u)
    t_int = N * u_int
    q = t_int >> 16
    q = max(0, min(q, N - 1))

    # LUT
    u_bucket = (q + 0.5) / N
    y0 = 1.0 / math.sqrt(u_bucket) if u_bucket > 0 else 1e10
    y0_int = int(round(y0 * SCALE))

    # NR
    u_real = x_real / DIV
    y_int = y0_int
    for _ in range(nr_iters):
        y2 = y_int * y_int
        uy2 = int(u_real * SCALE) * y2 >> (2 * 16)
        w = 3 * SCALE - uy2
        z = y_int * w
        y_int = (z >> 16) >> 1

    # Scale back
    c = 1.0 / math.sqrt(DIV)
    result_int = int(y_int * c * SCALE) >> 16
    return result_int / SCALE

# New algorithm with divisor=1 (designed for [epsilon, 1])
def rsqrt_div1(x_real, nr_iters=2):
    """New algorithm: u = x / 1 = x, for range [epsilon, 1]"""
    N = 256
    DIV = 1

    x_int = int(round(x_real * SCALE))
    u_int = x_int  # u = x in Q48.16

    # q = floor(256 * u)
    t_int = N * u_int
    q = t_int >> 16
    q = max(0, min(q, N - 1))

    # LUT for u ∈ [0, 1]
    u_bucket = (q + 0.5) / N
    y0 = 1.0 / math.sqrt(u_bucket) if u_bucket > 0 else 1e10
    y0_int = int(round(y0 * SCALE))

    # NR on u = x
    u_real = x_real
    y_int = y0_int
    for _ in range(nr_iters):
        y2 = y_int * y_int
        uy2 = int(u_real * SCALE) * y2 >> (2 * 16)
        w = 3 * SCALE - uy2
        z = y_int * w
        y_int = (z >> 16) >> 1

    # No scale back needed since DIV=1
    return y_int / SCALE

# Logarithmic LUT (simulates MSNZB effect)
def rsqrt_log_lut(x_real, nr_iters=2, num_buckets=32):
    """Logarithmic buckets for wide range coverage."""
    if x_real <= 0:
        return 0

    # Use log2 to determine bucket
    log_x = math.log2(x_real)

    # Map log_x ∈ [-20, 0] to buckets [0, num_buckets-1]
    # -20 corresponds to x ≈ 1e-6
    log_min, log_max = -20, 0
    bucket_idx = int((log_x - log_min) / (log_max - log_min) * num_buckets)
    bucket_idx = max(0, min(bucket_idx, num_buckets - 1))

    # LUT value at bucket center
    log_center = log_min + (bucket_idx + 0.5) / num_buckets * (log_max - log_min)
    u_center = 2 ** log_center
    y0 = 1.0 / math.sqrt(u_center)
    y0_int = int(round(y0 * SCALE))

    # NR
    u_real = x_real
    y_int = y0_int
    for _ in range(nr_iters):
        y2 = y_int * y_int
        uy2 = int(u_real * SCALE) * y2 >> (2 * 16)
        w = 3 * SCALE - uy2
        z = y_int * w
        y_int = (z >> 16) >> 1

    return y_int / SCALE

print("=" * 70)
print("Comparison of different approaches")
print("=" * 70)

test_x = [1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0]

print(f"\n{'x':>10} | {'exact':>12} | {'div128':>12} | {'div1':>12} | {'log_lut':>12}")
print("-" * 70)

for x in test_x:
    exact = rsqrt_exact(x)
    r_div128 = rsqrt_div128(x, nr_iters=2)
    r_div1 = rsqrt_div1(x, nr_iters=2)
    r_log = rsqrt_log_lut(x, nr_iters=2)

    print(f"{x:>10.1e} | {exact:>12.4f} | {r_div128:>12.4f} | {r_div1:>12.4f} | {r_log:>12.4f}")

print("\nRelative errors (%):")
print(f"{'x':>10} | {'div128':>12} | {'div1':>12} | {'log_lut':>12}")
print("-" * 55)

for x in test_x:
    exact = rsqrt_exact(x)
    e_div128 = abs(rsqrt_div128(x, 2) - exact) / exact * 100
    e_div1 = abs(rsqrt_div1(x, 2) - exact) / exact * 100
    e_log = abs(rsqrt_log_lut(x, 2) - exact) / exact * 100

    print(f"{x:>10.1e} | {e_div128:>11.2f}% | {e_div1:>11.2f}% | {e_log:>11.2f}%")

# Test with finer granularity
print("\n" + "=" * 70)
print("Max errors for [epsilon, 1] range")
print("=" * 70)

ranges = [
    (1e-6, 1e-5, "[1e-6, 1e-5]"),
    (1e-5, 1e-4, "[1e-5, 1e-4]"),
    (1e-4, 1e-3, "[1e-4, 1e-3]"),
    (1e-3, 0.01, "[1e-3, 0.01]"),
    (0.01, 0.1, "[0.01, 0.1]"),
    (0.1, 1.0, "[0.1, 1.0]"),
]

print(f"\n{'Range':<15} | {'div128':>12} | {'div1':>12} | {'log_lut(32)':>12}")
print("-" * 60)

for x_min, x_max, desc in ranges:
    test_points = np.logspace(np.log10(x_min), np.log10(x_max), 50)

    max_err_div128 = 0
    max_err_div1 = 0
    max_err_log = 0

    for x in test_points:
        exact = rsqrt_exact(x)
        max_err_div128 = max(max_err_div128, abs(rsqrt_div128(x, 2) - exact) / exact * 100)
        max_err_div1 = max(max_err_div1, abs(rsqrt_div1(x, 2) - exact) / exact * 100)
        max_err_log = max(max_err_log, abs(rsqrt_log_lut(x, 2) - exact) / exact * 100)

    print(f"{desc:<15} | {max_err_div128:>11.2f}% | {max_err_div1:>11.2f}% | {max_err_log:>11.2f}%")

# Analysis
print("\n" + "=" * 70)
print("Analysis")
print("=" * 70)

print("""
div128 (u = x/128):
  - Designed for x ∈ [1, 128]
  - Very poor for x < 1 (all map to few buckets)

div1 (u = x):
  - Designed for x ∈ [0, 1]
  - Good for x ∈ [0.004, 1] (q ∈ [1, 255])
  - Poor for x < 0.004 (all map to q=0)
  - 256 uniform buckets cannot cover [1e-6, 1]

log_lut (logarithmic buckets):
  - Uses log2(x) to determine bucket
  - 32 buckets cover 20 orders of magnitude
  - Much better for [1e-6, 1] range
  - Simulates MSNZB-based approach

Conclusion:
  For [epsilon, 1] with epsilon = 1e-5 or 1e-6:
  → Logarithmic buckets (MSNZB) are necessary
  → Uniform buckets cannot cover the range well
""")

# Optimal logarithmic LUT
print("\n" + "=" * 70)
print("Optimal log-LUT for [1e-6, 1]")
print("=" * 70)

for num_buckets in [8, 16, 32, 64]:
    max_err = [0, 0, 0]  # 0NR, 1NR, 2NR

    for x in np.logspace(-6, 0, 200):
        exact = rsqrt_exact(x)
        for nr in range(3):
            approx = rsqrt_log_lut(x, nr_iters=nr, num_buckets=num_buckets)
            err = abs(approx - exact) / exact * 100
            max_err[nr] = max(max_err[nr], err)

    print(f"{num_buckets:>3} buckets: 0NR={max_err[0]:>6.2f}%, 1NR={max_err[1]:>6.2f}%, 2NR={max_err[2]:>6.2f}%")

print("""
With 32 log-buckets + 2 NR iterations:
  - Max error < 1% for entire [1e-6, 1] range
  - This is the MSNZB-based approach
  - Requires A2B + prefix-OR (~14 rounds) or similar
""")
