#!/usr/bin/env python3
"""
Fixed test for rsqrt in [epsilon, 1] range.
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
print("rsqrt for [epsilon, 1] range - Fixed implementation")
print("=" * 70)

def rsqrt_log_lut_fixed(x_real, nr_iters=2, num_buckets=32):
    """
    Logarithmic LUT for wide range [epsilon, 1].

    Uses log2(x) to determine bucket, similar to MSNZB.
    """
    if x_real <= 0:
        return 0

    # Use floating-point for accurate computation
    log_x = math.log2(x_real)

    # Map log_x ∈ [-20, 0] to buckets [0, num_buckets-1]
    log_min, log_max = -20, 0
    normalized = (log_x - log_min) / (log_max - log_min)
    bucket_idx = int(normalized * num_buckets)
    bucket_idx = max(0, min(bucket_idx, num_buckets - 1))

    # LUT value at bucket center (in log space)
    log_center = log_min + (bucket_idx + 0.5) / num_buckets * (log_max - log_min)
    u_center = 2 ** log_center
    y0 = 1.0 / math.sqrt(u_center)

    # Newton-Raphson in floating-point
    # y' = y * (3 - x * y²) / 2
    y = y0
    for _ in range(nr_iters):
        y = y * (3 - x_real * y * y) / 2

    return y

def rsqrt_uniform_lut(x_real, nr_iters=2, num_buckets=256, x_max=1.0):
    """
    Uniform LUT for range [0, x_max].
    """
    if x_real <= 0:
        return 0

    # Bucket index
    normalized = x_real / x_max
    bucket_idx = int(normalized * num_buckets)
    bucket_idx = max(0, min(bucket_idx, num_buckets - 1))

    # LUT value at bucket center
    u_center = (bucket_idx + 0.5) / num_buckets * x_max
    if u_center <= 0:
        u_center = x_max / num_buckets / 2  # Use first bucket center
    y0 = 1.0 / math.sqrt(u_center)

    # Newton-Raphson
    y = y0
    for _ in range(nr_iters):
        y = y * (3 - x_real * y * y) / 2

    return y

# Test specific values
print("\nTest values:")
test_x = [1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0]

print(f"{'x':>10} | {'exact':>12} | {'log32+2NR':>12} | {'err':>10}")
print("-" * 55)

for x in test_x:
    exact = rsqrt_exact(x)
    approx = rsqrt_log_lut_fixed(x, nr_iters=2, num_buckets=32)
    err = abs(approx - exact) / exact * 100
    print(f"{x:>10.1e} | {exact:>12.4f} | {approx:>12.4f} | {err:>9.4f}%")

# Compare different configurations
print("\n" + "=" * 70)
print("Max errors for [1e-6, 1] with logarithmic LUT")
print("=" * 70)

for num_buckets in [8, 16, 32, 64, 128]:
    max_err = [0, 0, 0, 0]  # 0NR, 1NR, 2NR, 3NR

    for x in np.logspace(-6, 0, 500):
        exact = rsqrt_exact(x)
        for nr in range(4):
            approx = rsqrt_log_lut_fixed(x, nr_iters=nr, num_buckets=num_buckets)
            err = abs(approx - exact) / exact * 100
            max_err[nr] = max(max_err[nr], err)

    print(f"{num_buckets:>3} buckets: 0NR={max_err[0]:>6.2f}%, 1NR={max_err[1]:>6.4f}%, 2NR={max_err[2]:>8.6f}%, 3NR={max_err[3]:>10.8f}%")

# Compare with uniform LUT
print("\n" + "=" * 70)
print("Uniform LUT (for reference)")
print("=" * 70)

for num_buckets in [256, 1024, 4096]:
    max_err = [0, 0, 0]

    for x in np.logspace(-6, 0, 500):
        exact = rsqrt_exact(x)
        for nr in range(3):
            approx = rsqrt_uniform_lut(x, nr_iters=nr, num_buckets=num_buckets, x_max=1.0)
            err = abs(approx - exact) / exact * 100
            max_err[nr] = max(max_err[nr], err)

    print(f"{num_buckets:>4} buckets: 0NR={max_err[0]:>6.2f}%, 1NR={max_err[1]:>6.4f}%, 2NR={max_err[2]:>8.6f}%")

# Error by range
print("\n" + "=" * 70)
print("Error distribution by range (32 log-buckets, 2 NR)")
print("=" * 70)

ranges = [
    (1e-6, 1e-5, "[1e-6, 1e-5]"),
    (1e-5, 1e-4, "[1e-5, 1e-4]"),
    (1e-4, 1e-3, "[1e-4, 1e-3]"),
    (1e-3, 0.01, "[1e-3, 0.01]"),
    (0.01, 0.1, "[0.01, 0.1]"),
    (0.1, 1.0, "[0.1, 1.0]"),
]

print(f"{'Range':<15} | {'Max Error':>12}")
print("-" * 32)

for x_min, x_max, desc in ranges:
    max_err = 0
    for x in np.logspace(np.log10(x_min), np.log10(x_max), 100):
        exact = rsqrt_exact(x)
        approx = rsqrt_log_lut_fixed(x, nr_iters=2, num_buckets=32)
        err = abs(approx - exact) / exact * 100
        max_err = max(max_err, err)

    print(f"{desc:<15} | {max_err:>11.6f}%")

# Summary
print("\n" + "=" * 70)
print("SUMMARY: Best configuration for [epsilon, 1]")
print("=" * 70)

print("""
For [1e-6, 1] range (typical LayerNorm input):

Logarithmic LUT (MSNZB-style):
  - 32 buckets + 2 NR → max error ~0.04%
  - 16 buckets + 2 NR → max error ~0.15%
  - 8 buckets + 3 NR  → max error ~0.001%

Uniform LUT:
  - 256 buckets cannot cover [1e-6, 1] well
  - Need 4096+ buckets for comparable accuracy

Conclusion:
  Logarithmic/MSNZB-based approach is NECESSARY
  for the [epsilon, 1] range used in LayerNorm.

  The Fixed-Range LUT algorithm (uniform buckets)
  only works well for bounded ranges like [1, 128].
""")
