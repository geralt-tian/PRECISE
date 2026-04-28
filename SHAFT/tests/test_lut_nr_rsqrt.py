#!/usr/bin/env python3
"""
Fixed-scale + LUT initial + Newton-Raphson for rsqrt.

Algorithm:
1. u = x / 64  (fixed scaling, local operation)
2. y0 = LUT[bucket(u)]  (one-hot LUT lookup)
3. y = y0 * (3 - u * y0^2) / 2  (1-2 NR iterations)

This combines:
- Fixed scaling (no MSNZB needed)
- LUT for good initial value (handles rsqrt's wild variation)
- NR for fast convergence to high precision
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

def nr_iteration(y, u):
    """One Newton-Raphson iteration: y = y * (3 - u * y^2) / 2"""
    return y * (3 - u * y * y) / 2

print("=" * 70)
print("Fixed-Scale + LUT + Newton-Raphson for rsqrt")
print("=" * 70)

# Configuration
SCALE_FACTOR = 64  # u = x / 64
X_MIN = 1.0
X_MAX = 128.0
NUM_BUCKETS = 16  # LUT size

print(f"\nConfiguration:")
print(f"  x range: [{X_MIN}, {X_MAX}]")
print(f"  u = x / {SCALE_FACTOR}")
print(f"  u range: [{X_MIN/SCALE_FACTOR:.4f}, {X_MAX/SCALE_FACTOR:.4f}]")
print(f"  LUT buckets: {NUM_BUCKETS}")

# Build LUT
# u ∈ [1/64, 2] = [0.0156, 2]
# Divide into NUM_BUCKETS equal intervals
u_min = X_MIN / SCALE_FACTOR
u_max = X_MAX / SCALE_FACTOR
bucket_width = (u_max - u_min) / NUM_BUCKETS

print(f"\n--- LUT Construction ---")
print(f"  u range: [{u_min:.4f}, {u_max:.4f}]")
print(f"  bucket width: {bucket_width:.4f}")

LUT = []
print(f"\n  {'Bucket':<8} {'u_lo':<10} {'u_hi':<10} {'u_mid':<10} {'rsqrt(u_mid)':<12}")
print("  " + "-" * 55)

for i in range(NUM_BUCKETS):
    u_lo = u_min + i * bucket_width
    u_hi = u_min + (i + 1) * bucket_width
    u_mid = (u_lo + u_hi) / 2
    lut_val = rsqrt_exact(u_mid)
    LUT.append(lut_val)
    print(f"  {i:<8} {u_lo:<10.4f} {u_hi:<10.4f} {u_mid:<10.4f} {lut_val:<12.6f}")

# Test accuracy
print(f"\n--- Accuracy Test ---")
print(f"{'x':>8} | {'u':>8} | {'bucket':>6} | {'y0 (LUT)':>10} | {'y1 (1 NR)':>10} | {'y2 (2 NR)':>10} | {'exact':>10} | {'err0':>8} | {'err1':>8} | {'err2':>8}")
print("-" * 115)

test_x = [1, 2, 4, 8, 16, 32, 50, 64, 100, 128]
errors_0 = []
errors_1 = []
errors_2 = []

for x in test_x:
    u = x / SCALE_FACTOR

    # Find bucket
    bucket = int((u - u_min) / bucket_width)
    bucket = max(0, min(bucket, NUM_BUCKETS - 1))

    # LUT lookup
    y0 = LUT[bucket]

    # NR iterations
    y1 = nr_iteration(y0, u)
    y2 = nr_iteration(y1, u)

    # Scale back: rsqrt(x) = rsqrt(u * 64) = rsqrt(u) / sqrt(64) = rsqrt(u) / 8
    scale = 1.0 / np.sqrt(SCALE_FACTOR)
    rsqrt_x_0 = y0 * scale
    rsqrt_x_1 = y1 * scale
    rsqrt_x_2 = y2 * scale

    exact = rsqrt_exact(x)

    err0 = abs(rsqrt_x_0 - exact) / exact * 100
    err1 = abs(rsqrt_x_1 - exact) / exact * 100
    err2 = abs(rsqrt_x_2 - exact) / exact * 100

    errors_0.append(err0)
    errors_1.append(err1)
    errors_2.append(err2)

    print(f"{x:>8} | {u:>8.4f} | {bucket:>6} | {rsqrt_x_0:>10.6f} | {rsqrt_x_1:>10.6f} | {rsqrt_x_2:>10.6f} | {exact:>10.6f} | {err0:>7.2f}% | {err1:>7.4f}% | {err2:>7.6f}%")

print(f"\nMax errors:")
print(f"  LUT only (y0):     {max(errors_0):.2f}%")
print(f"  + 1 NR iter (y1):  {max(errors_1):.4f}%")
print(f"  + 2 NR iters (y2): {max(errors_2):.6f}%")

# Test with more buckets
print("\n" + "=" * 70)
print("Effect of LUT Size")
print("=" * 70)

for num_buckets in [4, 8, 16, 32]:
    bucket_width = (u_max - u_min) / num_buckets
    lut = []
    for i in range(num_buckets):
        u_mid = u_min + (i + 0.5) * bucket_width
        lut.append(rsqrt_exact(u_mid))

    max_err_0 = 0
    max_err_1 = 0
    max_err_2 = 0

    for x in np.linspace(X_MIN, X_MAX, 100):
        u = x / SCALE_FACTOR
        bucket = int((u - u_min) / bucket_width)
        bucket = max(0, min(bucket, num_buckets - 1))

        y0 = lut[bucket]
        y1 = nr_iteration(y0, u)
        y2 = nr_iteration(y1, u)

        scale = 1.0 / np.sqrt(SCALE_FACTOR)
        exact = rsqrt_exact(x)

        err0 = abs(y0 * scale - exact) / exact * 100
        err1 = abs(y1 * scale - exact) / exact * 100
        err2 = abs(y2 * scale - exact) / exact * 100

        max_err_0 = max(max_err_0, err0)
        max_err_1 = max(max_err_1, err1)
        max_err_2 = max(max_err_2, err2)

    print(f"LUT size {num_buckets:>2}: LUT_err={max_err_0:>6.2f}%, 1NR_err={max_err_1:>8.4f}%, 2NR_err={max_err_2:>10.6f}%")

# Communication cost analysis
print("\n" + "=" * 70)
print("Communication Cost Analysis")
print("=" * 70)

print("""
Algorithm (with 16-bucket LUT):

1. u = x / 64 = x >> 6           : Local (0 rounds)
2. bucket = floor((u - u_min) / w): Need comparison or LUT index
3. y0 = LUT[bucket]              : One-hot selection (need MPC)
4. y1 = y0 * (3 - u*y0^2) / 2    : 2 multiplications (2 rounds)
5. y = y1 / sqrt(64)             : Local (0 rounds)

Issue: Step 2-3 needs to select from LUT based on u value.

Option A: Use comparisons to determine bucket
  - 16 buckets = 4 comparisons (parallel) = 4-8 rounds

Option B: Use fixed buckets based on bit positions
  - If buckets are power-of-2 aligned, can use bit extraction
  - Similar to MSNZB but simpler

Option C: Use piecewise polynomial instead of LUT
  - Coefficients selected by one-hot from MSNZB
""")

# Test with power-of-2 buckets
print("\n" + "=" * 70)
print("Power-of-2 Bucket Boundaries (compatible with bit extraction)")
print("=" * 70)

# For u ∈ [0.0156, 2], use boundaries at powers of 2
# u in [2^-6, 2^-5) -> bucket 0
# u in [2^-5, 2^-4) -> bucket 1
# ...
# u in [2^0, 2^1) -> bucket 6

print("Using power-of-2 boundaries:")
boundaries = [2**i for i in range(-6, 2)]  # 2^-6 to 2^1
print(f"Boundaries: {[f'{b:.4f}' for b in boundaries]}")

lut_pow2 = []
for i in range(len(boundaries) - 1):
    u_lo = boundaries[i]
    u_hi = boundaries[i + 1]
    u_mid = np.sqrt(u_lo * u_hi)  # geometric mean for power-of-2
    lut_pow2.append(rsqrt_exact(u_mid))
    print(f"  Bucket {i}: u in [{u_lo:.4f}, {u_hi:.4f}), y0 = {lut_pow2[-1]:.6f}")

print("\nTest with power-of-2 buckets:")
print(f"{'x':>8} | {'u':>8} | {'bucket':>6} | {'y0':>10} | {'y1':>10} | {'exact':>10} | {'err1':>10}")
print("-" * 80)

for x in test_x:
    u = x / SCALE_FACTOR

    # Find bucket using log2
    import math
    if u < boundaries[0]:
        bucket = 0
    elif u >= boundaries[-1]:
        bucket = len(boundaries) - 2
    else:
        bucket = int(math.floor(math.log2(u))) + 6  # offset for 2^-6
        bucket = max(0, min(bucket, len(lut_pow2) - 1))

    y0 = lut_pow2[bucket]
    y1 = nr_iteration(y0, u)

    scale = 1.0 / np.sqrt(SCALE_FACTOR)
    rsqrt_x_1 = y1 * scale
    exact = rsqrt_exact(x)

    err1 = abs(rsqrt_x_1 - exact) / exact * 100

    print(f"{x:>8} | {u:>8.4f} | {bucket:>6} | {y0*scale:>10.6f} | {rsqrt_x_1:>10.6f} | {exact:>10.6f} | {err1:>9.4f}%")
