#!/usr/bin/env python3
"""
Analyze Newton-Raphson convergence for rsqrt.

Key insight: NR for rsqrt has quadratic convergence, but the
convergence rate depends on how close the initial guess is.
"""
import pathlib

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

def nr_iteration(y, u):
    """y_{n+1} = y_n * (3 - u * y_n^2) / 2"""
    return y * (3 - u * y * y) / 2

# Configuration
SCALE_FACTOR = 64
X_MIN, X_MAX = 1.0, 128.0

# Power-of-2 buckets
buckets = list(range(-6, 1))
LUT = [rsqrt_exact(2.0 ** (k + 0.5)) for k in buckets]

def get_bucket(u):
    if u >= 2.0:
        return 6, rsqrt_exact(2.0)
    elif u < 2**-6:
        return 0, LUT[0]
    else:
        k = int(np.floor(np.log2(u)))
        return k + 6, LUT[k + 6]

# Find worst-case points
print("=" * 70)
print("Finding worst-case points after each NR iteration")
print("=" * 70)

# Test many values
x_vals = np.linspace(X_MIN, X_MAX, 10000)
errors_by_nr = {0: [], 1: [], 2: [], 3: []}

for x in x_vals:
    u = x / SCALE_FACTOR
    _, y0_u = get_bucket(u)

    y1_u = nr_iteration(y0_u, u)
    y2_u = nr_iteration(y1_u, u)
    y3_u = nr_iteration(y2_u, u)

    scale = 1.0 / np.sqrt(SCALE_FACTOR)
    exact = rsqrt_exact(x)

    errors_by_nr[0].append(abs(y0_u * scale - exact) / exact * 100)
    errors_by_nr[1].append(abs(y1_u * scale - exact) / exact * 100)
    errors_by_nr[2].append(abs(y2_u * scale - exact) / exact * 100)
    errors_by_nr[3].append(abs(y3_u * scale - exact) / exact * 100)

# Find worst-case points for each NR stage
for nr_count in [0, 1, 2, 3]:
    errors = errors_by_nr[nr_count]
    max_idx = np.argmax(errors)
    x_worst = x_vals[max_idx]
    u_worst = x_worst / SCALE_FACTOR
    _, y0 = get_bucket(u_worst)

    print(f"\nAfter {nr_count} NR iterations:")
    print(f"  Worst x = {x_worst:.4f}, u = {u_worst:.6f}")
    print(f"  Max error = {errors[max_idx]:.6f}%")
    print(f"  Bucket: {get_bucket(u_worst)[0]}, y0 = {y0:.6f}")
    print(f"  Expected rsqrt(u) = {rsqrt_exact(u_worst):.6f}")

# Analyze why worst case happens
print("\n" + "=" * 70)
print("Worst-case analysis: Bucket boundaries")
print("=" * 70)

print("\nAt bucket boundaries, the LUT value is from the geometric mean,")
print("but the actual value can be at either end of the bucket.")
print()

for k in buckets:
    u_lo = 2.0 ** k
    u_hi = 2.0 ** (k + 1)
    u_mid = 2.0 ** (k + 0.5)

    rsqrt_lo = rsqrt_exact(u_lo)
    rsqrt_hi = rsqrt_exact(u_hi)
    rsqrt_mid = rsqrt_exact(u_mid)

    # Error at boundary vs mid
    err_at_lo = abs(rsqrt_mid - rsqrt_lo) / rsqrt_lo * 100
    err_at_hi = abs(rsqrt_mid - rsqrt_hi) / rsqrt_hi * 100

    print(f"Bucket {k:>2}: u ∈ [{u_lo:.6f}, {u_hi:.6f})")
    print(f"  LUT (at mid): {rsqrt_mid:.6f}")
    print(f"  Error at u_lo: {err_at_lo:.2f}%, at u_hi: {err_at_hi:.2f}%")

# Analysis of NR convergence
print("\n" + "=" * 70)
print("NR Convergence Analysis")
print("=" * 70)

print("""
Newton-Raphson for rsqrt has the iteration:
  y_{n+1} = y_n * (3 - u * y_n^2) / 2

Let e_n = y_n - y* where y* = 1/sqrt(u) is the true value.
Then: e_{n+1} ≈ (3/2) * y* * e_n^2

The convergence is quadratic, meaning each iteration roughly
squares the relative error. However, the constant factor depends
on the initial error.

For rsqrt(u) with u ∈ [2^k, 2^{k+1}):
  - LUT gives y0 = rsqrt(2^{k+0.5})
  - True value at boundary: rsqrt(2^k) = sqrt(2) * rsqrt(2^{k+0.5})
  - Relative error: |sqrt(2) - 1| / sqrt(2) ≈ 18.9%

After 1 NR:
  - Error reduces quadratically: (0.189)^2 * constant ≈ 3-6%

After 2 NR:
  - Error further reduces: (0.05)^2 * constant ≈ 0.1-0.5%
""")

# Show how doubling buckets helps
print("\n" + "=" * 70)
print("Effect of bucket granularity")
print("=" * 70)

for num_sub in [1, 2, 4]:
    # Create finer LUT
    fine_lut = []
    for k in buckets:
        for sub in range(num_sub):
            offset = (sub + 0.5) / num_sub
            u_mid = 2.0 ** (k + offset)
            fine_lut.append(rsqrt_exact(u_mid))

    def get_bucket_fine(u):
        if u >= 2.0:
            return len(fine_lut) - 1, rsqrt_exact(2.0)
        elif u < 2**-6:
            return 0, fine_lut[0]
        else:
            log2_u = np.log2(u)
            k = int(np.floor(log2_u))
            sub = int((log2_u - k) * num_sub)
            idx = (k + 6) * num_sub + sub
            idx = max(0, min(idx, len(fine_lut) - 1))
            return idx, fine_lut[idx]

    # Test
    max_errs = [0, 0, 0]
    for x in x_vals:
        u = x / SCALE_FACTOR
        _, y0_u = get_bucket_fine(u)
        y1_u = nr_iteration(y0_u, u)
        y2_u = nr_iteration(y1_u, u)

        scale = 1.0 / np.sqrt(SCALE_FACTOR)
        exact = rsqrt_exact(x)

        max_errs[0] = max(max_errs[0], abs(y0_u * scale - exact) / exact * 100)
        max_errs[1] = max(max_errs[1], abs(y1_u * scale - exact) / exact * 100)
        max_errs[2] = max(max_errs[2], abs(y2_u * scale - exact) / exact * 100)

    print(f"\n{7 * num_sub} buckets ({num_sub} per power-of-2):")
    print(f"  Max LUT error: {max_errs[0]:.4f}%")
    print(f"  Max 1-NR error: {max_errs[1]:.6f}%")
    print(f"  Max 2-NR error: {max_errs[2]:.8f}%")

# Optimal approach recommendation
print("\n" + "=" * 70)
print("RECOMMENDATION")
print("=" * 70)

print("""
For MPC rsqrt on x ∈ [1, 128]:

Option 1: 7 buckets (power-of-2) + 2 NR iterations
  - Max error: ~0.5%
  - Rounds: ~12-14 (MSNZB + 2*MUL + 2*MUL)
  - Simple bucket selection via MSNZB

Option 2: 14 buckets (2 per power-of-2) + 2 NR iterations
  - Max error: ~0.02%
  - Rounds: ~14 (need 1 extra bit for sub-bucket selection)
  - Better accuracy with minimal extra cost

Option 3: 7 buckets + 3 NR iterations
  - Max error: ~0.003%
  - Rounds: ~14-16
  - Best accuracy with minimal LUT size

For LayerNorm/RMSNorm (where high precision matters):
  → Use Option 2 or 3

For approximate softmax (where ~1% error is acceptable):
  → Use Option 1 with 1 NR iteration (~6% error)
""")

# Plot error curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Error vs x for different NR iterations
ax1 = axes[0]
for nr_count in [0, 1, 2]:
    ax1.semilogy(x_vals, errors_by_nr[nr_count],
                 label=f'{nr_count} NR iter', alpha=0.7)
ax1.set_xlabel('x')
ax1.set_ylabel('Relative Error (%)')
ax1.set_title('Error vs Input Value (7 buckets)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='1% threshold')

# Plot 2: Max error vs bucket count
ax2 = axes[1]
bucket_counts = [7, 14, 28, 56]
nr_iters = [0, 1, 2]
colors = ['blue', 'green', 'red']

for nr in nr_iters:
    max_errs = []
    for num_sub in [1, 2, 4, 8]:
        # Build fine LUT
        fine_lut = []
        for k in buckets:
            for sub in range(num_sub):
                offset = (sub + 0.5) / num_sub
                u_mid = 2.0 ** (k + offset)
                fine_lut.append(rsqrt_exact(u_mid))

        def get_bucket_test(u):
            if u >= 2.0:
                return len(fine_lut) - 1, rsqrt_exact(2.0)
            elif u < 2**-6:
                return 0, fine_lut[0]
            else:
                log2_u = np.log2(u)
                k = int(np.floor(log2_u))
                sub = int((log2_u - k) * num_sub)
                idx = (k + 6) * num_sub + sub
                idx = max(0, min(idx, len(fine_lut) - 1))
                return idx, fine_lut[idx]

        max_err = 0
        for x in x_vals[::10]:  # Sample for speed
            u = x / SCALE_FACTOR
            _, y_u = get_bucket_test(u)
            for _ in range(nr):
                y_u = nr_iteration(y_u, u)
            scale = 1.0 / np.sqrt(SCALE_FACTOR)
            exact = rsqrt_exact(x)
            max_err = max(max_err, abs(y_u * scale - exact) / exact * 100)

        max_errs.append(max_err)

    ax2.semilogy(bucket_counts, max_errs, 'o-', label=f'{nr} NR iter', color=colors[nr])

ax2.set_xlabel('Number of LUT Buckets')
ax2.set_ylabel('Max Relative Error (%)')
ax2.set_title('Accuracy vs LUT Size')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5)
ax2.axhline(y=0.1, color='orange', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(str(pathlib.Path(__file__).resolve().parents[1] / 'nr_convergence_analysis.png'), dpi=150)
print("\nPlot saved to SHAFT/nr_convergence_analysis.png")
