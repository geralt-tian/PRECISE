#!/usr/bin/env python3
"""
Test plaintext implementation of LUT + NR rsqrt.
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from crypten.mpc.primitives.rsqrt_lut_nr import rsqrt_lut_nr_plaintext

def rsqrt_exact(x):
    return 1.0 / np.sqrt(x)

print("=" * 70)
print("Testing LUT + NR rsqrt (plaintext)")
print("=" * 70)

# Test cases
test_x = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 50.0, 64.0, 100.0, 128.0]

print("\nTest with different NR iterations:")
print(f"{'x':>8} | {'exact':>10} | {'0 NR':>10} | {'1 NR':>10} | {'2 NR':>10} | {'3 NR':>10}")
print("-" * 70)

for x in test_x:
    exact = rsqrt_exact(x)
    y0 = rsqrt_lut_nr_plaintext(x, nr_iters=0)
    y1 = rsqrt_lut_nr_plaintext(x, nr_iters=1)
    y2 = rsqrt_lut_nr_plaintext(x, nr_iters=2)
    y3 = rsqrt_lut_nr_plaintext(x, nr_iters=3)

    print(f"{x:>8.1f} | {exact:>10.6f} | {y0:>10.6f} | {y1:>10.6f} | {y2:>10.6f} | {y3:>10.6f}")

print("\nMax errors:")
for nr in range(4):
    max_err = 0
    for x in np.linspace(1.0, 128.0, 1000):
        y = rsqrt_lut_nr_plaintext(x, nr_iters=nr)
        exact = rsqrt_exact(x)
        err = abs(y - exact) / exact * 100
        max_err = max(max_err, err)
    print(f"  {nr} NR iterations: {max_err:.6f}%")

print("\n" + "=" * 70)
print("Algorithm Summary")
print("=" * 70)
print("""
1. u = x / 64 (local shift)
2. MSNZB to find bucket (7 buckets for u ∈ [2^-6, 2^1))
3. LUT lookup: y0 = rsqrt(2^{k+0.5}) where k = bucket - 6
4. Newton-Raphson: y' = y * (3 - u*y²) / 2
5. Scale back: result = y / sqrt(64) = y / 8

Communication (MPC):
  - MSNZB: ~14 rounds
  - B2A: 1 round
  - Each NR: 2 rounds (2 multiplications)
  - Total: ~17-19 rounds for 2 NR iterations
""")
