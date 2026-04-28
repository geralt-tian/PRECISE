#!/usr/bin/env python3
"""
Compare 8 buckets vs 24 buckets for rsqrt MSNZB.

Tests:
1. Communication volume difference
2. Accuracy difference across input range
3. Coverage of input range
"""

import numpy as np
import math

# Fixed-point parameters
F = 16  # Fractional bits (Q48.16)
SCALE = 2 ** F  # 65536


def build_tables():
    """Build C and D lookup tables for Option A (u ∈ [0.5, 1))."""
    C_table = np.zeros(64, dtype=np.int64)
    D_table = np.zeros(64, dtype=np.int64)

    for i in range(64):
        c_exp = 2 * F - i - 1  # 31 - i
        if c_exp >= 0:
            C_table[i] = 1 << c_exp
        else:
            C_table[i] = 0

        d_exp = (3 * F - i - 1) / 2.0  # (47 - i) / 2
        D_table[i] = round(2 ** d_exp)

    return C_table, D_table


C_TABLE, D_TABLE = build_tables()

# Polynomial coefficients
POLY_A = 0.82795591
POLY_B = -2.04603541
POLY_C = 2.22312720


def rsqrt_plaintext(x_real, num_buckets):
    """
    Plaintext rsqrt with limited buckets.

    Args:
        x_real: Input value
        num_buckets: Number of MSNZB buckets (limits detectable range)

    Returns:
        (result, bucket_used, in_range) tuple
    """
    if x_real <= 0:
        return 0, -1, False

    x_int = round(x_real * SCALE)
    if x_int <= 0:
        return 0, -1, False

    # Find t = floor(log2(x_int))
    t = int(math.floor(math.log2(x_int)))

    # Check if t is within bucket range
    if t >= num_buckets:
        # Out of range - bucket not available
        return 0, t, False

    # Get scaling factors
    s_int = C_TABLE[t]
    t_int = D_TABLE[t]

    if s_int == 0:
        return 0, t, False

    # Normalize
    u_int = (x_int * s_int) >> F
    u_real = u_int / SCALE

    # Polynomial
    g_real = POLY_A * u_real * u_real + POLY_B * u_real + POLY_C

    # Compensate
    g_int = round(g_real * SCALE)
    y_int = (g_int * t_int) >> F
    y_real = y_int / SCALE

    return y_real, t, True


def test_accuracy(num_buckets, test_values):
    """Test accuracy for given bucket count."""
    results = []

    for x in test_values:
        if x <= 0:
            continue

        expected = 1.0 / math.sqrt(x)
        actual, bucket, in_range = rsqrt_plaintext(x, num_buckets)

        if in_range and actual > 0:
            rel_error = abs(actual - expected) / expected * 100
        else:
            rel_error = float('inf')  # Out of range

        results.append({
            'x': x,
            'expected': expected,
            'actual': actual,
            'bucket': bucket,
            'in_range': in_range,
            'rel_error': rel_error
        })

    return results


def analyze_coverage(num_buckets):
    """Analyze which input ranges are covered by given bucket count."""
    print(f"\n{'='*60}")
    print(f"Coverage Analysis for {num_buckets} buckets")
    print(f"{'='*60}")

    print(f"\n{'Bucket k':<10} {'x_int range':<25} {'x_real range':<20} {'C[k]':<15} {'D[k]':<10}")
    print("-" * 80)

    for k in range(min(num_buckets, 30)):
        x_int_min = 2 ** k
        x_int_max = 2 ** (k + 1) - 1
        x_real_min = x_int_min / SCALE
        x_real_max = x_int_max / SCALE

        c_val = C_TABLE[k] if k < 64 else 0
        d_val = D_TABLE[k] if k < 64 else 0

        print(f"{k:<10} [{x_int_min:<10}, {x_int_max:<10}] [{x_real_min:<8.6f}, {x_real_max:<8.6f}] {c_val:<15} {d_val:<10}")


def main():
    print("=" * 70)
    print("Bucket Count Comparison: 8 vs 24 buckets")
    print("=" * 70)

    # Test values spanning different ranges
    test_values = [
        # Very small (bucket 0-7)
        0.00002, 0.00005, 0.0001, 0.0005, 0.001, 0.002, 0.003,
        # Small (bucket 8-15)
        0.005, 0.01, 0.05, 0.1, 0.5,
        # Medium (bucket 16-20)
        1.0, 2.0, 5.0, 10.0, 20.0,
        # Large (bucket 21-23)
        50.0, 64.0, 100.0, 127.0, 128.0,
    ]

    # Coverage analysis
    analyze_coverage(8)
    analyze_coverage(24)

    # Communication analysis
    print(f"\n{'='*60}")
    print("Communication Volume Analysis")
    print(f"{'='*60}")

    # Per element communication (in 64-bit values)
    comm_8 = (8 + 1) * 2  # (num_buckets + 1) values, A2B + B2A
    comm_24 = (24 + 1) * 2

    print(f"\n8 buckets:  {8+1} comparisons × 2 = {comm_8} × 64-bit values/element")
    print(f"24 buckets: {24+1} comparisons × 2 = {comm_24} × 64-bit values/element")
    print(f"Ratio: {comm_24/comm_8:.2f}x more communication with 24 buckets")
    print(f"Savings with 8 buckets: {(1 - comm_8/comm_24)*100:.1f}%")

    # Accuracy comparison
    print(f"\n{'='*60}")
    print("Accuracy Comparison")
    print(f"{'='*60}")

    results_8 = test_accuracy(8, test_values)
    results_24 = test_accuracy(24, test_values)

    print(f"\n{'x':<10} {'Expected':<12} {'8-bucket':<12} {'Err(%)':<10} {'24-bucket':<12} {'Err(%)':<10} {'Bucket':<8}")
    print("-" * 90)

    valid_8 = 0
    valid_24 = 0
    errors_8 = []
    errors_24 = []

    for r8, r24 in zip(results_8, results_24):
        x = r8['x']
        expected = r8['expected']

        # 8 buckets
        if r8['in_range']:
            actual_8 = f"{r8['actual']:.6f}"
            err_8 = f"{r8['rel_error']:.4f}"
            valid_8 += 1
            errors_8.append(r8['rel_error'])
        else:
            actual_8 = "OUT"
            err_8 = "-"

        # 24 buckets
        if r24['in_range']:
            actual_24 = f"{r24['actual']:.6f}"
            err_24 = f"{r24['rel_error']:.4f}"
            valid_24 += 1
            errors_24.append(r24['rel_error'])
        else:
            actual_24 = "OUT"
            err_24 = "-"

        bucket = r24['bucket']

        print(f"{x:<10.5f} {expected:<12.6f} {actual_8:<12} {err_8:<10} {actual_24:<12} {err_24:<10} k={bucket:<5}")

    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")

    print(f"\n8 buckets:")
    print(f"  - Valid inputs: {valid_8}/{len(test_values)} ({valid_8/len(test_values)*100:.1f}%)")
    print(f"  - Coverage: x_real ∈ [0, {2**8 / SCALE:.6f})")
    if errors_8:
        print(f"  - Max error: {max(errors_8):.4f}%")
        print(f"  - Avg error: {sum(errors_8)/len(errors_8):.4f}%")

    print(f"\n24 buckets:")
    print(f"  - Valid inputs: {valid_24}/{len(test_values)} ({valid_24/len(test_values)*100:.1f}%)")
    print(f"  - Coverage: x_real ∈ [0, {2**24 / SCALE:.6f})")
    if errors_24:
        print(f"  - Max error: {max(errors_24):.4f}%")
        print(f"  - Avg error: {sum(errors_24)/len(errors_24):.4f}%")

    # Key insight
    print(f"\n{'='*60}")
    print("Key Insights")
    print(f"{'='*60}")

    print("""
1. 8 buckets text:
   - x_int ∈ [1, 256) → x_real ∈ [0.000015, 0.0039)
   - textinputtext!

2. 24 buckets text:
   - x_int ∈ [1, 16777216) → x_real ∈ [0.000015, 256)
   - text x ∈ (0, 128] ✓

3. communicationtextcomparison:
   - 8 buckets: 18 × 64-bit / element
   - 24 buckets: 50 × 64-bit / element
   - 24 buckets communicationtext 8 buckets text 2.78x

4. text:
   - 8 buckets text x ∈ (0, 128] text
   - text 24 buckets(text)textcorrectcompute
   - text buckets,textcomputeerror
""")


if __name__ == "__main__":
    main()
