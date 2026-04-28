#!/usr/bin/env python3
"""
Polynomial approximation for rsqrt (1/sqrt(x)).

Explores different polynomial fitting approaches for MPC-friendly rsqrt.
"""
import pathlib

import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev, polynomial

def rsqrt_exact(x):
    """Exact 1/sqrt(x)"""
    return 1.0 / np.sqrt(x)

def fit_polynomial(degree, x_range, num_points=1000):
    """Fit a polynomial to rsqrt over given range."""
    x_min, x_max = x_range
    x = np.linspace(x_min, x_max, num_points)
    y = rsqrt_exact(x)

    # Least squares polynomial fit
    coeffs = np.polyfit(x, y, degree)
    return coeffs

def fit_chebyshev(degree, x_range, num_points=1000):
    """Fit Chebyshev polynomial (minimax-like) to rsqrt."""
    x_min, x_max = x_range
    x = np.linspace(x_min, x_max, num_points)
    y = rsqrt_exact(x)

    # Map to [-1, 1] for Chebyshev
    x_mapped = 2 * (x - x_min) / (x_max - x_min) - 1

    # Fit Chebyshev
    cheb_coeffs = chebyshev.chebfit(x_mapped, y, degree)
    return cheb_coeffs, x_range

def eval_polynomial(coeffs, x):
    """Evaluate polynomial at x."""
    return np.polyval(coeffs, x)

def eval_chebyshev(cheb_coeffs, x, x_range):
    """Evaluate Chebyshev polynomial at x."""
    x_min, x_max = x_range
    x_mapped = 2 * (x - x_min) / (x_max - x_min) - 1
    return chebyshev.chebval(x_mapped, cheb_coeffs)

def analyze_polynomial_accuracy(degree, x_range, poly_type='standard'):
    """Analyze polynomial approximation accuracy."""
    x_min, x_max = x_range
    x_test = np.linspace(x_min, x_max, 1000)
    y_exact = rsqrt_exact(x_test)

    if poly_type == 'standard':
        coeffs = fit_polynomial(degree, x_range)
        y_approx = eval_polynomial(coeffs, x_test)
    else:  # chebyshev
        cheb_coeffs, _ = fit_chebyshev(degree, x_range)
        y_approx = eval_chebyshev(cheb_coeffs, x_test, x_range)

    # Calculate errors
    abs_err = np.abs(y_approx - y_exact)
    rel_err = abs_err / np.abs(y_exact) * 100

    return {
        'max_abs_err': np.max(abs_err),
        'max_rel_err': np.max(rel_err),
        'mean_rel_err': np.mean(rel_err),
        'coeffs': coeffs if poly_type == 'standard' else cheb_coeffs
    }

def print_polynomial_analysis():
    """Print analysis of polynomial approximations."""
    print("=" * 70)
    print("Polynomial Approximation for rsqrt(x) = 1/sqrt(x)")
    print("=" * 70)

    # Test different ranges
    ranges = [
        (0.5, 2.0, "Normalized [0.5, 2.0]"),
        (1.0, 4.0, "Small [1.0, 4.0]"),
        (1.0, 100.0, "Wide [1.0, 100.0]"),
        (0.25, 1.0, "Sub-unit [0.25, 1.0]"),
    ]

    for x_min, x_max, name in ranges:
        print(f"\n--- Range: {name} ---")
        print(f"{'Degree':<8} {'Max Rel Err':<15} {'Mean Rel Err':<15} {'Type':<12}")
        print("-" * 50)

        for degree in [2, 3, 4, 5, 6]:
            # Standard polynomial
            result_std = analyze_polynomial_accuracy(degree, (x_min, x_max), 'standard')
            print(f"{degree:<8} {result_std['max_rel_err']:>12.4f}% {result_std['mean_rel_err']:>12.4f}%  Standard")

            # Chebyshev
            result_cheb = analyze_polynomial_accuracy(degree, (x_min, x_max), 'chebyshev')
            print(f"{degree:<8} {result_cheb['max_rel_err']:>12.4f}% {result_cheb['mean_rel_err']:>12.4f}%  Chebyshev")

def generate_fixed_point_coeffs(degree, x_range, scale=65536):
    """Generate fixed-point coefficients for MPC implementation."""
    coeffs = fit_polynomial(degree, x_range)

    print(f"\nPolynomial coefficients for range {x_range}, degree {degree}:")
    print(f"Scale factor: {scale} (Q48.16)")
    print()

    # For rsqrt, we need to scale output by scale (since result is in Q48.16)
    # p(x) = c[0]*x^n + c[1]*x^(n-1) + ... + c[n]
    # In fixed-point: each x is scaled by 'scale', each coeff needs adjustment

    print("Float coefficients (highest degree first):")
    for i, c in enumerate(coeffs):
        power = degree - i
        print(f"  x^{power}: {c:>20.10f}")

    print("\nFixed-point implementation (Q48.16):")
    print("  # Horner's method: p(x) = ((c0*x + c1)*x + c2)*x + ...")

    # For Horner's method with fixed-point:
    # If x is in Q48.16 (scaled by S=2^16), we need to be careful about scaling
    return coeffs

def test_range_reduction():
    """
    Test range reduction strategy: normalize x to [1, 2) using MSNZB,
    then apply polynomial on normalized range.
    """
    print("\n" + "=" * 70)
    print("Range Reduction Strategy")
    print("=" * 70)

    # For x in [2^k, 2^(k+1)), we have:
    # 1/sqrt(x) = 1/sqrt(2^k * u) = 2^(-k/2) * 1/sqrt(u)
    # where u = x / 2^k is in [1, 2)

    # So we only need to approximate 1/sqrt(u) for u in [1, 2)
    # Then multiply by 2^(-k/2) based on MSNZB result

    print("\nFor x in [2^k, 2^(k+1)):")
    print("  u = x / 2^k  (u in [1, 2))")
    print("  rsqrt(x) = rsqrt(u) * 2^(-k/2)")
    print()

    # Fit polynomial for [1, 2)
    x_range = (1.0, 2.0)

    print("Polynomial approximation for rsqrt(u), u in [1, 2):")
    print(f"{'Degree':<8} {'Max Rel Err':<15} {'Multiplications':<15}")
    print("-" * 40)

    for degree in [2, 3, 4, 5, 6]:
        result = analyze_polynomial_accuracy(degree, x_range, 'standard')
        # Multiplications: degree multiplications for polynomial evaluation
        mults = degree
        print(f"{degree:<8} {result['max_rel_err']:>12.4f}%  {mults}")

    # Best choice for MPC: degree 3 or 4 gives good accuracy with few multiplications
    print("\nRecommendation: degree 3-4 polynomial on [1, 2) range")
    print("Combined with MSNZB for range reduction")

    # Generate coefficients
    print("\n--- Degree 4 Polynomial Coefficients for [1, 2) ---")
    coeffs = fit_polynomial(4, (1.0, 2.0))
    print("rsqrt(u) ≈ ", end="")
    terms = []
    for i, c in enumerate(coeffs):
        power = 4 - i
        if power == 0:
            terms.append(f"{c:.6f}")
        elif power == 1:
            terms.append(f"{c:.6f}*u")
        else:
            terms.append(f"{c:.6f}*u^{power}")
    print(" + ".join(terms))

    return coeffs

def test_direct_polynomial():
    """
    Test direct polynomial without range reduction.
    Only works for limited input range.
    """
    print("\n" + "=" * 70)
    print("Direct Polynomial (No Range Reduction)")
    print("=" * 70)

    # For inputs in a known range, direct polynomial might work
    test_ranges = [
        (1.0, 10.0),
        (1.0, 50.0),
        (1.0, 100.0),
    ]

    for x_min, x_max in test_ranges:
        print(f"\n--- Range [{x_min}, {x_max}] ---")

        # Find minimum degree needed for < 1% error
        for degree in range(2, 10):
            result = analyze_polynomial_accuracy(degree, (x_min, x_max), 'standard')
            if result['max_rel_err'] < 1.0:
                print(f"Degree {degree} achieves <1% max error: {result['max_rel_err']:.4f}%")
                break
        else:
            print(f"Degree 9 max error: {result['max_rel_err']:.4f}%")

def plot_approximations():
    """Plot polynomial approximations vs exact."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Different degrees on [1, 2)
    ax = axes[0, 0]
    x = np.linspace(1.0, 2.0, 100)
    ax.plot(x, rsqrt_exact(x), 'k-', linewidth=2, label='Exact')
    for degree in [2, 3, 4]:
        coeffs = fit_polynomial(degree, (1.0, 2.0))
        y_approx = eval_polynomial(coeffs, x)
        ax.plot(x, y_approx, '--', label=f'Degree {degree}')
    ax.set_xlabel('x')
    ax.set_ylabel('rsqrt(x)')
    ax.set_title('Polynomial Approximation on [1, 2)')
    ax.legend()
    ax.grid(True)

    # Plot 2: Relative error on [1, 2)
    ax = axes[0, 1]
    x = np.linspace(1.0, 2.0, 100)
    y_exact = rsqrt_exact(x)
    for degree in [2, 3, 4, 5]:
        coeffs = fit_polynomial(degree, (1.0, 2.0))
        y_approx = eval_polynomial(coeffs, x)
        rel_err = np.abs(y_approx - y_exact) / y_exact * 100
        ax.plot(x, rel_err, label=f'Degree {degree}')
    ax.set_xlabel('x')
    ax.set_ylabel('Relative Error (%)')
    ax.set_title('Relative Error on [1, 2)')
    ax.legend()
    ax.grid(True)
    ax.set_yscale('log')

    # Plot 3: Wide range polynomial
    ax = axes[1, 0]
    x = np.linspace(1.0, 100.0, 200)
    ax.plot(x, rsqrt_exact(x), 'k-', linewidth=2, label='Exact')
    for degree in [4, 6, 8]:
        coeffs = fit_polynomial(degree, (1.0, 100.0))
        y_approx = eval_polynomial(coeffs, x)
        ax.plot(x, y_approx, '--', label=f'Degree {degree}')
    ax.set_xlabel('x')
    ax.set_ylabel('rsqrt(x)')
    ax.set_title('Polynomial Approximation on [1, 100]')
    ax.legend()
    ax.grid(True)

    # Plot 4: Standard vs Chebyshev
    ax = axes[1, 1]
    x = np.linspace(1.0, 2.0, 100)
    y_exact = rsqrt_exact(x)

    coeffs_std = fit_polynomial(3, (1.0, 2.0))
    y_std = eval_polynomial(coeffs_std, x)
    err_std = np.abs(y_std - y_exact) / y_exact * 100

    coeffs_cheb, x_range = fit_chebyshev(3, (1.0, 2.0))
    y_cheb = eval_chebyshev(coeffs_cheb, x, x_range)
    err_cheb = np.abs(y_cheb - y_exact) / y_exact * 100

    ax.plot(x, err_std, label='Standard (degree 3)')
    ax.plot(x, err_cheb, label='Chebyshev (degree 3)')
    ax.set_xlabel('x')
    ax.set_ylabel('Relative Error (%)')
    ax.set_title('Standard vs Chebyshev Polynomial')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(str(pathlib.Path(__file__).resolve().parents[1] / 'rsqrt_polynomial_analysis.png'), dpi=150)
    print("\nPlot saved to SHAFT/rsqrt_polynomial_analysis.png")

def test_range_1_to_128():
    """
    Test direct polynomial fitting on [1, 128] range.
    This avoids MSNZB overhead.
    """
    print("=" * 70)
    print("Direct Polynomial Fitting on [1, 128]")
    print("=" * 70)

    x_range = (1.0, 128.0)

    print(f"\nPolynomial approximation for rsqrt(x), x in [1, 128):")
    print(f"{'Degree':<8} {'Max Rel Err':<15} {'Mean Rel Err':<15}")
    print("-" * 45)

    for degree in range(3, 15):
        try:
            result = analyze_polynomial_accuracy(degree, x_range, 'standard')
            print(f"{degree:<8} {result['max_rel_err']:>12.4f}% {result['mean_rel_err']:>12.4f}%")
        except Exception as e:
            print(f"{degree:<8} Failed: {e}")

    # Find minimum degree for different error thresholds
    print("\n--- Minimum degree for different error thresholds ---")
    thresholds = [5.0, 2.0, 1.0, 0.5, 0.1]

    for threshold in thresholds:
        for degree in range(3, 20):
            try:
                result = analyze_polynomial_accuracy(degree, x_range, 'standard')
                if result['max_rel_err'] < threshold:
                    print(f"Max error < {threshold}%: degree {degree} ({result['max_rel_err']:.4f}%)")
                    break
            except:
                pass
        else:
            print(f"Max error < {threshold}%: requires degree > 19")

    return None


def test_transformed_polynomial():
    """
    Test polynomial fitting with variable transformation.
    rsqrt(x) = 1/sqrt(x) = x^(-1/2)

    Idea: Transform x to t where polynomial behaves better.
    Options:
    1. t = log(x): rsqrt(x) = exp(-log(x)/2) = exp(-t/2)
    2. t = sqrt(x): rsqrt(x) = 1/t
    3. t = 1/x: rsqrt(x) = sqrt(t)
    """
    print("\n" + "=" * 70)
    print("Polynomial with Variable Transformation")
    print("=" * 70)

    x_range = (1.0, 128.0)
    x_min, x_max = x_range
    x = np.linspace(x_min, x_max, 1000)
    y_exact = rsqrt_exact(x)

    # Method 1: Fit polynomial to sqrt(x), then rsqrt(x) = 1/p(x)
    print("\n--- Method 1: Fit p(x) ≈ sqrt(x), then rsqrt(x) = 1/p(x) ---")
    print("(Requires reciprocal operation in MPC)")

    for degree in [3, 4, 5, 6]:
        # Fit polynomial to sqrt(x)
        y_sqrt = np.sqrt(x)
        coeffs_sqrt = np.polyfit(x, y_sqrt, degree)
        p_sqrt = np.polyval(coeffs_sqrt, x)
        y_approx = 1.0 / p_sqrt  # rsqrt = 1/sqrt

        rel_err = np.abs(y_approx - y_exact) / y_exact * 100
        print(f"  Degree {degree}: max_err = {np.max(rel_err):.4f}%, mean_err = {np.mean(rel_err):.4f}%")

    # Method 2: Fit polynomial in log-space
    # rsqrt(x) = exp(p(log(x)))
    print("\n--- Method 2: rsqrt(x) = exp(p(log(x))) ---")
    print("(Requires exp operation in MPC)")

    t = np.log(x)
    y_log = np.log(y_exact)  # log(rsqrt(x)) = -0.5 * log(x)

    for degree in [1, 2, 3, 4]:
        coeffs_log = np.polyfit(t, y_log, degree)
        p_log = np.polyval(coeffs_log, t)
        y_approx = np.exp(p_log)

        rel_err = np.abs(y_approx - y_exact) / y_exact * 100
        print(f"  Degree {degree}: max_err = {np.max(rel_err):.4f}%, mean_err = {np.mean(rel_err):.4f}%")

    # Method 3: Chebyshev polynomial (better for uniform error)
    print("\n--- Method 3: Chebyshev Polynomial ---")

    for degree in range(3, 15):
        cheb_coeffs, _ = fit_chebyshev(degree, x_range)
        y_approx = eval_chebyshev(cheb_coeffs, x, x_range)
        rel_err = np.abs(y_approx - y_exact) / y_exact * 100
        print(f"  Degree {degree}: max_err = {np.max(rel_err):.4f}%, mean_err = {np.mean(rel_err):.4f}%")

    # Method 4: Piecewise polynomial
    print("\n--- Method 4: Piecewise Polynomial ---")

    # Different number of pieces
    for num_pieces in [2, 4, 7]:
        print(f"\n  {num_pieces} pieces (power-of-2 boundaries):")

        # Use power-of-2 boundaries: 1, 2, 4, 8, 16, 32, 64, 128
        if num_pieces == 2:
            boundaries = [1, 8, 128]
        elif num_pieces == 4:
            boundaries = [1, 2, 8, 32, 128]
        else:  # 7 pieces
            boundaries = [1, 2, 4, 8, 16, 32, 64, 128]

        for degree in [2, 3, 4]:
            max_err_all = 0
            total_err = 0
            total_points = 0

            for i in range(len(boundaries) - 1):
                x_lo, x_hi = boundaries[i], boundaries[i + 1]
                x_piece = np.linspace(x_lo, x_hi, 200)
                y_piece = rsqrt_exact(x_piece)
                coeffs = np.polyfit(x_piece, y_piece, degree)
                p = np.polyval(coeffs, x_piece)
                err = np.abs(p - y_piece) / y_piece * 100
                max_err_all = max(max_err_all, np.max(err))
                total_err += np.sum(err)
                total_points += len(err)

            mean_err = total_err / total_points
            print(f"    Degree {degree}: max_err = {max_err_all:.4f}%, mean_err = {mean_err:.4f}%")

    # Best option: 7 pieces with degree 3
    print("\n  === Best: 7 pieces (power-of-2), degree 3 ===")
    boundaries = [1, 2, 4, 8, 16, 32, 64, 128]
    print("  Piece coefficients:")
    for i in range(len(boundaries) - 1):
        x_lo, x_hi = boundaries[i], boundaries[i + 1]
        x_piece = np.linspace(x_lo, x_hi, 200)
        y_piece = rsqrt_exact(x_piece)
        coeffs = np.polyfit(x_piece, y_piece, 3)
        p = np.polyval(coeffs, x_piece)
        err = np.max(np.abs(p - y_piece) / y_piece * 100)
        print(f"    [{x_lo:3}, {x_hi:3}]: {coeffs[0]:>12.6e} x^3 + {coeffs[1]:>12.6e} x^2 + {coeffs[2]:>12.6e} x + {coeffs[3]:>12.6e}  (err: {err:.4f}%)")

    # Method 5: Scaled variable (normalize x to [0, 1])
    print("\n--- Method 5: Scaled Variable t = (x-1)/127 ---")

    t = (x - 1.0) / 127.0  # t in [0, 1]

    for degree in range(3, 12):
        coeffs = np.polyfit(t, y_exact, degree)
        y_approx = np.polyval(coeffs, t)
        rel_err = np.abs(y_approx - y_exact) / y_exact * 100
        print(f"  Degree {degree}: max_err = {np.max(rel_err):.4f}%, mean_err = {np.mean(rel_err):.4f}%")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')

    # Test direct polynomial on [1, 128]
    test_range_1_to_128()

    # Test different transformation methods
    test_transformed_polynomial()
