#!/usr/bin/env python3
"""
rsqrt using polynomial approximation.

Two approaches:
1. Direct polynomial - works for limited input range
2. Range reduction + polynomial - works for any positive input
"""

import torch
import crypten.communicator as comm
from .arithmetic import ArithmeticSharedTensor
from .msnzb_comparison import msnzb_comparison

# Fixed-point parameters
__F = 16  # Fractional bits
__SCALE = 2 ** __F

# Polynomial coefficients for rsqrt(u) on [1, 2), degree 4
# rsqrt(u) ≈ 0.050265*u^4 - 0.385289*u^3 + 1.190773*u^2 - 1.921912*u + 2.066016
# These are for normalized [1, 2) range
_POLY_DEG4_COEFFS = [
    0.050265,   # u^4
    -0.385289,  # u^3
    1.190773,   # u^2
    -1.921912,  # u^1
    2.066016,   # u^0
]

# Degree 3 polynomial (fewer multiplications, slightly less accurate)
# rsqrt(u) ≈ -0.125952*u^3 + 0.640208*u^2 - 1.255406*u + 1.741102
_POLY_DEG3_COEFFS = [
    -0.125952,  # u^3
    0.640208,   # u^2
    -1.255406,  # u^1
    1.741102,   # u^0
]

# Scale coefficients to fixed-point
def _scale_coeffs(coeffs):
    """Convert float coefficients to fixed-point integers."""
    return [int(c * __SCALE) for c in coeffs]

_POLY_DEG4_FP = _scale_coeffs(_POLY_DEG4_COEFFS)
_POLY_DEG3_FP = _scale_coeffs(_POLY_DEG3_COEFFS)


def rsqrt_polynomial_direct(x, degree=4):
    """
    Direct polynomial approximation of rsqrt.

    ONLY works for inputs normalized to [1, 2) range in Q48.16 format.

    Args:
        x: ArithmeticSharedTensor in Q48.16 (values should be in [1*2^16, 2*2^16))
        degree: Polynomial degree (3 or 4)

    Returns:
        ArithmeticSharedTensor approximating 1/sqrt(x) in Q48.16
    """
    if degree == 4:
        coeffs = _POLY_DEG4_FP
    else:
        coeffs = _POLY_DEG3_FP

    # Horner's method: p(u) = ((c0*u + c1)*u + c2)*u + ... + cn
    # Each multiplication by u needs truncation (u is in Q48.16)

    # Start with highest degree coefficient
    result = coeffs[0]  # This is a plaintext constant

    # Create ArithmeticSharedTensor from constant
    # result * x gives Q48.32, need to truncate to Q48.16

    for i in range(1, len(coeffs)):
        # result = result * x / SCALE + coeffs[i]
        # result is Q48.16, x is Q48.16
        # result * x is Q48.32
        # divide by SCALE to get Q48.16

        if i == 1:
            # First iteration: result is plaintext constant
            result = x.mul(coeffs[0])  # Q48.32 (coeff is already scaled)
            result = result.div(__SCALE)  # Truncate to Q48.16
            result = result + coeffs[1]
        else:
            result = result.mul(x)  # Q48.32
            result = result.div(__SCALE ** 2)  # Truncate to Q48.16
            result = result + coeffs[i]

    return result


def eval_polynomial_horner(x, coeffs_fp):
    """
    Evaluate polynomial using Horner's method in fixed-point.

    Args:
        x: ArithmeticSharedTensor in Q48.16 (value in [SCALE, 2*SCALE))
        coeffs_fp: List of fixed-point coefficients [c0, c1, ..., cn] for c0*x^n + ... + cn

    Returns:
        ArithmeticSharedTensor in Q48.16
    """
    n = len(coeffs_fp) - 1  # Degree

    # Start with c0 (highest degree)
    # p = c0
    # For each subsequent coefficient:
    # p = p * x + c_i

    # But we need to handle fixed-point scaling:
    # x is in Q48.16 (scaled by SCALE)
    # coeffs are in Q48.16 (scaled by SCALE)
    # When we multiply p * x, result is scaled by SCALE^2
    # Need to divide by SCALE after each multiplication

    # Initialize with c0 * x (this avoids multiplying integer by ArithmeticSharedTensor issues)
    p = x * coeffs_fp[0]  # Result: Q48.32 (x was Q48.16, coeff is Q48.16 stored as int)
    p = p.div(__SCALE)  # Truncate to Q48.16
    p = p + coeffs_fp[1]  # Add c1 (Q48.16)

    for i in range(2, len(coeffs_fp)):
        p = p * x  # Q48.32
        p = p.div(__SCALE)  # Q48.16
        p = p + coeffs_fp[i]  # Add next coefficient

    return p


def rsqrt_polynomial_ranged(x_arith, degree=4):
    """
    rsqrt using range reduction and polynomial approximation.

    For x in [2^k, 2^(k+1)):
        1. Find k using MSNZB
        2. Normalize: u = x / 2^k (so u in [1, 2))
        3. Compute p(u) ≈ 1/sqrt(u) using polynomial
        4. Scale: rsqrt(x) = p(u) * 2^(-k/2)

    Args:
        x_arith: ArithmeticSharedTensor in Q48.16 format (x > 0)
        degree: Polynomial degree (3 or 4)

    Returns:
        ArithmeticSharedTensor approximating 1/sqrt(x) in Q48.16
    """
    if degree == 4:
        coeffs_fp = _POLY_DEG4_FP
    else:
        coeffs_fp = _POLY_DEG3_FP

    # Step 1: Get MSNZB one-hot vector
    # z[k] = 1 if MSB of x is at position k
    z_onehot = msnzb_comparison(x_arith)

    # For Q48.16 format with positive values, relevant bit positions are:
    # bit 16 = 1.0, bit 17 = 2.0, bit 18 = 4.0, etc.
    # We use num_buckets=24 which covers bits 0-23 (values up to ~256 in real scale)

    # Step 2: Normalize x to [1, 2)
    # u = x / 2^k where k is the MSNZB position
    # This is done by selecting the appropriate shift based on z_onehot

    # For each position k, we need x >> k to normalize
    # u = sum_k (z[k] * (x >> k))
    # But x >> k in fixed-point needs to preserve the fractional part

    # Actually, we need to shift x so that bit k becomes bit 16 (the "1.0" position)
    # If MSNZB is at position k, we want to shift right by (k - 16)
    # u = x >> (k - 16) = x * 2^(16-k)

    original_shape = x_arith.share.shape
    x_share = x_arith.share

    # Pre-compute shifted versions of x
    # For k in [16, 17, ..., 23], shift amounts are [0, 1, ..., 7]
    # For k in [8, 9, ..., 15], shift amounts are [-8, -7, ..., -1] (left shifts)

    num_buckets = 24
    shifts = []

    for k in range(num_buckets):
        # k is the bit position (0 = LSB)
        # To normalize to [1, 2), we want the value to have its MSB at position 16
        shift_amount = k - __F

        if shift_amount >= 0:
            shifted = x_share >> shift_amount
        else:
            shifted = x_share << (-shift_amount)

        shifts.append(shifted)

    # Stack shifts: shape (num_buckets, *original_shape)
    shifts_tensor = torch.stack(shifts, dim=0)

    # Weight by z_onehot and sum to get normalized u
    # z_onehot shape: (num_buckets, *original_shape)
    u_share = (shifts_tensor * z_onehot.share).sum(dim=0)

    # Create ArithmeticSharedTensor for u (in Q48.16, value in [SCALE, 2*SCALE))
    u = ArithmeticSharedTensor.from_shares(u_share, precision=0)

    # Step 3: Evaluate polynomial p(u) ≈ 1/sqrt(u)
    p_u = eval_polynomial_horner(u, coeffs_fp)

    # Step 4: Scale result by 2^(-k/2)
    # rsqrt(x) = p(u) * 2^(-k/2)
    #
    # Pre-compute 2^(-k/2) * SCALE for each k
    # These are the multipliers for each MSNZB position

    # 2^(-k/2) = 1/sqrt(2^k)
    # In Q48.16: we store 2^(-k/2) * 2^16

    scale_factors = []
    for k in range(num_buckets):
        # k is the bit position in integer representation
        # In Q48.16, bit 16 = 1.0, so real exponent is (k - 16)
        # rsqrt(x) = rsqrt(u * 2^(k-16)) = rsqrt(u) * 2^(-(k-16)/2)
        # In Q48.16: scale_factor = 2^(-(k-16)/2) * 2^16
        real_exp = k - __F  # exponent in real terms
        factor = int(2 ** (-real_exp / 2.0) * __SCALE)
        scale_factors.append(factor)

    scale_factors_tensor = torch.tensor(scale_factors, dtype=torch.long, device=x_share.device)
    scale_factors_tensor = scale_factors_tensor.view(-1, *([1] * len(original_shape)))

    # Select the appropriate scale factor based on z_onehot
    # scale = sum_k (z[k] * scale_factors[k])
    scale_share = (z_onehot.share * scale_factors_tensor).sum(dim=0)

    # Multiply p(u) by scale factor
    # p_u is Q48.16, scale is Q48.16, result is Q48.32
    result_share = p_u.share * scale_share
    result_share = result_share // __SCALE  # Truncate to Q48.16

    result = ArithmeticSharedTensor.from_shares(result_share, precision=0)

    return result


def rsqrt_polynomial(x_arith, degree=4):
    """
    Compute rsqrt using polynomial approximation with range reduction.

    This is the main entry point.

    Args:
        x_arith: ArithmeticSharedTensor in Q48.16 format
        degree: Polynomial degree (3 or 4, default 4 for higher accuracy)

    Returns:
        ArithmeticSharedTensor approximating 1/sqrt(x) in Q48.16
    """
    return rsqrt_polynomial_ranged(x_arith, degree=degree)


__all__ = ["rsqrt_polynomial", "rsqrt_polynomial_direct", "rsqrt_polynomial_ranged"]
