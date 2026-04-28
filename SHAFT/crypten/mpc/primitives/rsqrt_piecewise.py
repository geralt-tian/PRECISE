#!/usr/bin/env python3
"""
rsqrt using piecewise polynomial approximation.

Uses MSNZB to select the appropriate polynomial piece.
7 pieces with power-of-2 boundaries: [1,2), [2,4), [4,8), ..., [64,128)
Each piece uses a degree-3 polynomial.

This achieves ~0.08% max error.
"""

import torch
import crypten.communicator as comm
from .arithmetic import ArithmeticSharedTensor
from .msnzb_comparison import msnzb_comparison

# Fixed-point parameters
__F = 16  # Fractional bits
__SCALE = 2 ** __F

# Polynomial coefficients for each piece [2^k, 2^(k+1)]
# These are for x in real range, fitted via least squares
# Format: [c3, c2, c1, c0] for c3*x^3 + c2*x^2 + c1*x + c0
_PIECE_COEFFS = [
    # [1, 2)
    [-8.376963e-02, 5.233937e-01, -1.276446e+00, 1.835983e+00],
    # [2, 4)
    [-7.404259e-03, 9.252381e-02, -4.512917e-01, 1.298236e+00],
    # [4, 8)
    [-6.544502e-04, 1.635605e-02, -1.595557e-01, 9.179917e-01],
    # [8, 16)
    [-5.784578e-05, 2.891369e-03, -5.641146e-02, 6.491181e-01],
    # [16, 32)
    [-5.112893e-06, 5.111266e-04, -1.994446e-02, 4.589958e-01],
    # [32, 64)
    [-4.519201e-07, 9.035528e-05, -7.051432e-03, 3.245591e-01],
    # [64, 128)
    [-3.994447e-08, 1.597271e-05, -2.493058e-03, 2.294979e-01],
]

# Number of pieces
_NUM_PIECES = len(_PIECE_COEFFS)


def eval_polynomial_horner_plain(x_int, coeffs_fp):
    """
    Evaluate polynomial using Horner's method (plaintext, for testing).

    Args:
        x_int: Integer value in Q48.16
        coeffs_fp: Fixed-point coefficients [c3, c2, c1, c0]

    Returns:
        Integer result in Q48.16
    """
    # Horner: ((c3*x + c2)*x + c1)*x + c0
    p = x_int * coeffs_fp[0]
    p = p // __SCALE
    p = p + coeffs_fp[1]

    p = p * x_int
    p = p // __SCALE
    p = p + coeffs_fp[2]

    p = p * x_int
    p = p // __SCALE
    p = p + coeffs_fp[3]

    return p


def rsqrt_piecewise(x_arith):
    """
    Compute rsqrt using piecewise polynomial approximation.

    The input x should be in Q48.16 format with values in [1, 128) real range.

    Args:
        x_arith: ArithmeticSharedTensor in Q48.16 format

    Returns:
        ArithmeticSharedTensor approximating 1/sqrt(x) in Q48.16
    """
    device = x_arith.share.device
    original_shape = x_arith.share.shape
    x_share = x_arith.share

    # Step 1: Get MSNZB one-hot vector
    # For x in [2^k, 2^(k+1)), z[k] = 1
    # In Q48.16, bit 16 = 1.0, so:
    #   x_real in [1, 2) -> bit 16 is MSB -> z[16] = 1
    #   x_real in [2, 4) -> bit 17 is MSB -> z[17] = 1
    #   ...
    #   x_real in [64, 128) -> bit 22 is MSB -> z[22] = 1
    z_onehot = msnzb_comparison(x_arith, num_buckets=24)

    # Step 2: For each piece, compute the polynomial result
    # We'll evaluate all 7 polynomials and select the right one

    results = []
    for piece_idx in range(_NUM_PIECES):
        coeffs = _PIECE_COEFFS[piece_idx]

        # Convert coefficients to fixed-point
        # The coefficients are for real x, so we need to handle scaling carefully
        #
        # For p(x) = c3*x^3 + c2*x^2 + c1*x + c0 where x is real:
        # In fixed-point: x_fp = x * SCALE
        # We want result_fp = p(x) * SCALE
        #
        # Horner's method: ((c3*x + c2)*x + c1)*x + c0
        # In fixed-point:
        #   Step 1: c3*x_fp/SCALE + c2 = (c3*x_fp + c2*SCALE) / SCALE
        #   But this loses precision. Better approach:
        #
        # Scale all coefficients appropriately:
        # c3_fp * x_fp^3 / SCALE^3 + c2_fp * x_fp^2 / SCALE^2 + c1_fp * x_fp / SCALE + c0_fp
        # = SCALE * (c3*x^3 + c2*x^2 + c1*x + c0)
        #
        # Using Horner's:
        # p = c3_fp * x_fp / SCALE + c2_fp
        # p = p * x_fp / SCALE + c1_fp
        # p = p * x_fp / SCALE + c0_fp

        c3_fp = int(coeffs[0] * __SCALE)
        c2_fp = int(coeffs[1] * __SCALE)
        c1_fp = int(coeffs[2] * __SCALE)
        c0_fp = int(coeffs[3] * __SCALE)

        # Horner's method for ArithmeticSharedTensor
        # p = x * c3 / SCALE + c2
        p = x_arith * c3_fp  # Q48.32
        p = p.div(__SCALE)  # Q48.16
        p = p + c2_fp

        p = p * x_arith  # Q48.32
        p = p.div(__SCALE)  # Q48.16
        p = p + c1_fp

        p = p * x_arith  # Q48.32
        p = p.div(__SCALE)  # Q48.16
        p = p + c0_fp

        results.append(p.share)

    # Step 3: Select the right polynomial result based on MSNZB
    # For x in [2^k, 2^(k+1)), we use piece (k - 16) where k is the bit position
    # Piece 0 corresponds to z[16], piece 1 to z[17], ..., piece 6 to z[22]

    # Stack results: shape (7, *original_shape)
    results_tensor = torch.stack(results, dim=0)

    # Extract relevant MSNZB positions (bits 16-22)
    # z_onehot has shape (24, *original_shape)
    z_relevant = z_onehot.share[16:16 + _NUM_PIECES]  # shape (7, *original_shape)

    # Weighted sum to select the right result
    result_share = (results_tensor * z_relevant).sum(dim=0)

    result = ArithmeticSharedTensor.from_shares(result_share, precision=0)

    return result


__all__ = ["rsqrt_piecewise"]
