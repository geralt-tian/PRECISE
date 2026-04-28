#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Secure 2PC InvertSqrt using comparison-based MSNZB.

Input Range:
    x_real ∈ (0, 128] (text)
    x_int = x_real × 2^16 ∈ (0, 8388608] = (0, 2^23]

Fixed-point Format:
    64-bit integer with 16-bit fractional precision (Q48.16)

Algorithm:
    1. Comparison-based MSNZB: z_k = [x >= 2^k] - [x >= 2^{k+1}]
       All K comparisons are batched (8 rounds: 7 A2B + 1 B2A)
    2. Table lookup: s = Σ z_k * C[k], t = Σ z_k * D[k] (local)
    3. Normalize: u = x * s, where u_real ∈ [0.5, 1) (1 round)
    4. Polynomial: g(u) = a*u^2 + b*u + c ≈ 1/sqrt(u) (1 round)
    5. Compensate: y = g * t (1 round)

Communication rounds (2PC):
    - MSNZB via comparison: 8 rounds (7 batched A2B + 1 batched B2A)
    - Normalize (MulA): 1 round
    - Polynomial (MulA): 1 round
    - Compensate (MulA): 1 round
    Total: 11 rounds

Security:
    - All operations use standard MPC primitives
    - Comparison results remain secret-shared
    - Table lookup uses arithmetic one-hot, no index revealed
    - Only masked values are revealed (masked by random r)

Reference:
    - Comparison-based MSNZB optimization
    - Damgård et al. TCC 2006 (original MSNZB algorithm)
"""

import torch
import math
import crypten
import crypten.communicator as comm

# Fixed-point parameters
__F = 16  # Fractional bits (Q48.16)
__SCALE = 2 ** __F  # 65536
__BITS = 64


def _build_tables_option_a():
    """
    Build C and D lookup tables for Option A (u ∈ [0.5, 1)).

    MSNZB returns t = floor(log2(x_int))
    We want u_real = x_real * 2^{-(t - f + 1)} ∈ [0.5, 1)

    C[i] = 2^{2f - i - 1}  (scaling factor for normalization)
    D[i] = round(2^{(3f - i - 1)/2})  (compensation factor)

    Returns:
        C_table: torch.Tensor of shape (64,), dtype=torch.long
        D_table: torch.Tensor of shape (64,), dtype=torch.long
    """
    f = __F  # 16
    C_table = torch.zeros(64, dtype=torch.long)
    D_table = torch.zeros(64, dtype=torch.long)

    for i in range(64):
        # C[i] = 2^{2f - i - 1} = 2^{31 - i}
        c_exp = 2 * f - i - 1  # 31 - i
        if c_exp >= 0:
            C_table[i] = 1 << c_exp
        else:
            # For large i, C becomes fractional (< 1 in integer terms)
            # Store as 0 (will be handled specially or won't be reached for valid inputs)
            C_table[i] = 0

        # D[i] = round(2^{(3f - i - 1)/2}) = round(2^{(47 - i)/2})
        d_exp = (3 * f - i - 1) / 2.0  # (47 - i) / 2
        D_table[i] = round(2 ** d_exp)

    return C_table, D_table


def _build_tables_option_b():
    """
    Build C and D lookup tables for Option B (u ∈ [0.25, 0.5)).

    C[i] = 2^{2f - i - 2}
    D[i] = round(2^{(3f - i - 2)/2})
    """
    f = __F  # 16
    C_table = torch.zeros(64, dtype=torch.long)
    D_table = torch.zeros(64, dtype=torch.long)

    for i in range(64):
        # C[i] = 2^{2f - i - 2} = 2^{30 - i}
        c_exp = 2 * f - i - 2
        if c_exp >= 0:
            C_table[i] = 1 << c_exp
        else:
            C_table[i] = 0

        # D[i] = round(2^{(3f - i - 2)/2}) = round(2^{(46 - i)/2})
        d_exp = (3 * f - i - 2) / 2.0
        D_table[i] = round(2 ** d_exp)

    return C_table, D_table


# Pre-compute tables (Option A)
_C_TABLE, _D_TABLE = _build_tables_option_a()

# Polynomial coefficients for 1/sqrt(u) where u ∈ [0.5, 1)
# g(u) = a*u^2 + b*u + c ≈ 1/sqrt(u)
# Fitted using least squares on [0.5, 1)
# Max relative error: ~0.5%
_POLY_A_FLOAT = 0.82795591
_POLY_B_FLOAT = -2.04603541
_POLY_C_FLOAT = 2.22312720
# Encoded in Q48.16 fixed-point
_POLY_A = round(_POLY_A_FLOAT * __SCALE)
_POLY_B = round(_POLY_B_FLOAT * __SCALE)
_POLY_C = round(_POLY_C_FLOAT * __SCALE)


def rsqrt_msnzb_plaintext(x_real):
    """
    Plaintext reference implementation for testing.

    Args:
        x_real: float or numpy array, the real value

    Returns:
        float or numpy array, 1/sqrt(x_real) approximation
    """
    import numpy as np

    x_real = np.atleast_1d(np.array(x_real, dtype=np.float64))
    results = np.zeros_like(x_real)

    for idx, x in enumerate(x_real):
        if x <= 0:
            results[idx] = 0
            continue

        # Convert to fixed-point
        x_int = round(x * __SCALE)

        if x_int <= 0:
            results[idx] = 0
            continue

        # Step 1: Find t = floor(log2(x_int))
        t = int(math.floor(math.log2(x_int)))

        # Step 2: Get scaling factors
        s_int = _C_TABLE[t].item()
        t_int = _D_TABLE[t].item()

        # Step 3: Normalize
        u_int = (x_int * s_int) >> __F
        u_real = u_int / __SCALE

        # Step 4: Polynomial approximation
        a, b, c = _POLY_A_FLOAT, _POLY_B_FLOAT, _POLY_C_FLOAT
        g_real = a * u_real * u_real + b * u_real + c

        # Step 5: Compensate
        g_int = round(g_real * __SCALE)
        y_int = (g_int * t_int) >> __F
        y_real = y_int / __SCALE

        results[idx] = y_real

    return results[0] if len(results) == 1 else results


def rsqrt_msnzb_comparison(x):
    """
    rsqrt using comparison-based MSNZB (no bit decomposition).

    This version uses parallel comparisons to compute MSNZB directly in
    the arithmetic domain, avoiding the A2B + prefix-OR approach.

    Args:
        x: ArithmeticSharedTensor (Q48.16 fixed-point)

    Returns:
        ArithmeticSharedTensor (Q48.16 fixed-point)

    Communication rounds (2PC):
        - MSNZB via comparison: 8 rounds (7 batched A2B + 1 batched B2A)
        - Normalize (MulA): 1 round
        - Polynomial (MulA): 1 round
        - Compensate (MulA): 1 round
        Total: 11 rounds

    Comparison with previous approaches:
        - Original (A2B + prefix-OR): 18 rounds
        - This (comparison-based): 11 rounds
        - Savings: 7 rounds (39% reduction)

    Algorithm:
        1. Comparison-based MSNZB: compute z_k = [x >= 2^k] - [x >= 2^{k+1}]
           All K comparisons are batched together (8 rounds)
        2. Table lookup: s = Σ z_k * C[k], t = Σ z_k * D[k] (local)
        3. Normalize: u = x * s (1 round)
        4. Polynomial: g = a*u^2 + b*u + c (1 round)
        5. Compensate: y = g * t (1 round)

    Security:
        - All operations use standard MPC primitives
        - Comparison results remain secret-shared
        - Table lookup uses arithmetic one-hot, no index revealed
    """
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from .msnzb_comparison import msnzb_comparison

    device = x.device
    original_shape = x.size()

    # Flatten for batch processing
    x_flat = x.flatten()

    # =========================================================================
    # Step 1: Comparison-based MSNZB (8 rounds)
    # =========================================================================
    # Returns ArithmeticSharedTensor one-hot of shape (num_buckets, batch_size)
    # z_k = 1 iff 2^k <= x < 2^{k+1}
    # Input range: x_real ∈ (0, 128] → x_int ∈ (0, 2^23]
    # MSNZB bucket: k ∈ [0, 23], so we need 24 buckets
    num_buckets = 24
    z_onehot = msnzb_comparison(x_flat, num_buckets=num_buckets)

    # =========================================================================
    # Step 2: Secure table lookup (local - z is already arithmetic)
    # =========================================================================
    # s = Σ z_k * C[k], t = Σ z_k * D[k]
    # Since z is ArithmeticSharedTensor, this is just local multiplication + sum

    C_table = _C_TABLE[:num_buckets].to(device)
    D_table = _D_TABLE[:num_buckets].to(device)

    # Reshape tables for broadcasting: (num_buckets,) -> (num_buckets, 1)
    C_expanded = C_table.view(num_buckets, 1)
    D_expanded = D_table.view(num_buckets, 1)

    # Weighted sum: s = Σ z_k * C[k]
    s_tensor = (z_onehot * C_expanded).sum(dim=0)  # shape: (batch_size,)
    t_tensor = (z_onehot * D_expanded).sum(dim=0)  # shape: (batch_size,)

    # Reshape to original shape
    s = ArithmeticSharedTensor.from_shares(
        s_tensor.share.view(original_shape), precision=0
    )
    t = ArithmeticSharedTensor.from_shares(
        t_tensor.share.view(original_shape), precision=0
    )

    # =========================================================================
    # Step 3: Normalize u = Trunc_f(x * s) (1 round)
    # =========================================================================
    # x and s are both in Q48.16 (but with encoder scale = 1)
    # x * s gives Q48.32, need to truncate to Q48.16
    xs = x * s  # MPC multiplication
    u = xs.div(2 ** __F)  # Truncation (right shift)

    # =========================================================================
    # Step 4: Polynomial g(u) = a*u^2 + b*u + c (1 round)
    # =========================================================================
    # All values are in Q48.16 fixed-point with encoder scale = 1
    # Use integer coefficients to avoid float truncation issues

    # u * u gives u^2 (Q48.32 scale)
    u2 = u * u  # MPC multiplication: result in Q48.32

    # Compute: a * u^2 (scaled by 2^48) -> truncate to Q48.16
    au2 = _POLY_A * u2  # a_int * u2_int = (a * 2^16) * (u^2 * 2^32) = a * u^2 * 2^48
    au2_trunc = au2.div(2 ** (2 * __F))  # Truncate to Q48.16

    # Compute: b * u (scaled by 2^32) -> truncate to Q48.16
    bu = _POLY_B * u  # b_int * u_int = (b * 2^16) * (u * 2^16) = b * u * 2^32
    bu_trunc = bu.div(2 ** __F)  # Truncate to Q48.16

    # c is already in Q48.16
    g = au2_trunc + bu_trunc + _POLY_C

    # =========================================================================
    # Step 5: Compensate y = Trunc_f(g * t) (1 round)
    # =========================================================================
    # g is in Q48.16, t is in Q48.16 (compensation factor)
    # g * t gives Q48.32, truncate to Q48.16
    gt = g * t
    y = gt.div(2 ** __F)

    return y


__all__ = [
    "rsqrt_msnzb_comparison",  # Main 2PC implementation (11 rounds)
    "rsqrt_msnzb_plaintext",   # Plaintext reference for testing
    "_build_tables_option_a",
    "_build_tables_option_b",
]
