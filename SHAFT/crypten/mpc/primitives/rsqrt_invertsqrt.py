#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Secure 2PC InvertSqrt using A2B + prefix-OR based MSNZB.

Based on: InvertSqrt (PPMLP'20, Lu et al.)

Input Range:
    x_real ∈ (0, 128] (text)
    x_int = x_real × 2^16 ∈ (0, 8388608] = (0, 2^23]

Fixed-point Format:
    64-bit integer with 16-bit fractional precision (Q48.16)

Algorithm:
    1. A2B: Convert arithmetic share to binary share (7 rounds)
    2. Prefix-OR + edge detection: Find MSNZB as one-hot (7 rounds)
    3. B2A: Convert one-hot bits back to arithmetic (1 round)
    4. Table lookup: s = Σ z_k * C[k], t = Σ z_k * D[k] (local)
    5. Normalize: u = x * s, where u_real ∈ [0.5, 1) (1 round)
    6. Polynomial: g(u) = a*u^2 + b*u + c ≈ 1/sqrt(u) (1 round)
    7. Compensate: y = g * t (1 round)

Communication rounds (2PC):
    - A2B (edaBits): 7 rounds (1 reveal + 6 SPK tree)
    - MSNZB via prefix-OR: 7 rounds (6 prefix + 1 edge detection)
    - B2A for one-hot bits: 1 round
    - Normalize (MulA): 1 round
    - Polynomial (MulA): 1 round
    - Compensate (MulA): 1 round
    Total: ~18 rounds

Communication volume: ~0.24 KB per element (vs ~10.4 KB for comparison-based)

Tradeoff:
    - More rounds than comparison-based (~18 vs ~11)
    - Much lower bandwidth (~43x less communication)
    - Best for bandwidth-constrained scenarios

Security:
    - All operations use standard MPC primitives
    - Only masked values are revealed (masked by random r in A2B)
    - One-hot encoding protects index information

Reference:
    - Lu et al. PPMLP'20: "Practical Secure Computation of Machine Learning"
    - Damgård et al. TCC 2006: "Unconditionally Secure Constant-Rounds
      Multi-party Computation for Equality, Comparison, Bits and Exponentiation"
"""

import torch
import math
import crypten
import crypten.communicator as comm

from .binary import BinarySharedTensor

# Fixed-point parameters
__F = 16  # Fractional bits (Q48.16)
__SCALE = 2 ** __F  # 65536
__BITS = 64


def _build_tables_option_a():
    """
    Build C and D lookup tables for Option A (u ∈ [0.5, 1)).

    MSNZB returns t = floor(log2(x_int))
    We want u_real = x_real * 2^{-(t - f + 1)} ∈ [0.5, 1)

    C[k] = 2^{2f - k - 1}  (scaling factor for normalization)
    D[k] = round(2^{(3f - k - 1)/2})  (compensation factor)

    Returns:
        C_table: torch.Tensor of shape (64,), dtype=torch.long
        D_table: torch.Tensor of shape (64,), dtype=torch.long
    """
    f = __F  # 16
    C_table = torch.zeros(64, dtype=torch.long)
    D_table = torch.zeros(64, dtype=torch.long)

    for k in range(64):
        # C[k] = 2^{2f - k - 1} = 2^{31 - k}
        c_exp = 2 * f - k - 1  # 31 - k
        if c_exp >= 0:
            C_table[k] = 1 << c_exp
        else:
            # For large k, C becomes fractional (< 1 in integer terms)
            C_table[k] = 0

        # D[k] = round(2^{(3f - k - 1)/2}) = round(2^{(47 - k)/2})
        d_exp = (3 * f - k - 1) / 2.0  # (47 - k) / 2
        D_table[k] = round(2 ** d_exp)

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


def rsqrt_invertsqrt_plaintext(x_real):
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


def rsqrt_invertsqrt(x):
    """
    InvertSqrt using A2B + prefix-OR based MSNZB.

    This version uses A2B conversion followed by prefix-OR to compute
    MSNZB, achieving low communication volume at the cost of more rounds.

    Args:
        x: ArithmeticSharedTensor (Q48.16 fixed-point)

    Returns:
        ArithmeticSharedTensor (Q48.16 fixed-point)

    Communication rounds (2PC):
        - A2B (edaBits): 7 rounds
        - MSNZB via prefix-OR: 7 rounds
        - B2A for one-hot: 1 round
        - Normalize (MulA): 1 round
        - Polynomial (MulA): 1 round
        - Compensate (MulA): 1 round
        Total: ~18 rounds

    Communication volume: ~0.24 KB per element

    Comparison with comparison-based approach:
        - Comparison-based: 11 rounds, ~10.4 KB
        - This (prefix-OR): ~18 rounds, ~0.24 KB
        - ~43x less bandwidth, ~1.6x more rounds

    Algorithm:
        1. A2B: Convert arithmetic share to binary share
        2. Prefix-OR + edge detection: Find MSNZB as one-hot
        3. B2A: Convert one-hot bits to arithmetic shares
        4. Table lookup: s = Σ z_k * C[k], t = Σ z_k * D[k]
        5. Normalize: u = Trunc_f(x * s)
        6. Polynomial: g = a*u^2 + b*u + c
        7. Compensate: y = Trunc_f(g * t)

    Security:
        - All operations use standard MPC primitives
        - A2B reveals only masked value (safe due to random r)
        - One-hot encoding protects index information
    """
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from .converters import _A2B
    from .msnzb_prefix import msnzb_one_hot
    from . import beaver

    device = x.device
    original_shape = x.size()

    # Flatten for batch processing
    x_flat = x.flatten()
    batch_size = x_flat.size()[0] if len(x_flat.size()) > 0 else 1

    # =========================================================================
    # Step 1: A2B Conversion (log P rounds for P parties)
    # =========================================================================
    # Convert arithmetic shares to binary shares
    # Uses the standard CrypTen A2B which stacks and sums binary shares
    x_binary = _A2B(x_flat)

    # =========================================================================
    # Step 2: MSNZB via prefix-OR + edge detection (7 rounds)
    # =========================================================================
    # Compute one-hot encoding of MSNZB position
    # z_onehot_binary[k] = 1 iff bit k is the MSNZB
    z_onehot_binary = msnzb_one_hot(x_binary)

    # =========================================================================
    # Step 3: B2A for one-hot bits (1 round)
    # =========================================================================
    # Extract bits 0..23 (covering x_real ∈ (0, 128])
    # and convert to arithmetic shares
    num_buckets = 24

    # Extract each bit position
    z_bits_list = []
    for k in range(num_buckets):
        # Extract bit k: (z_onehot >> k) & 1
        bit_k = (z_onehot_binary >> k) & 1
        z_bits_list.append(bit_k)

    # Stack bits: shape (num_buckets, batch_size)
    z_bits_stacked = BinarySharedTensor.stack(z_bits_list)

    # Batch B2A conversion (1 round for all bits)
    z_arith = beaver.B2A_single_bit(z_bits_stacked)

    # =========================================================================
    # Step 4: Secure table lookup (local - z is already arithmetic)
    # =========================================================================
    # s = Σ z_k * C[k], t = Σ z_k * D[k]
    # Since z is ArithmeticSharedTensor, this is just local multiplication + sum

    C_table = _C_TABLE[:num_buckets].to(device)
    D_table = _D_TABLE[:num_buckets].to(device)

    # Reshape tables for broadcasting: (num_buckets,) -> (num_buckets, 1)
    C_expanded = C_table.view(num_buckets, 1)
    D_expanded = D_table.view(num_buckets, 1)

    # Weighted sum: s = Σ z_k * C[k]
    s_tensor = (z_arith * C_expanded).sum(dim=0)  # shape: (batch_size,)
    t_tensor = (z_arith * D_expanded).sum(dim=0)  # shape: (batch_size,)

    # Reshape to original shape
    s = ArithmeticSharedTensor.from_shares(
        s_tensor.share.view(original_shape), precision=0
    )
    t = ArithmeticSharedTensor.from_shares(
        t_tensor.share.view(original_shape), precision=0
    )

    # =========================================================================
    # Step 5: Normalize u = Trunc_f(x * s) (1 round)
    # =========================================================================
    # x and s are both in Q48.16 (but with encoder scale = 1)
    # x * s gives Q48.32, need to truncate to Q48.16
    xs = x * s  # MPC multiplication
    u = xs.div(2 ** __F)  # Truncation (right shift)

    # =========================================================================
    # Step 6: Polynomial g(u) = a*u^2 + b*u + c (1 round)
    # =========================================================================
    # All values are in Q48.16 fixed-point with encoder scale = 1
    # u is in Q48.16: u_int = u_real * 2^16
    # u^2 in Q48.32: u2_int = u_real^2 * 2^32
    # We need: g = (a * u^2 + b * u * 2^16 + c * 2^32) / 2^32
    #        = a * u_real^2 + b * u_real + c (in Q48.16)

    # u * u gives u^2 (Q48.32 scale)
    u2 = u * u  # MPC multiplication: result in Q48.32

    # Method: Use integer coefficients
    # g_int = (a_int * u2_int / 2^16 + b_int * u_int + c_int * 2^16) / 2^16
    # where a_int, b_int, c_int are coefficients * 2^16

    # Compute: a * u^2 (scaled by 2^48) -> truncate to 2^32 -> then to 2^16
    au2 = _POLY_A * u2  # a_int * u2_int = (a * 2^16) * (u^2 * 2^32) = a * u^2 * 2^48
    au2_trunc = au2.div(2 ** (2 * __F))  # Truncate to Q48.16: a * u^2 * 2^16

    # Compute: b * u (scaled by 2^32) -> truncate to 2^16
    bu = _POLY_B * u  # b_int * u_int = (b * 2^16) * (u * 2^16) = b * u * 2^32
    bu_trunc = bu.div(2 ** __F)  # Truncate to Q48.16: b * u * 2^16

    # c is already in Q48.16
    g = au2_trunc + bu_trunc + _POLY_C

    # =========================================================================
    # Step 7: Compensate y = Trunc_f(g * t) (1 round)
    # =========================================================================
    # g is in Q48.16, t is in Q48.16 (compensation factor, not scaled)
    # g * t gives Q48.32, truncate to Q48.16
    gt = g * t
    y = gt.div(2 ** __F)

    return y


__all__ = [
    "rsqrt_invertsqrt",        # Main 2PC implementation (~18 rounds, ~0.24 KB)
    "rsqrt_invertsqrt_plaintext",  # Plaintext reference for testing
    "_build_tables_option_a",
]
