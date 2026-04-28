#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Secure 2PC rsqrt using LUT + Newton-Raphson.

Algorithm:
    1. u = x >> 6 (divide by 64, local operation)
    2. MSNZB via A2B + prefix-OR to get bucket index
    3. LUT lookup: y0 = Σ z[k] * LUT[k] (one-hot selection)
    4. Newton-Raphson: y = y * (3 - u * y²) / 2 (2 iterations)
    5. Scale back: result = y / sqrt(64) = y >> 3 (approximately)

Input Range:
    x_real ∈ [1, 128] (variance + epsilon in LayerNorm)
    x_int = x_real × 2^16 ∈ [65536, 8388608]

Fixed-point Format:
    64-bit integer with 16-bit fractional precision (Q48.16)

Communication Rounds (2PC):
    - u = x >> 6: Local (0 rounds)
    - MSNZB: 7-14 rounds (A2B + prefix-OR)
    - LUT lookup: 1 round (B2A for one-hot)
    - NR iteration 1: 2 rounds (2 multiplications)
    - NR iteration 2: 2 rounds (2 multiplications)
    Total: ~12-19 rounds

Accuracy:
    - 7 buckets + 2 NR: ~0.5% max relative error
    - 7 buckets + 3 NR: ~0.003% max relative error
    - 14 buckets + 2 NR: ~0.02% max relative error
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

# Scaling factor: divide by 64 to get u ∈ [1/64, 2]
__DIV_SHIFT = 6  # u = x >> 6

# LUT for rsqrt(u) where u ∈ [2^k, 2^{k+1})
# 7 buckets for k = -6, -5, -4, -3, -2, -1, 0
# LUT[i] = rsqrt(2^{k+0.5}) where k = i - 6
def _build_lut():
    """Build LUT for power-of-2 buckets.

    For bucket i (0 to 6):
        k = i - 6
        u ∈ [2^k, 2^{k+1})
        LUT[i] = rsqrt(2^{k+0.5}) = 2^{-(k+0.5)/2}

    Values are stored in Q48.16 fixed-point format.
    """
    LUT = []
    for i in range(7):
        k = i - 6  # k ranges from -6 to 0
        u_mid = 2.0 ** (k + 0.5)  # Geometric mean of bucket
        rsqrt_val = 1.0 / math.sqrt(u_mid)
        LUT.append(int(round(rsqrt_val * __SCALE)))
    return torch.tensor(LUT, dtype=torch.long)

# Edge case: u = 2.0 exactly (x = 128)
def _edge_value():
    """rsqrt(2.0) in Q48.16 format."""
    return int(round((1.0 / math.sqrt(2.0)) * __SCALE))

# Pre-compute LUT
_LUT = _build_lut()
_EDGE_VAL = _edge_value()

# Constants for Newton-Raphson
# y' = y * (3 - u*y²) / 2
_THREE = 3 * __SCALE  # 3.0 in Q48.16


def rsqrt_lut_nr_plaintext(x_real, nr_iters=2):
    """
    Plaintext reference implementation for testing.

    Args:
        x_real: float or numpy array, the real value
        nr_iters: number of Newton-Raphson iterations (default 2)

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
        x_int = int(round(x * __SCALE))

        # Step 1: Normalize u = x / 64
        u_int = x_int >> __DIV_SHIFT

        # Step 2: Find bucket via MSNZB
        # u_int = u * 2^16
        # If u ∈ [2^k, 2^{k+1}), then u_int ∈ [2^{k+16}, 2^{k+17})
        # MSNZB(u_int) = k + 16
        if u_int <= 0:
            results[idx] = 0
            continue

        msnzb = int(math.floor(math.log2(u_int)))
        bucket_idx = msnzb - 10  # k = msnzb - 16, bucket_idx = k + 6

        # Clamp to valid range
        if bucket_idx < 0:
            bucket_idx = 0
        elif bucket_idx > 6:
            bucket_idx = 6

        # Step 3: LUT lookup
        if u_int >= 2 * __SCALE:  # u >= 2.0
            y0_int = _EDGE_VAL
        else:
            y0_int = _LUT[bucket_idx].item()

        # Step 4: Newton-Raphson iterations
        y_int = y0_int
        for _ in range(nr_iters):
            # y' = y * (3 - u*y²) / 2
            # All in Q48.16 fixed-point
            y2 = y_int * y_int  # Q48.32
            uy2 = (u_int * y2) >> (2 * __F)  # Scale down to Q48.16
            diff = _THREE - uy2
            y_diff = y_int * diff  # Q48.32
            y_int = (y_diff >> __F) >> 1  # Scale and divide by 2

        # Step 5: Scale back
        # rsqrt(x) = rsqrt(u * 64) = rsqrt(u) / sqrt(64) = rsqrt(u) / 8
        # In fixed-point: result = y_int / 8 = y_int >> 3
        # More precisely: result = y_int * (1/sqrt(64)) / 2^16
        sqrt_64_inv = int(round((1.0 / math.sqrt(64)) * __SCALE))  # 8192
        result_int = (y_int * sqrt_64_inv) >> __F

        results[idx] = result_int / __SCALE

    return results[0] if len(results) == 1 else results


def rsqrt_lut_nr(x, nr_iters=2):
    """
    Secure rsqrt using LUT + Newton-Raphson.

    Args:
        x: ArithmeticSharedTensor (Q48.16 fixed-point)
        nr_iters: number of Newton-Raphson iterations (default 2)

    Returns:
        ArithmeticSharedTensor (Q48.16 fixed-point)

    Communication Rounds (2PC):
        - MSNZB: ~14 rounds (A2B + prefix-OR)
        - B2A: 1 round
        - NR iterations: 2 rounds each
        Total: ~17-19 rounds for 2 NR iterations

    Accuracy:
        - 2 NR iterations: ~0.5% max relative error
        - 3 NR iterations: ~0.003% max relative error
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
    # Step 1: Normalize u = x / 64 (local operation)
    # =========================================================================
    # x is in Q48.16, x >> 6 gives u in Q48.16
    u = x.div(64)  # This is a right shift, local operation

    # =========================================================================
    # Step 2: MSNZB via A2B + prefix-OR
    # =========================================================================
    u_flat = u.flatten()
    u_binary = _A2B(u_flat)
    z_onehot_binary = msnzb_one_hot(u_binary)

    # =========================================================================
    # Step 3: B2A for one-hot bits + LUT lookup
    # =========================================================================
    # We need buckets 0-6 (corresponding to MSNZB bits 10-16)
    # For u_int in Q48.16:
    #   If u ∈ [2^k, 2^{k+1}), then u_int ∈ [2^{k+16}, 2^{k+17})
    #   MSNZB = k + 16, so bit k+16 is set
    #   Bucket index = k + 6 = MSNZB - 10
    #
    # Edge case: u = 2.0 (x = 128) has MSNZB bit 17
    # We also extract bit 17 and use it with the edge value

    num_buckets = 7

    # Extract bits 10-17 (bit 17 is for u = 2.0 edge case)
    z_bits_list = []
    for k in range(num_buckets):
        bit_pos = k + 10  # Bits 10-16
        bit_k = (z_onehot_binary >> bit_pos) & 1
        z_bits_list.append(bit_k)

    # Also extract bit 17 for edge case (u >= 2.0)
    bit_17 = (z_onehot_binary >> 17) & 1
    z_bits_list.append(bit_17)

    # Stack bits: shape (num_buckets + 1, batch_size)
    z_bits_stacked = BinarySharedTensor.stack(z_bits_list)

    # Batch B2A conversion (1 round for all bits)
    z_arith = beaver.B2A_single_bit(z_bits_stacked)

    # LUT lookup: y0 = Σ z[k] * LUT[k] + z[7] * EDGE_VAL
    # Extend LUT with edge value
    LUT_extended = torch.cat([_LUT, torch.tensor([_EDGE_VAL], dtype=torch.long)])
    LUT_tensor = LUT_extended.to(device).view(num_buckets + 1, 1)
    y0_tensor = (z_arith * LUT_tensor).sum(dim=0)  # shape: (batch_size,)

    # Reshape back
    y0 = ArithmeticSharedTensor.from_shares(
        y0_tensor.share.view(original_shape), precision=0
    )

    # =========================================================================
    # Step 4: Newton-Raphson iterations
    # =========================================================================
    # y' = y * (3 - u*y²) / 2
    # Each iteration: 2 multiplications (y² and y*diff)

    y = y0
    for _ in range(nr_iters):
        # y² (MPC multiplication)
        y2 = y * y

        # u * y² and scale down
        uy2 = u * y2
        uy2_scaled = uy2.div(2 ** (2 * __F))  # Scale from Q48.48 to Q48.16

        # 3 - u*y²
        diff = _THREE - uy2_scaled

        # y * (3 - u*y²)
        y_diff = y * diff

        # Divide by 2^17 (scale down + divide by 2)
        y = y_diff.div(2 ** (__F + 1))

    # =========================================================================
    # Step 5: Scale back
    # =========================================================================
    # rsqrt(x) = rsqrt(u) / sqrt(64)
    # In Q48.16: result = y * (1/sqrt(64)) / 2^16
    sqrt_64_inv = int(round((1.0 / math.sqrt(64)) * __SCALE))  # 8192
    result = y * sqrt_64_inv
    result = result.div(__SCALE)

    return result


__all__ = [
    "rsqrt_lut_nr",           # Main 2PC implementation
    "rsqrt_lut_nr_plaintext", # Plaintext reference for testing
]
