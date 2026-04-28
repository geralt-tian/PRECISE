#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Merged A2B + MSNZB protocol for efficient RSQRT computation.

This module combines Arithmetic-to-Binary (A2B) conversion with
Most Significant Non-Zero Bit (MSNZB) detection in a single function.

Communication Rounds:
    - A2B (SPK tree): 7 rounds (1 initial AND + 6 tree levels)
    - MSNZB (prefix-OR + edge): 7 rounds (6 prefix levels + 1 edge detection)
    - Total: 14 rounds

Security Guarantees:
    - All intermediate values remain in share form
    - Only Beaver-masked reveals are used (random values hide true data)
    - No plaintext values are exposed during computation
    - Safe for 2PC deployment

Algorithm Overview:
    1. A2B: Convert additive shares to XOR shares using SPK circuit
       - x_0 + x_1 (mod 2^64) -> z where z = x_0 ⊕ x_1 ⊕ carry
       - Uses Set-Propagate-Kill tree for carry computation

    2. MSNZB: Find most significant non-zero bit as one-hot encoding
       - Compute prefix-OR: p[i] = z[i] | z[i+1] | ... | z[63]
       - Edge detection: m[i] = p[i] AND NOT(p[i+1])

Reference:
    Damgård et al. TCC 2006: "Unconditionally Secure Constant-Rounds
    Multi-party Computation for Equality, Comparison, Bits and Exponentiation"
"""

import torch
import crypten.communicator as comm
from crypten.encoder import FixedPointEncoder

from .binary import BinarySharedTensor
from .converters import _A2B
from .msnzb_prefix import msnzb_one_hot, prefix_or


def merged_a2b_msnzb(x_arith):
    """
    Combined A2B + MSNZB protocol.

    Converts an ArithmeticSharedTensor to BinarySharedTensor and
    simultaneously computes the Most Significant Non-Zero Bit (MSNZB)
    as a one-hot encoding.

    Args:
        x_arith: ArithmeticSharedTensor to convert and find MSNZB

    Returns:
        tuple: (z_binary, msnzb_onehot)
            - z_binary: BinarySharedTensor, binary representation of x
            - msnzb_onehot: BinarySharedTensor, one-hot MSNZB encoding
              (bit position k = 1 iff floor(log2(x)) = k)

    Communication:
        14 rounds total (7 A2B + 7 MSNZB)

    Security:
        All intermediate values remain in share form throughout.
        Only Beaver-masked reveals are performed.

    Example:
        x = 0b00101100 (value = 44, MSNZB at position 5)
        z_binary represents 44 in binary shares
        msnzb_onehot = 0b00100000 (one-hot at position 5)

    Note:
        When x = 0, msnzb_onehot will be all zeros (no MSNZB defined).
    """
    # Step 1: A2B conversion (7 rounds)
    # Converts additive shares to XOR shares using SPK circuit
    z_binary = _A2B(x_arith)

    # Step 2: MSNZB detection (7 rounds)
    # Computes one-hot encoding of the most significant non-zero bit
    msnzb_onehot = msnzb_one_hot(z_binary)

    return z_binary, msnzb_onehot


def merged_a2b_msnzb_with_prefix(x_arith):
    """
    Extended version that also returns the prefix-OR result.

    This is useful when you need both MSNZB and prefix-OR for
    other computations (e.g., mantissa extraction in RSQRT).

    Args:
        x_arith: ArithmeticSharedTensor to convert and find MSNZB

    Returns:
        tuple: (z_binary, prefix_or_z, msnzb_onehot)
            - z_binary: BinarySharedTensor, binary representation of x
            - prefix_or_z: BinarySharedTensor, prefix-OR of z
            - msnzb_onehot: BinarySharedTensor, one-hot MSNZB encoding

    Communication:
        14 rounds (same as merged_a2b_msnzb, prefix-OR is intermediate result)
    """
    # Step 1: A2B conversion (7 rounds)
    z_binary = _A2B(x_arith)

    # Step 2: Prefix-OR (6 rounds, part of MSNZB)
    prefix_or_z = prefix_or(z_binary)

    # Step 3: Edge detection (1 round)
    # m[i] = prefix_or[i] AND NOT(prefix_or[i+1])
    __CLEAR_MSB_MASK = 0x7FFFFFFFFFFFFFFF

    p_shifted = prefix_or_z.rshift(1)
    if comm.get().get_rank() == 0:
        p_shifted.share = p_shifted.share & __CLEAR_MSB_MASK

    p_shifted_neg = ~p_shifted
    msnzb_onehot = prefix_or_z & p_shifted_neg

    return z_binary, prefix_or_z, msnzb_onehot


__all__ = ["merged_a2b_msnzb", "merged_a2b_msnzb_with_prefix"]
