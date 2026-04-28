#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Comparison-based MSNZB implementation using parallel batched comparisons.

Algorithm:
    For each k, compute: z_k = [x >= 2^k] - [x >= 2^{k+1}]

    This gives z_k = 1 iff x is in interval [2^k, 2^{k+1})

Key optimization: All K comparisons are batched together, using the same
number of rounds as a single comparison.

Communication rounds: 8 (7 for batched A2B + 1 for batched B2A)

Comparison with prefix-OR approach:
    - Prefix-OR: 14 rounds (7 A2B + 7 prefix-OR)
    - This approach: 8 rounds (7 batched A2B + 1 batched B2A)

    Savings: 6 rounds (43% reduction)
"""

import torch
import crypten.communicator as comm
from crypten.encoder import FixedPointEncoder

from .arithmetic import ArithmeticSharedTensor
from .binary import BinarySharedTensor
from .converters import _A2B
from . import beaver


def msnzb_comparison(x_arith, num_buckets=24):
    """
    Compute MSNZB one-hot vector using parallel comparisons.

    For input x > 0, returns one-hot vector z where:
        z_k = 1 iff 2^k <= x < 2^{k+1}

    Args:
        x_arith: ArithmeticSharedTensor with precision=0 (integer)
        num_buckets: Number of power-of-2 intervals to check (default 24)
                     Default covers x_real ∈ (0, 128] with Q48.16 format

    Returns:
        ArithmeticSharedTensor: one-hot vector of shape (num_buckets,) + x_arith.shape
            z_k = 1 when 2^k <= x < 2^{k+1}

    Communication rounds: 8
        - 7 rounds: Batched A2B for all (x - 2^k) values
        - 1 round: Batched B2A for sign bits

    Algorithm:
        1. Compute (x - 2^k) for k = 0..num_buckets (local)
        2. Stack into single tensor (local)
        3. Batched A2B to get binary representation (7 rounds)
        4. Extract sign bits (MSB) (local)
        5. Batched B2A to get arithmetic sign bits (1 round)
        6. Compute z_k = b_k - b_{k+1} where b_k = [x >= 2^k] = 1 - sign_k (local)

    Correctness:
        For x in [2^k, 2^{k+1}):
            b_k = [x >= 2^k] = 1
            b_{k+1} = [x >= 2^{k+1}] = 0
            z_k = b_k - b_{k+1} = 1 ✓

        For x not in [2^k, 2^{k+1}):
            Either b_k = b_{k+1} = 0 (x < 2^k) → z_k = 0
            Or b_k = b_{k+1} = 1 (x >= 2^{k+1}) → z_k = 0 ✓
    """
    device = x_arith.share.device
    original_shape = x_arith.share.shape

    # Limit num_buckets to avoid overflow (2^63 is negative in signed int64)
    # We need num_buckets + 1 powers, so max is 62 (to compute up to 2^62)
    # This covers values in [1, 2^62)
    max_buckets = 62
    if num_buckets > max_buckets:
        num_buckets = max_buckets

    # Step 1: Compute (x - 2^k) for k = 0..num_buckets (local)
    # We need num_buckets + 1 values to compute num_buckets z_k values
    powers = torch.tensor([2**k for k in range(num_buckets + 1)],
                          dtype=torch.long, device=device)

    # Broadcast subtraction: shape (num_buckets+1,) + original_shape
    # powers needs to be reshaped to broadcast correctly
    powers_reshaped = powers.view(-1, *([1] * len(original_shape)))
    diffs = x_arith.share.unsqueeze(0) - powers_reshaped

    # Step 2: Create stacked ArithmeticSharedTensor (local)
    stacked = ArithmeticSharedTensor.from_shares(diffs, precision=0)

    # Step 3: Batched A2B
    # All num_buckets+1 values are converted simultaneously
    # Note: Using _A2B instead of _A2B_edabits due to edabits implementation issues
    stacked_binary = _A2B(stacked)

    # Step 4: Extract sign bits (local)
    # MSB = 1 means negative (x < 2^k), MSB = 0 means non-negative (x >= 2^k)
    shift = 63  # For 64-bit integers
    sign_bits = (stacked_binary.share >> shift) & 1

    # Step 5: Batched B2A for sign bits (1 round)
    # Create BinarySharedTensor for sign bits
    sign_binary = BinarySharedTensor.from_shares(sign_bits)

    # Convert to arithmetic: b_k = [x >= 2^k] = 1 - sign_bit
    # sign_bit = 1 means x < 2^k, sign_bit = 0 means x >= 2^k
    sign_arith = beaver.B2A_single_bit(sign_binary)  # 1 round
    b_vals = 1 - sign_arith  # b_k = [x >= 2^k]

    # Step 6: Compute z_k = b_k - b_{k+1} (local)
    # z_k = 1 iff x is in interval [2^k, 2^{k+1})
    z_onehot = b_vals[:-1] - b_vals[1:]  # shape (num_buckets,) + original_shape

    return z_onehot


def msnzb_comparison_index(x_arith, num_buckets=24):
    """
    Compute MSNZB as arithmetic shared index (not one-hot).

    For input x > 0, returns the index k such that 2^k <= x < 2^{k+1}.
    This is equivalent to floor(log2(x)).

    Args:
        x_arith: ArithmeticSharedTensor with precision=0 (integer)
        num_buckets: Number of power-of-2 intervals to check (default 24)
                     Default covers x_real ∈ (0, 128] with Q48.16 format

    Returns:
        ArithmeticSharedTensor: scalar or shape matching x_arith.shape
            Value k where 2^k <= x < 2^{k+1}

    Communication rounds: 8 (same as msnzb_comparison)
    """
    z_onehot = msnzb_comparison(x_arith, num_buckets)

    # Compute index: sum(k * z_k) for k = 0..num_buckets-1
    device = z_onehot.share.device
    indices = torch.arange(num_buckets, dtype=torch.long, device=device)

    # Reshape for broadcasting
    original_shape = x_arith.share.shape
    indices_reshaped = indices.view(-1, *([1] * len(original_shape)))

    # Weighted sum to get index
    index = (z_onehot * indices_reshaped).sum(dim=0)

    return index


__all__ = ["msnzb_comparison", "msnzb_comparison_index"]
