#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Prefix-OR based MSNZB implementation with O(log n) communication rounds.

Algorithm:
1. Prefix OR: Compute p[i] = x[i] | x[i+1] | ... | x[n-1]
2. Edge detection: m[i] = p[i] AND NOT(p[i+1])

Communication rounds: 7 (6 for prefix OR + 1 for edge detection)

Reference:
- Damgård et al. TCC 2006: "Unconditionally Secure Constant-Rounds
  Multi-party Computation for Equality, Comparison, Bits and Exponentiation"
"""

import torch
import crypten.communicator as comm

__BITS = 64
__LOG_BITS = 6
__CLEAR_MSB_MASK = 0x7FFFFFFFFFFFFFFF  # textbittext


def prefix_or(x):
    """
    Compute prefix OR from MSB to LSB.
    Result: p[i] = x[i] | x[i+1] | ... | x[63]

    Args:
        x: BinarySharedTensor, shape can be (batch_size,) or scalar

    Returns:
        BinarySharedTensor with prefix OR computed

    Communication rounds: 6 (for 64-bit)

    Algorithm:
        textcomputetext OR:
        - k=0: p = p | (p >> 1)   # textbittext1bit
        - k=1: p = p | (p >> 2)   # textbittext2bit
        - k=2: p = p | (p >> 4)   # textbittext4bit
        - ...
        - k=5: p = p | (p >> 32)  # textbittext32bit
    """
    p = x.clone()
    for k in range(__LOG_BITS):  # k = 0,1,2,3,4,5
        shift = 1 << k  # shift = 1,2,4,8,16,32
        p_shifted = p.rshift(shift)  # text
        p = p | p_shifted  # OR text 1 text AND communication
    return p


def msnzb_one_hot(x):
    """
    Compute MSNZB as one-hot encoding.

    For each position i, result[i] = 1 iff:
      - x[i] = 1
      - x[j] = 0 for all j > i

    When x = 0, returns all zeros (no MSNZB).

    Args:
        x: BinarySharedTensor

    Returns:
        BinarySharedTensor with one-hot MSNZB

    Communication rounds: 7 (6 for prefix OR + 1 for edge detection)

    Example:
        x = 0b00101100 (MSNZB at position 5)
        prefix_or(x) = 0b00111111
        edge detection: 0b00100000 (one-hot at position 5)
    """
    # Step 1: Prefix OR (6 text)
    p = prefix_or(x)

    # Step 2: Edge detection (1 text)
    # m[i] = p[i] AND NOT(p[i+1])
    # text:p[i+1] text p >> 1

    p_shifted = p.rshift(1)  # text

    # text:textbit
    # text MSNZB textbit63text,resulttexterror
    # textbittext1,text ~p_shifted textbittext0
    if comm.get().get_rank() == 0:
        p_shifted.share = p_shifted.share & __CLEAR_MSB_MASK

    # m = p AND NOT(p_shifted)
    p_shifted_neg = ~p_shifted
    m = p & p_shifted_neg

    return m


__all__ = ["prefix_or", "msnzb_one_hot"]
