#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Scalar Lookup Table (LUT) primitive for MPC

Provides secure scalar lookup operations using one-hot encoding and
masked index techniques. Unlike vector lookup (Embedding), this returns
scalar values from a 1D table.

Usage:
    >>> import torch
    >>> import crypten
    >>> from crypten.mpc.primitives.lookup_scalar import scalar_lookup
    >>>
    >>> # Create a 1D lookup table
    >>> table = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    >>>
    >>> # Encrypt indices
    >>> indices = crypten.cryptensor([0, 2, 4])
    >>>
    >>> # Perform secure lookup
    >>> result = scalar_lookup(indices, table)
    >>> # result = [10.0, 30.0, 50.0]
"""

import torch
import crypten
import crypten.communicator as comm
from crypten.encoder import FixedPointEncoder


def scalar_lookup(indices, table, provider=None):
    """
    Secure scalar lookup using one-hot encoding and masked index technique.

    This function performs a lookup in a 1D table using encrypted indices,
    returning scalar values while preserving index privacy.

    Args:
        indices (MPCTensor or Tensor): Encrypted or plaintext indices
            - Shape: [batch_size] for 1D lookup
            - Shape: [batch_size, seq_len] for 2D lookup
        table (Tensor): 1D lookup table of scalar values
            - Shape: [table_size]
            - Must be on the same device as indices
        provider (CrypTenProvider, optional): MPC provider for generating
            one-hot pairs. If None, uses default provider.

    Returns:
        MPCTensor or Tensor: Lookup results with same shape as indices
            - Shape matches input indices
            - Contains scalar values from table

    Algorithm:
        1. Generate one-hot pair (r, v) where v = one_hot(r)
        2. Compute masked index: j = (indices - r) mod table_size
        3. Reveal j (safe due to random mask r)
        4. Shift v by j to get one_hot(indices)
        5. Compute dot product: one_hot(indices) · table

    Security:
        - Indices remain encrypted throughout
        - Only masked index j is revealed (information-theoretically secure)
        - Uses arithmetic secret sharing (not boolean)

    Example:
        >>> # Basic usage
        >>> table = torch.tensor([15.5, 18.2, 20.3, 22.1, 25.0])
        >>> indices = crypten.cryptensor([0, 2, 4])
        >>> temperatures = scalar_lookup(indices, table)
        >>> # temperatures.get_plain_text() = [15.5, 20.3, 25.0]

        >>> # Batch lookup
        >>> indices_2d = crypten.cryptensor([[0, 1], [2, 3]])
        >>> result = scalar_lookup(indices_2d, table)
        >>> # result.shape = [2, 2]

    References:
        - SHAFT Embedding layer: crypten/nn/module.py:3330-3360
        - One-hot pair generation: crypten/mpc/provider/ttp_provider.py:401-407
    """
    # Validate table dimensions
    if not isinstance(table, torch.Tensor):
        raise TypeError(f"table must be torch.Tensor, got {type(table)}")

    if len(table.shape) != 1:
        raise ValueError(f"table must be 1D, got shape {table.shape}")

    table_size = table.shape[0]

    # =========================================================================
    # Case 1: Plaintext indices - direct indexing
    # =========================================================================
    # Check if indices is encrypted (either MPCTensor or ArithmeticSharedTensor)
    from crypten.mpc.primitives import ArithmeticSharedTensor
    is_encrypted = crypten.is_encrypted_tensor(indices) or isinstance(indices, ArithmeticSharedTensor)
    if not is_encrypted:
        indices_long = indices.long()
        result = table[indices_long]
        return result

    # =========================================================================
    # Case 2: Encrypted indices - use one-hot method
    # =========================================================================

    # Get MPC provider
    if provider is None:
        provider = crypten.mpc.get_default_provider()

    # Save original shape and device
    # Handle both MPCTensor (.shape) and ArithmeticSharedTensor (.size())
    original_shape = indices.shape if hasattr(indices, 'shape') else indices.size()
    indices_device = indices.device

    # Step 1: Generate one-hot pair (r, v)
    # r: random index (arithmetic secret shared, precision=0)
    # v: one_hot(r) (arithmetic secret shared, precision=0)
    r, v = provider.generate_one_hot_pair(
        indices.size(), table_size, device=indices_device
    )

    # Step 2: Compute masked index
    # j = (indices - r) mod table_size
    #
    # IMPORTANT: indices may have non-zero precision (e.g., precision=16 for fixed-point),
    # while r has precision=0 (integer). We need to:
    # 1. Scale r to match indices' precision
    # 2. Perform the subtraction
    # 3. Decode to get the integer result
    #
    # This approach is mathematically equivalent to: j = floor(indices_value) - r_value
    indices_scale = indices.encoder._scale
    if indices_scale != 1:
        # Scale r up to match indices' precision
        # r_scaled = r * scale, so (indices - r_scaled) / scale = indices_value - r_value
        r_scaled_share = r.share * indices_scale
        from crypten.mpc.primitives import ArithmeticSharedTensor
        r_scaled = ArithmeticSharedTensor.from_shares(r_scaled_share, precision=indices.encoder._precision_bits)
        j_enc = indices - r_scaled
        # Decode and use floor (not truncate) to get integer result
        # .long() truncates towards zero, but we need floor for correct modular arithmetic
        # e.g., -7.5.long() = -7, but floor(-7.5) = -8
        j = j_enc.get_plain_text().floor().long() % table_size
    else:
        j = indices - r
        # Reveal j (safe because r is random mask)
        j = j.get_plain_text().int() % table_size

    # Step 3: Shifting - convert one_hot(r) to one_hot(indices)
    # Use circular shift: one_hot(indices) = shift(one_hot(r), j)
    if len(original_shape) == 1:
        # 1D case: [batch_size]
        batch_size = original_shape[0]
        j = j.unsqueeze(-1)  # [batch_size, 1]

        # Create index array for shifting
        arange = torch.arange(table_size, device=indices_device)
        arange = arange.view([1, table_size]).repeat((batch_size, 1))

        # Compute shifted indices
        shifted_indices = (arange - j) % table_size

        # Gather to perform shift
        indices_onehot = v.gather(1, shifted_indices)  # [batch_size, table_size]

    elif len(original_shape) == 2:
        # 2D case: [batch_size, seq_len]
        batch_size, seq_len = original_shape
        j = j.unsqueeze(-1)  # [batch_size, seq_len, 1]

        # Create index array for shifting
        arange = torch.arange(table_size, device=indices_device)
        arange = arange.view([1, 1, table_size])
        arange = arange.repeat((batch_size, seq_len, 1))

        # Compute shifted indices
        shifted_indices = (arange - j) % table_size

        # Gather to perform shift
        indices_onehot = v.gather(2, shifted_indices)  # [batch_size, seq_len, table_size]

    else:
        # Multi-dimensional case: flatten then reshape
        indices_flat = indices.flatten()
        v_flat = v.reshape(-1, table_size)
        j_flat = j.flatten().unsqueeze(-1)

        # Create index array for shifting
        arange = torch.arange(table_size, device=indices_device)
        arange = arange.view([1, table_size]).repeat((indices_flat.numel(), 1))

        # Compute shifted indices
        shifted_indices = (arange - j_flat) % table_size

        # Gather to perform shift
        indices_onehot_flat = v_flat.gather(1, shifted_indices)

        # Reshape to original shape + table_size
        indices_onehot = indices_onehot_flat.reshape(*original_shape, table_size)

    # Step 4: Dot product lookup
    # result = one_hot(indices) · table
    # For scalar: [batch, table_size] · [table_size] = [batch]
    #
    # IMPORTANT: indices_onehot has precision=0 (integer encoding).
    # When multiplied with float table values, we need to ensure proper
    # float precision. We do this by multiplying with table values that
    # are encoded to the share directly.
    #
    # The one-hot vector is {0, 1} encoded as integers, so:
    # result = sum(one_hot_i * table_i) = table_j where j is the index
    #
    # Since one_hot is precision=0, we need to:
    # 1. Convert one_hot to float precision (default 16 bits)
    # 2. Then multiply with table values
    #
    # Method: Create a new ArithmeticSharedTensor with default precision
    # by re-encoding the one-hot shares.
    from crypten.encoder import FixedPointEncoder
    default_encoder = FixedPointEncoder()  # Uses default precision (16 bits)
    default_scale = default_encoder._scale

    # Convert one-hot from precision=0 to default precision
    # Since one-hot values are 0 or 1, we just need to scale up the shares
    indices_onehot_scaled_share = indices_onehot.share * default_scale
    indices_onehot_float = ArithmeticSharedTensor.from_shares(
        indices_onehot_scaled_share,
        precision=default_encoder._precision_bits
    )

    table_expanded = table.unsqueeze(0)  # [1, table_size]

    # Element-wise multiplication then sum
    if len(original_shape) == 1:
        result = (indices_onehot_float * table_expanded).sum(dim=1)  # [batch_size]
    elif len(original_shape) == 2:
        table_expanded = table_expanded.unsqueeze(0)  # [1, 1, table_size]
        result = (indices_onehot_float * table_expanded).sum(dim=2)  # [batch_size, seq_len]
    else:
        # Add dimensions to table for broadcasting
        for _ in range(len(original_shape)):
            table_expanded = table_expanded.unsqueeze(0)
        result = (indices_onehot_float * table_expanded).sum(dim=-1)

    return result


def batched_scalar_lookup(indices, table, provider=None):
    """
    Batched scalar lookup for 2D indices.

    This is a convenience wrapper around scalar_lookup for explicitly
    handling 2D batch inputs.

    Args:
        indices (MPCTensor): Encrypted indices
            - Shape: [batch_size, seq_len]
        table (Tensor): 1D lookup table
            - Shape: [table_size]
        provider (optional): MPC provider

    Returns:
        MPCTensor: Lookup results
            - Shape: [batch_size, seq_len]

    Example:
        >>> table = torch.arange(0, 1, 0.1)  # [0.0, 0.1, ..., 0.9]
        >>> indices = crypten.cryptensor([[0, 1, 2], [3, 4, 5]])
        >>> result = batched_scalar_lookup(indices, table)
        >>> # result.shape = [2, 3]
        >>> # result = [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]]
    """
    if len(indices.shape) != 2:
        raise ValueError(
            f"batched_scalar_lookup expects 2D indices, got shape {indices.shape}"
        )

    return scalar_lookup(indices, table, provider)


# Alias for consistency with SHAFT naming conventions
lookup = scalar_lookup


__all__ = ["scalar_lookup", "batched_scalar_lookup", "lookup"]
