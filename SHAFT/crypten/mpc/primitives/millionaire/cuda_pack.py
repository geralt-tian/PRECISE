#!/usr/bin/env python3

"""
CUDA optimizationtextbittext/text

textoptimization:
1. text GPU text/text
2. textcomputetext shift text
3. text torch.compile text(PyTorch 2.0+)
4. text
"""

import torch
from typing import Dict, Tuple

# text:textcomputetext shift text
_shift_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}


def get_shifts(values_per_long: int, bits_per_value: int, device: torch.device) -> torch.Tensor:
    """
    textcomputetext shift text(text)

    Args:
        values_per_long: text long text
        bits_per_value: textbittext
        device: text

    Returns:
        shift text [0, bits_per_value, 2*bits_per_value, ...]
    """
    key = (values_per_long, bits_per_value, str(device))
    if key not in _shift_cache:
        _shift_cache[key] = torch.arange(
            values_per_long, dtype=torch.long, device=device
        ) * bits_per_value
    return _shift_cache[key]


def pack_bits_to_longs_cuda(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """
    CUDA optimizationtextbittext(text GPU text)

    Args:
        bits: text (n,) text,text bits_per_value bit
        bits_per_value: textbittext (1-32)

    Returns:
        text long text
    """
    device = bits.device
    n = bits.numel()
    values_per_long = 64 // bits_per_value
    num_longs = (n + values_per_long - 1) // values_per_long
    mask = (1 << bits_per_value) - 1

    # textinputtext long text
    bits_long = bits.long() & mask

    # text num_longs * values_per_long(text)
    padded_size = num_longs * values_per_long
    if n < padded_size:
        bits_padded = torch.zeros(padded_size, dtype=torch.long, device=device)
        bits_padded[:n] = bits_long
    else:
        bits_padded = bits_long

    # reshape text (num_longs, values_per_long)
    bits_reshaped = bits_padded.view(num_longs, values_per_long)

    # textcomputetext shift text
    shifts = get_shifts(values_per_long, bits_per_value, device)

    # text:text
    packed = (bits_reshaped << shifts).sum(dim=1)

    return packed


def unpack_longs_to_bits_cuda(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
    """
    CUDA optimizationtextbittext(text GPU text)

    Args:
        packed: text long text
        n: text
        bits_per_value: textbittext (1-32)

    Returns:
        text (n,) text
    """
    device = packed.device
    values_per_long = 64 // bits_per_value
    mask = (1 << bits_per_value) - 1
    num_longs = packed.numel()

    # textcomputetext shift text
    shifts = get_shifts(values_per_long, bits_per_value, device)

    # text:text
    # packed: (num_longs,) -> (num_longs, 1)
    # shifts: (values_per_long,)
    # text: (num_longs, values_per_long)
    unpacked_2d = (packed.unsqueeze(1) >> shifts) & mask

    # text n text
    unpacked = unpacked_2d.flatten()[:n]

    return unpacked


def pack_2d_to_longs_cuda(data: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """CUDA optimizationtext 2D datatext"""
    return pack_bits_to_longs_cuda(data.flatten(), bits_per_value)


def unpack_longs_to_2d_cuda(packed: torch.Tensor, batch: int, N: int, bits_per_value: int) -> torch.Tensor:
    """CUDA optimizationtext 2D datatext"""
    total_values = batch * N
    flat = unpack_longs_to_bits_cuda(packed, total_values, bits_per_value)
    return flat.view(batch, N)


# text torch.compile optimization(PyTorch 2.0+)
try:
    import torch._dynamo

    # textfunction
    pack_bits_to_longs_compiled = torch.compile(pack_bits_to_longs_cuda, mode="reduce-overhead")
    unpack_longs_to_bits_compiled = torch.compile(unpack_longs_to_bits_cuda, mode="reduce-overhead")

    _USE_COMPILED = True
except (ImportError, AttributeError):
    _USE_COMPILED = False
    pack_bits_to_longs_compiled = pack_bits_to_longs_cuda
    unpack_longs_to_bits_compiled = unpack_longs_to_bits_cuda


def pack_bits_to_longs_optimized(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """
    text

    - CUDA text:text CUDA optimizationtext
    - CPU text:text(text)
    """
    if bits.is_cuda:
        if _USE_COMPILED:
            return pack_bits_to_longs_compiled(bits, bits_per_value)
        return pack_bits_to_longs_cuda(bits, bits_per_value)
    else:
        # CPU text:text
        from .dealer_ot_packed import pack_bits_to_longs
        return pack_bits_to_longs(bits, bits_per_value)


def unpack_longs_to_bits_optimized(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
    """
    text
    """
    if packed.is_cuda:
        if _USE_COMPILED:
            return unpack_longs_to_bits_compiled(packed, n, bits_per_value)
        return unpack_longs_to_bits_cuda(packed, n, bits_per_value)
    else:
        from .dealer_ot_packed import unpack_longs_to_bits
        return unpack_longs_to_bits(packed, n, bits_per_value)


def pack_2d_to_longs_optimized(data: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """text 2D text"""
    return pack_bits_to_longs_optimized(data.flatten(), bits_per_value)


def unpack_longs_to_2d_optimized(packed: torch.Tensor, batch: int, N: int, bits_per_value: int) -> torch.Tensor:
    """text 2D text"""
    total_values = batch * N
    flat = unpack_longs_to_bits_optimized(packed, total_values, bits_per_value)
    return flat.view(batch, N)


# cleanuptext(texttesttext)
def clear_shift_cache():
    """cleanup shift text"""
    global _shift_cache
    _shift_cache.clear()
