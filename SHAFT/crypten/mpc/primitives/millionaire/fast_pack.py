#!/usr/bin/env python3

"""
textbittext/textmodule

optimizationtext:
1. text NumPy text(text PyTorch text)
2. text
3. text view text reshape text
"""

import torch
import numpy as np
from typing import Tuple


def pack_bits_fast(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """
    textbittext(NumPy optimizationtext)

    Args:
        bits: inputtext,text bits_per_value bit
        bits_per_value: textbittext (1-32)

    Returns:
        text long text
    """
    n = bits.numel()
    values_per_long = 64 // bits_per_value
    num_longs = (n + values_per_long - 1) // values_per_long
    mask = (1 << bits_per_value) - 1

    # text NumPy(text PyTorch text)
    bits_np = bits.cpu().numpy().astype(np.int64) & mask

    # text
    padded_size = num_longs * values_per_long
    if n < padded_size:
        bits_padded = np.zeros(padded_size, dtype=np.int64)
        bits_padded[:n] = bits_np
    else:
        bits_padded = bits_np

    # reshape text (num_longs, values_per_long)
    bits_reshaped = bits_padded.reshape(num_longs, values_per_long)

    # createbittext
    shifts = np.arange(values_per_long, dtype=np.int64) * bits_per_value

    # text:text
    packed = np.sum(bits_reshaped << shifts, axis=1)

    return torch.from_numpy(packed).to(bits.device)


def unpack_bits_fast(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
    """
    textbittext(NumPy optimizationtext)

    Args:
        packed: text long text
        n: text
        bits_per_value: textbittext

    Returns:
        text
    """
    values_per_long = 64 // bits_per_value
    mask = (1 << bits_per_value) - 1

    # text NumPy
    packed_np = packed.cpu().numpy().astype(np.int64)
    num_longs = packed_np.size

    # createbittext
    shifts = np.arange(values_per_long, dtype=np.int64) * bits_per_value

    # text:text
    unpacked_2d = (packed_np[:, np.newaxis] >> shifts) & mask

    # text
    unpacked = unpacked_2d.flatten()[:n]

    return torch.from_numpy(unpacked.astype(np.int64)).to(packed.device)


def pack_2d_fast(data: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """text 2D data"""
    return pack_bits_fast(data.flatten(), bits_per_value)


def unpack_2d_fast(packed: torch.Tensor, rows: int, cols: int, bits_per_value: int) -> torch.Tensor:
    """text 2D"""
    flat = unpack_bits_fast(packed, rows * cols, bits_per_value)
    return flat.reshape(rows, cols)


# ============================================================================
# text PyTorch text(text CPU-GPU text)
# ============================================================================

def pack_bits_torch_fast(bits: torch.Tensor, bits_per_value: int) -> torch.Tensor:
    """
    text PyTorch text

    textcomputetext shifts text contiguous textoptimization
    """
    n = bits.numel()
    values_per_long = 64 // bits_per_value
    num_longs = (n + values_per_long - 1) // values_per_long
    mask = (1 << bits_per_value) - 1

    # textinputtext long text contiguous
    bits_long = (bits.long() & mask).contiguous()

    # text
    padded_size = num_longs * values_per_long
    if n < padded_size:
        bits_padded = torch.zeros(padded_size, dtype=torch.long, device=bits.device)
        bits_padded[:n] = bits_long
    else:
        bits_padded = bits_long

    # reshape(text view text)
    bits_reshaped = bits_padded.view(num_longs, values_per_long)

    # textcomputetext shifts(text)
    shifts = torch.arange(values_per_long, dtype=torch.long, device=bits.device) * bits_per_value

    # text
    packed = (bits_reshaped << shifts).sum(dim=1)

    return packed


def unpack_bits_torch_fast(packed: torch.Tensor, n: int, bits_per_value: int) -> torch.Tensor:
    """
    text PyTorch text
    """
    values_per_long = 64 // bits_per_value
    mask = (1 << bits_per_value) - 1

    # text contiguous
    packed = packed.contiguous()

    # textcompute shifts
    shifts = torch.arange(values_per_long, dtype=torch.long, device=packed.device) * bits_per_value

    # text:text
    unpacked_2d = (packed.unsqueeze(1) >> shifts) & mask

    # text(text view + slice)
    return unpacked_2d.view(-1)[:n]


# ============================================================================
# textoptimization:textcreate shifts
# ============================================================================

class FastPacker:
    """
    text(textcomputetext)

    text:
        packer = FastPacker(bits_per_value, device)
        packed = packer.pack(data)
        unpacked = packer.unpack(packed, n)
    """

    def __init__(self, bits_per_value: int, device: torch.device = None):
        self.bits_per_value = bits_per_value
        self.values_per_long = 64 // bits_per_value
        self.mask = (1 << bits_per_value) - 1
        self.device = device or torch.device('cpu')

        # textcompute shifts(text)
        self._shifts = torch.arange(
            self.values_per_long, dtype=torch.long, device=self.device
        ) * bits_per_value

    def pack(self, bits: torch.Tensor) -> torch.Tensor:
        """text"""
        n = bits.numel()
        num_longs = (n + self.values_per_long - 1) // self.values_per_long
        padded_size = num_longs * self.values_per_long

        # text contiguous
        bits_long = (bits.long() & self.mask).contiguous()

        # text
        if n < padded_size:
            bits_padded = torch.zeros(padded_size, dtype=torch.long, device=self.device)
            bits_padded[:n] = bits_long
        else:
            bits_padded = bits_long

        # view + shift + sum
        bits_reshaped = bits_padded.view(num_longs, self.values_per_long)
        return (bits_reshaped << self._shifts).sum(dim=1)

    def unpack(self, packed: torch.Tensor, n: int) -> torch.Tensor:
        """text"""
        packed = packed.contiguous()
        unpacked_2d = (packed.unsqueeze(1) >> self._shifts) & self.mask
        return unpacked_2d.view(-1)[:n]

    def pack_2d(self, data: torch.Tensor) -> torch.Tensor:
        """text 2D"""
        return self.pack(data.flatten())

    def unpack_2d(self, packed: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """text 2D"""
        return self.unpack(packed, rows * cols).reshape(rows, cols)


# ============================================================================
# texttest
# ============================================================================

def benchmark_pack_unpack():
    """texttesttext/text"""
    import time

    sizes = [100000, 1000000, 10000000, 32000000]
    bits_per_value = 2

    print("=" * 70)
    print("bittext/texttest")
    print("=" * 70)

    for n in sizes:
        data = torch.randint(0, 4, (n,), dtype=torch.long)
        print(f"\ndatatext: {n:,}")

        # text PyTorch text
        from .dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits

        start = time.perf_counter()
        packed_orig = pack_bits_to_longs(data, bits_per_value)
        time_pack_orig = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        unpacked_orig = unpack_longs_to_bits(packed_orig, n, bits_per_value)
        time_unpack_orig = (time.perf_counter() - start) * 1000

        # NumPy optimizationtext
        start = time.perf_counter()
        packed_np = pack_bits_fast(data, bits_per_value)
        time_pack_np = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        unpacked_np = unpack_bits_fast(packed_np, n, bits_per_value)
        time_unpack_np = (time.perf_counter() - start) * 1000

        # text PyTorch text
        start = time.perf_counter()
        packed_fast = pack_bits_torch_fast(data, bits_per_value)
        time_pack_fast = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        unpacked_fast = unpack_bits_torch_fast(packed_fast, n, bits_per_value)
        time_unpack_fast = (time.perf_counter() - start) * 1000

        # FastPacker(text)
        packer = FastPacker(bits_per_value)

        start = time.perf_counter()
        packed_cached = packer.pack(data)
        time_pack_cached = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        unpacked_cached = packer.unpack(packed_cached, n)
        time_unpack_cached = (time.perf_counter() - start) * 1000

        print(f"  {'text':<20} {'Pack(ms)':<12} {'Unpack(ms)':<12} {'speedup'}")
        print(f"  {'-'*56}")
        print(f"  {'text PyTorch':<20} {time_pack_orig:<12.2f} {time_unpack_orig:<12.2f} {1.0:.2f}x")
        print(f"  {'NumPy':<20} {time_pack_np:<12.2f} {time_unpack_np:<12.2f} {(time_pack_orig+time_unpack_orig)/(time_pack_np+time_unpack_np):.2f}x")
        print(f"  {'Fast PyTorch':<20} {time_pack_fast:<12.2f} {time_unpack_fast:<12.2f} {(time_pack_orig+time_unpack_orig)/(time_pack_fast+time_unpack_fast):.2f}x")
        print(f"  {'FastPacker':<20} {time_pack_cached:<12.2f} {time_unpack_cached:<12.2f} {(time_pack_orig+time_unpack_orig)/(time_pack_cached+time_unpack_cached):.2f}x")

        # verifycorrecttext
        assert torch.equal(unpacked_orig[:n], data), "texterror"
        assert torch.equal(unpacked_np[:n], data), "NumPy texterror"
        assert torch.equal(unpacked_fast[:n], data), "Fast PyTorch texterror"
        assert torch.equal(unpacked_cached[:n], data), "FastPacker texterror"

    print("\n✓ textresulttext")


if __name__ == "__main__":
    benchmark_pack_unpack()
