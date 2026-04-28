#!/usr/bin/env python3
"""
testtext vs textofflinetextcomparison
"""

import sys
sys.path.insert(0, './SHAFT')

import torch
from crypten.mpc.primitives.millionaire import Dealer


def count_bytes_unpacked(material: dict) -> int:
    """computetext"""
    total = 0
    if 'ot' in material:
        for key, val in material['ot'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'triples' in material:
        for key, val in material['triples'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'b2a' in material:
        for key, val in material['b2a'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'mul' in material:
        for key, val in material['mul'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    return total


def count_bytes_packed(material: dict) -> int:
    """computetext"""
    total = 0
    if 'ot' in material:
        for key, val in material['ot'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'triples' in material:
        for key, val in material['triples'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'b2a' in material:
        for key, val in material['b2a'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    if 'mul' in material:
        for key, val in material['mul'].items():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    return total


def main():
    bitwidth = 64
    radix_base = 4
    batch_size = 100

    print("=" * 60)
    print(f"offlinetextcomparison (batch_size={batch_size})")
    print("=" * 60)

    # generatetext
    p0_unpacked, p1_unpacked = Dealer.generate_for_relu(bitwidth, radix_base, batch_size)
    bytes_p0_unpacked = count_bytes_unpacked(p0_unpacked)
    bytes_p1_unpacked = count_bytes_unpacked(p1_unpacked)
    total_unpacked = bytes_p0_unpacked + bytes_p1_unpacked

    print(f"\ntext:")
    print(f"  P0: {bytes_p0_unpacked / 1024:.2f} KB")
    print(f"  P1: {bytes_p1_unpacked / 1024:.2f} KB")
    print(f"  total: {total_unpacked / 1024:.2f} KB")

    # text
    print(f"\n  text (P0):")
    for cat in ['ot', 'triples', 'b2a', 'mul']:
        if cat in p0_unpacked:
            cat_bytes = sum(v.numel() * v.element_size() for v in p0_unpacked[cat].values() if isinstance(v, torch.Tensor))
            print(f"    {cat}: {cat_bytes / 1024:.2f} KB")

    # generatetext
    p0_packed, p1_packed = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    bytes_p0_packed = count_bytes_packed(p0_packed)
    bytes_p1_packed = count_bytes_packed(p1_packed)
    total_packed = bytes_p0_packed + bytes_p1_packed

    print(f"\ntext:")
    print(f"  P0: {bytes_p0_packed / 1024:.2f} KB")
    print(f"  P1: {bytes_p1_packed / 1024:.2f} KB")
    print(f"  total: {total_packed / 1024:.2f} KB")

    # text
    print(f"\n  text (P0):")
    for cat in ['ot', 'triples', 'b2a', 'mul']:
        if cat in p0_packed:
            cat_bytes = sum(v.numel() * v.element_size() for v in p0_packed[cat].values() if isinstance(v, torch.Tensor))
            print(f"    {cat}: {cat_bytes / 1024:.2f} KB")

    # text
    compression_ratio = total_unpacked / total_packed
    print(f"\ntext: {compression_ratio:.1f}x")
    print(f"text: {(1 - total_packed / total_unpacked) * 100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
