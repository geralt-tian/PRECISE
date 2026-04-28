#!/usr/bin/env python3

"""
testofflinetext + textoptimizationtext
"""

import os
import sys
import time
import torch

# text
sys.path.insert(0, './SHAFT')

def test_pack_unpack_speed():
    """testtext/text"""
    print("=" * 70)
    print("1. bittext/texttest")
    print("=" * 70)

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits
    from crypten.mpc.primitives.millionaire.fast_pack import (
        pack_bits_fast, unpack_bits_fast,
        pack_bits_torch_fast, unpack_bits_torch_fast,
        FastPacker
    )

    # text
    n = 32_140_800  # 16 digits × 2,008,800
    bits_per_value = 2

    data = torch.randint(0, 4, (n,), dtype=torch.long)
    print(f"\ndatatext: {n:,} text")

    results = {}

    # text PyTorch
    start = time.perf_counter()
    packed = pack_bits_to_longs(data, bits_per_value)
    _ = unpack_longs_to_bits(packed, n, bits_per_value)
    results['text PyTorch'] = (time.perf_counter() - start) * 1000

    # NumPy optimization
    start = time.perf_counter()
    packed = pack_bits_fast(data, bits_per_value)
    _ = unpack_bits_fast(packed, n, bits_per_value)
    results['NumPy optimization'] = (time.perf_counter() - start) * 1000

    # Fast PyTorch
    start = time.perf_counter()
    packed = pack_bits_torch_fast(data, bits_per_value)
    _ = unpack_bits_torch_fast(packed, n, bits_per_value)
    results['Fast PyTorch'] = (time.perf_counter() - start) * 1000

    # FastPacker(text)
    packer = FastPacker(bits_per_value)
    start = time.perf_counter()
    packed = packer.pack(data)
    _ = packer.unpack(packed, n)
    results['FastPacker'] = (time.perf_counter() - start) * 1000

    print(f"\n{'text':<20} {'text(ms)':<12} {'speedup'}")
    print("-" * 45)
    baseline = results['text PyTorch']
    for method, t in results.items():
        speedup = baseline / t
        print(f"{method:<20} {t:<12.2f} {speedup:.2f}x")

    return results


def test_offline_material_generation():
    """testofflinetextgenerate"""
    print("\n" + "=" * 70)
    print("2. offlinetextgeneratetest")
    print("=" * 70)

    from crypten.mpc.primitives.millionaire.offline_material import (
        OfflineMaterialGenerator, generate_offline_material
    )

    batch_size = 10044 * 200  # 2,008,800

    print(f"\ntext: {batch_size:,}")

    start = time.perf_counter()
    p0_path, p1_path = generate_offline_material(batch_size)
    total_time = time.perf_counter() - start

    print(f"\ntextgeneratetext: {total_time:.2f}s")

    return p0_path, p1_path


def test_offline_material_loading():
    """testofflinetextloadtext"""
    print("\n" + "=" * 70)
    print("3. offlinetextloadtest")
    print("=" * 70)

    batch_size = 10044 * 200

    p0_path = f"/tmp/mpc_material/material_p0_{batch_size}.pt"
    p1_path = f"/tmp/mpc_material/material_p1_{batch_size}.pt"

    if not os.path.exists(p0_path):
        print("text,textrungeneratetest")
        return

    # testloadtext
    start = time.perf_counter()
    p0_material = torch.load(p0_path)
    p0_load_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    p1_material = torch.load(p1_path)
    p1_load_time = (time.perf_counter() - start) * 1000

    print(f"\nP0 textload: {p0_load_time:.2f} ms")
    print(f"P1 textload: {p1_load_time:.2f} ms")

    # text
    def get_tensor_size(d, prefix=""):
        total = 0
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                size = v.numel() * v.element_size()
                total += size
                if size > 1024 * 1024:
                    print(f"  {prefix}{k}: {size/1024/1024:.1f} MB")
        return total

    print(f"\nP0 text:")
    p0_size = get_tensor_size(p0_material)
    print(f"  total: {p0_size/1024/1024:.1f} MB")

    print(f"\nP1 text:")
    p1_size = get_tensor_size(p1_material)
    print(f"  total: {p1_size/1024/1024:.1f} MB")


def compare_online_vs_offline():
    """comparisononlinegenerate vs offlineload"""
    print("\n" + "=" * 70)
    print("4. onlinegenerate vs offlineloadcomparison")
    print("=" * 70)

    batch_size = 10044 * 200
    num_digits = 16
    N = 16
    total_ots = num_digits * batch_size

    # onlinegeneratetext(text)
    gen = torch.Generator()
    gen.manual_seed(42)

    start = time.perf_counter()
    messages = torch.randint(0, 4, (total_ots, N), dtype=torch.long, generator=gen)
    choices = torch.randint(0, N, (total_ots,), dtype=torch.long, generator=gen)
    online_time = (time.perf_counter() - start) * 1000

    # offlineloadtext
    p0_path = f"/tmp/mpc_material/material_p0_{batch_size}.pt"
    if os.path.exists(p0_path):
        start = time.perf_counter()
        material = torch.load(p0_path)
        offline_time = (time.perf_counter() - start) * 1000
    else:
        offline_time = float('inf')

    print(f"\nonlinegenerate OT text: {online_time:.2f} ms")
    print(f"offlineload OT text: {offline_time:.2f} ms")

    if offline_time < float('inf'):
        speedup = online_time / offline_time
        savings = online_time - offline_time
        print(f"\nspeedup: {speedup:.2f}x")
        print(f"text: {savings:.2f} ms")


def main():
    # 1. testtext/text
    test_pack_unpack_speed()

    # 2. generateofflinetext
    test_offline_material_generation()

    # 3. testloadtext
    test_offline_material_loading()

    # 4. comparison
    compare_online_vs_offline()

    print("\n" + "=" * 70)
    print("optimizationtext")
    print("=" * 70)
    print("""
    1. bittext/text:Fast PyTorch text ~1.5x
       - text view text reshape
       - textcompute shifts
       - text contiguous text

    2. offlinetextgenerate:
       - random generationtextonlinetextofflinestage
       - onlinetextloadtext(~300ms vs ~3300ms)
       - text 3 secondsonline time

    3. textoptimizationtext:
       - text Millionaire ReLU: ~16 seconds
       - randomtextgeneratetext: ~3.3 seconds
       - textoptimizationtext: ~0.8 seconds
       - optimizationtext: ~12 seconds
    """)


if __name__ == "__main__":
    main()
