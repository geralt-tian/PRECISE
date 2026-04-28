#!/usr/bin/env python3

"""
test CUDA pack/unpack optimization

comparison CPU text GPU text pack/unpack text
"""

import torch
import time


def test_cuda_pack():
    """test CUDA pack/unpack optimization"""
    print("=" * 70)
    print("CUDA Pack/Unpack optimizationtest")
    print("=" * 70)

    if not torch.cuda.is_available():
        print("CUDA text,skiptest")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # textmodule
    import sys
    sys.path.insert(0, './SHAFT')

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import (
        pack_bits_to_longs, unpack_longs_to_bits
    )
    from crypten.mpc.primitives.millionaire.cuda_pack import (
        pack_bits_to_longs_cuda, unpack_longs_to_bits_cuda,
        clear_shift_cache
    )

    # testparameters
    batch_sizes = [100_000, 500_000, 1_000_000, 2_000_000]
    bits_per_value = 4  # text log_N = 4

    print(f"\n{'text':<15} {'CPU pack':<12} {'CUDA pack':<12} {'speedup':<10} "
          f"{'CPU unpack':<12} {'CUDA unpack':<12} {'speedup'}")
    print("-" * 95)

    for batch_size in batch_sizes:
        # textdata
        cpu_data = torch.randint(0, 16, (batch_size,), dtype=torch.long)
        gpu_data = cpu_data.cuda()

        # warmup
        _ = pack_bits_to_longs(cpu_data[:1000], bits_per_value)
        _ = pack_bits_to_longs_cuda(gpu_data[:1000], bits_per_value)
        torch.cuda.synchronize()
        clear_shift_cache()

        # CPU pack
        start = time.perf_counter()
        packed_cpu = pack_bits_to_longs(cpu_data, bits_per_value)
        cpu_pack_time = (time.perf_counter() - start) * 1000

        # CUDA pack
        torch.cuda.synchronize()
        start = time.perf_counter()
        packed_cuda = pack_bits_to_longs_cuda(gpu_data, bits_per_value)
        torch.cuda.synchronize()
        cuda_pack_time = (time.perf_counter() - start) * 1000

        pack_speedup = cpu_pack_time / cuda_pack_time if cuda_pack_time > 0 else 0

        # CPU unpack
        start = time.perf_counter()
        unpacked_cpu = unpack_longs_to_bits(packed_cpu, batch_size, bits_per_value)
        cpu_unpack_time = (time.perf_counter() - start) * 1000

        # CUDA unpack (text GPU text)
        packed_cuda_for_unpack = packed_cpu.cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        unpacked_cuda = unpack_longs_to_bits_cuda(packed_cuda_for_unpack, batch_size, bits_per_value)
        torch.cuda.synchronize()
        cuda_unpack_time = (time.perf_counter() - start) * 1000

        unpack_speedup = cpu_unpack_time / cuda_unpack_time if cuda_unpack_time > 0 else 0

        # verifycorrecttext
        packed_correct = torch.equal(packed_cpu, packed_cuda.cpu())
        unpacked_correct = torch.equal(cpu_data, unpacked_cuda.cpu())

        status = "✓" if (packed_correct and unpacked_correct) else "✗"

        print(f"{batch_size:>12,}  {cpu_pack_time:>10.2f}ms {cuda_pack_time:>10.2f}ms "
              f"{pack_speedup:>8.1f}x {cpu_unpack_time:>10.2f}ms {cuda_unpack_time:>10.2f}ms "
              f"{unpack_speedup:>8.1f}x {status}")

    print("\n" + "=" * 70)
    print("text OT text pack/unpack")
    print("=" * 70)

    # text:2M text × 16 digits
    batch_size = 2_008_800 * 16  # ~32M
    N = 16
    msg_bits = 2

    print(f"\ntext: {batch_size:,}")

    # text 2D data (batch, N)
    data_2d = torch.randint(0, 4, (batch_size, N), dtype=torch.long)
    data_2d_gpu = data_2d.cuda()

    # CPU text(text)
    start = time.perf_counter()
    flat_cpu = data_2d.flatten()
    packed_cpu = pack_bits_to_longs(flat_cpu, msg_bits)
    cpu_total = (time.perf_counter() - start) * 1000

    # CUDA text(text)
    torch.cuda.synchronize()
    start = time.perf_counter()
    flat_gpu = data_2d_gpu.flatten()
    packed_cuda = pack_bits_to_longs_cuda(flat_gpu, msg_bits)
    torch.cuda.synchronize()
    packed_to_cpu = packed_cuda.cpu()  # text CPU textcommunication
    cuda_total = (time.perf_counter() - start) * 1000

    print(f"\n2D pack comparison:")
    print(f"  CPU text:  {cpu_total:.2f} ms")
    print(f"  CUDA text: {cuda_total:.2f} ms")
    print(f"  speedup:    {cpu_total/cuda_total:.1f}x")

    # verify
    correct = torch.equal(packed_cpu, packed_to_cpu)
    print(f"  correcttext:    {'✓' if correct else '✗'}")


def test_with_transfer():
    """testincludes GPU-CPU text"""
    print("\n" + "=" * 70)
    print("includes GPU-CPU texttest")
    print("=" * 70)

    if not torch.cuda.is_available():
        return

    import sys
    sys.path.insert(0, './SHAFT')

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import (
        pack_bits_to_longs, unpack_longs_to_bits
    )
    from crypten.mpc.primitives.millionaire.cuda_pack import (
        pack_bits_to_longs_cuda, unpack_longs_to_bits_cuda
    )

    batch_size = 2_000_000
    bits_per_value = 4

    # datatext GPU text
    gpu_data = torch.randint(0, 16, (batch_size,), dtype=torch.long, device='cuda')

    # text:text CPU,text pack
    torch.cuda.synchronize()
    start = time.perf_counter()
    cpu_data = gpu_data.cpu()
    packed_old = pack_bits_to_longs(cpu_data, bits_per_value)
    old_time = (time.perf_counter() - start) * 1000

    # text:text GPU text pack,text CPU
    torch.cuda.synchronize()
    start = time.perf_counter()
    packed_gpu = pack_bits_to_longs_cuda(gpu_data, bits_per_value)
    torch.cuda.synchronize()
    packed_new = packed_gpu.cpu()
    new_time = (time.perf_counter() - start) * 1000

    print(f"\ntext (batch={batch_size:,}):")
    print(f"  text (GPU→CPU→pack):       {old_time:.2f} ms")
    print(f"  text (GPU pack→CPU):       {new_time:.2f} ms")
    print(f"  speedup:                      {old_time/new_time:.1f}x")
    print(f"  correcttext:                      {'✓' if torch.equal(packed_old, packed_new) else '✗'}")

    # text
    packed_cpu = packed_new  # textdata

    # text:text CPU text,text GPU
    start = time.perf_counter()
    unpacked_old = unpack_longs_to_bits(packed_cpu, batch_size, bits_per_value)
    unpacked_old_gpu = unpacked_old.cuda()
    torch.cuda.synchronize()
    old_unpack_time = (time.perf_counter() - start) * 1000

    # text:text GPU,text GPU text
    torch.cuda.synchronize()
    start = time.perf_counter()
    packed_gpu_recv = packed_cpu.cuda()
    unpacked_new_gpu = unpack_longs_to_bits_cuda(packed_gpu_recv, batch_size, bits_per_value)
    torch.cuda.synchronize()
    new_unpack_time = (time.perf_counter() - start) * 1000

    print(f"\ntext (batch={batch_size:,}):")
    print(f"  text (CPU unpack→GPU):     {old_unpack_time:.2f} ms")
    print(f"  text (GPU→GPU unpack):     {new_unpack_time:.2f} ms")
    print(f"  speedup:                      {old_unpack_time/new_unpack_time:.1f}x")
    print(f"  correcttext:                      {'✓' if torch.equal(unpacked_old_gpu, unpacked_new_gpu) else '✗'}")

    # text
    old_total = old_time + old_unpack_time
    new_total = new_time + new_unpack_time
    print(f"\ntotal:")
    print(f"  text: {old_total:.2f} ms")
    print(f"  text: {new_total:.2f} ms")
    print(f"  text: {old_total/new_total:.1f}x")
    print(f"  text:   {old_total - new_total:.2f} ms")


if __name__ == "__main__":
    test_cuda_pack()
    test_with_transfer()
