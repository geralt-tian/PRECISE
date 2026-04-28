#!/usr/bin/env python3

"""
analysis Millionaire ReLU computebottleneck
"""

import torch
import time
import numpy as np


def profile_radix_decompose(batch_size=10000, num_iterations=100):
    """analysis Radix text"""
    bitwidth = 64
    radix_base = 4
    num_digits = bitwidth // radix_base
    
    # textdata
    shares = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        
        # text
        shifts = torch.arange(num_digits, device=shares.device, dtype=torch.long) * radix_base
        shifts_view = shifts.view(-1, *([1] * shares.dim()))
        shares_expanded = shares.unsqueeze(0)
        mask_beta = (1 << radix_base) - 1
        digits = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times)


def profile_ot_message_generation(batch_size=10000, num_iterations=100):
    """analysis OT textgeneratetext"""
    N = 16  # 2^4
    
    digits = torch.randint(0, N, (batch_size,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        
        # text
        indices = torch.arange(N, device=digits.device).unsqueeze(0)
        digits_expanded = digits.unsqueeze(1)
        
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_masks_expanded = cmp_masks.unsqueeze(1)
        cmp_bits = cmp_bits ^ cmp_masks_expanded
        
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_masks_expanded = eq_masks.unsqueeze(1)
        eq_bits = eq_bits ^ eq_masks_expanded
        
        messages = (cmp_bits << 1) | eq_bits
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times)


def profile_bit_operations(batch_size=10000, num_iterations=1000):
    """analysisbittext"""
    x = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    y = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    
    times_xor = []
    times_and = []
    
    for _ in range(num_iterations):
        # XOR
        start = time.perf_counter()
        _ = x ^ y
        end = time.perf_counter()
        times_xor.append((end - start) * 1000)
        
        # AND
        start = time.perf_counter()
        _ = x & y
        end = time.perf_counter()
        times_and.append((end - start) * 1000)
    
    return np.mean(times_xor), np.mean(times_and)


def main():
    print("=" * 80)
    print("Millionaire ReLU computebottleneckanalysis")
    print("=" * 80)
    
    batch_sizes = [1000, 5000, 10000]
    
    print("\n1. Radix text")
    print("-" * 80)
    print(f"{'Batch Size':>12} {'text':>15} {'standard deviation':>15} {'text':>20}")
    print("-" * 80)
    
    for bs in batch_sizes:
        avg, std = profile_radix_decompose(bs)
        throughput = bs / (avg / 1000)
        print(f"{bs:>12} {avg:>14.3f}ms {std:>14.3f}ms {throughput:>15,.0f} elem/s")
    
    print("\n2. OT textgeneratetext")
    print("-" * 80)
    print(f"{'Batch Size':>12} {'text':>15} {'standard deviation':>15} {'text':>20}")
    print("-" * 80)
    
    for bs in batch_sizes:
        avg, std = profile_ot_message_generation(bs)
        throughput = bs / (avg / 1000)
        print(f"{bs:>12} {avg:>14.3f}ms {std:>14.3f}ms {throughput:>15,.0f} elem/s")
    
    print("\n3. textbittext")
    print("-" * 80)
    avg_xor, avg_and = profile_bit_operations(10000)
    print(f"XOR text (10000 elem): {avg_xor:.6f} ms")
    print(f"AND text (10000 elem): {avg_and:.6f} ms")
    
    print("\n" + "=" * 80)
    print("textbottlenecktext")
    print("=" * 80)
    
    # computetext
    radix_time, _ = profile_radix_decompose(10000)
    ot_time, _ = profile_ot_message_generation(10000)
    
    print(f"\ntext batch_size=10000:")
    print(f"- Radix text: {radix_time:.3f} ms")
    print(f"- OT textgenerate: {ot_time:.3f} ms")
    print(f"- textcomputetext(textcommunication): {radix_time + ot_time:.3f} ms")
    
    print("\noptimizationtextanalysis:")
    if radix_time > ot_time:
        print(f"- Radix textbottleneck(text {radix_time/(radix_time+ot_time)*100:.1f}%)")
    else:
        print(f"- OT textgeneratetextbottleneck(text {ot_time/(radix_time+ot_time)*100:.1f}%)")
    
    # text GPU text
    print("\n" + "=" * 80)
    print("text")
    print("=" * 80)
    print(f"CUDA text: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU text: {torch.cuda.get_device_name(0)}")
        print(f"GPU text: {torch.cuda.device_count()}")


if __name__ == "__main__":
    main()
