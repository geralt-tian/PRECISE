#!/usr/bin/env python3

"""
textcomputebottleneckanalysis
"""

import torch
import time
import numpy as np


def analyze_millionaire_components(batch_size=2008800):
    """analysis Millionaire text"""
    print(f"\nanalysistext: {batch_size:,} text")
    print("=" * 80)
    
    # 1. Radix text
    shares = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    
    times = []
    for _ in range(10):
        start = time.perf_counter()
        
        bitwidth = 64
        radix_base = 4
        num_digits = 16
        shifts = torch.arange(num_digits) * radix_base
        shifts_view = shifts.view(-1, *([1] * shares.dim()))
        shares_expanded = shares.unsqueeze(0)
        mask_beta = (1 << radix_base) - 1
        digits = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    radix_time = np.mean(times)
    print(f"1. Radix text: {radix_time:.2f} ms")
    
    # 2. OT textgenerate(text digit textgenerate N=16 text)
    N = 16
    num_digits = 16
    total_ot_messages = batch_size * num_digits  # text 16 text digit
    
    # text digit batch text OT textgenerate
    single_batch = batch_size // num_digits  # text 125,550 text digit
    digits = torch.randint(0, N, (single_batch,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    
    times = []
    for _ in range(10):
        start = time.perf_counter()
        
        indices = torch.arange(N, device=digits.device).unsqueeze(0)
        digits_expanded = digits.unsqueeze(1)
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_bits ^= cmp_masks.unsqueeze(1)
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_bits ^= eq_masks.unsqueeze(1)
        messages = (cmp_bits << 1) | eq_bits
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    ot_msg_time_single = np.mean(times)
    ot_msg_time_total = ot_msg_time_single * num_digits  # 16 text digit batch
    print(f"2. OT textgenerate (16 digit batches): {ot_msg_time_total:.2f} ms")
    
    # 3. AND text(text,text log2(16)=4 text)
    # text AND text
    num_ands_per_elem = 30  # text 30 text AND text(text)
    total_ands = batch_size * num_ands_per_elem
    
    # text AND text
    x = torch.randint(0, 2, (10000,), dtype=torch.uint8)
    y = torch.randint(0, 2, (10000,), dtype=torch.uint8)
    
    times = []
    for _ in range(100):
        start = time.perf_counter()
        _ = x & y
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    and_time_per_10k = np.mean(times)
    and_tree_time = (total_ands / 10000) * and_time_per_10k
    print(f"3. AND text: {and_tree_time:.2f} ms")
    
    # 4. XOR text
    xor_count = batch_size * 50  # text
    xor_time = (xor_count / 10000) * and_time_per_10k * 0.9  # XOR text AND
    print(f"4. XOR text: {xor_time:.2f} ms")
    
    # total
    total_compute = radix_time + ot_msg_time_total + and_tree_time + xor_time
    print(f"\ntextcomputetext: {total_compute:.2f} ms")
    
    # texttesttext(textresult)
    actual_time_lan = 18843  # ms for 10044x200
    communication_time = actual_time_lan - total_compute
    
    print(f"texttotal time (LAN): {actual_time_lan:.2f} ms")
    print(f"textcommunication+synchronizetext: {communication_time:.2f} ms ({communication_time/actual_time_lan*100:.1f}%)")
    print(f"textcomputetext: {total_compute/actual_time_lan*100:.1f}%")
    
    # text
    print(f"\ncomputetext:")
    print(f"  - Radix text: {radix_time:.2f} ms ({radix_time/total_compute*100:.1f}%)")
    print(f"  - OT textgenerate: {ot_msg_time_total:.2f} ms ({ot_msg_time_total/total_compute*100:.1f}%)")
    print(f"  - AND text: {and_tree_time:.2f} ms ({and_tree_time/total_compute*100:.1f}%)")
    print(f"  - XOR text: {xor_time:.2f} ms ({xor_time/total_compute*100:.1f}%)")


def test_gpu_potential(batch_size=2008800):
    """test GPU text"""
    print(f"\n\nGPU texttest")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("CUDA text")
        return
    
    # CPU baseline
    shares_cpu = torch.randint(0, 2**31, (batch_size,), dtype=torch.long)
    
    cpu_times = []
    for _ in range(5):
        start = time.perf_counter()
        
        bitwidth = 64
        radix_base = 4
        num_digits = 16
        shifts = torch.arange(num_digits) * radix_base
        shifts_view = shifts.view(-1, *([1] * shares_cpu.dim()))
        shares_expanded = shares_cpu.unsqueeze(0)
        mask_beta = (1 << radix_base) - 1
        digits = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        
        end = time.perf_counter()
        cpu_times.append((end - start) * 1000)
    
    cpu_time = np.mean(cpu_times)
    print(f"CPU Radix text: {cpu_time:.2f} ms")
    
    # GPU test
    shares_gpu = shares_cpu.cuda()
    
    # warmup
    for _ in range(3):
        shifts = torch.arange(num_digits, device='cuda') * radix_base
        shifts_view = shifts.view(-1, *([1] * shares_gpu.dim()))
        shares_expanded = shares_gpu.unsqueeze(0)
        digits_gpu = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        torch.cuda.synchronize()
    
    gpu_times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        shifts = torch.arange(num_digits, device='cuda') * radix_base
        shifts_view = shifts.view(-1, *([1] * shares_gpu.dim()))
        shares_expanded = shares_gpu.unsqueeze(0)
        digits_gpu = ((shares_expanded >> shifts_view) & mask_beta).to(torch.uint8)
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        gpu_times.append((end - start) * 1000)
    
    gpu_time = np.mean(gpu_times)
    print(f"GPU Radix text: {gpu_time:.2f} ms")
    print(f"GPU speedup: {cpu_time/gpu_time:.2f}x")
    
    # OT textgenerate
    N = 16
    single_batch = batch_size // 16
    
    # CPU
    digits_cpu = torch.randint(0, N, (single_batch,), dtype=torch.long)
    cmp_masks_cpu = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    eq_masks_cpu = torch.randint(0, 2, (single_batch,), dtype=torch.uint8)
    
    cpu_times = []
    for _ in range(5):
        start = time.perf_counter()
        
        indices = torch.arange(N).unsqueeze(0)
        digits_expanded = digits_cpu.unsqueeze(1)
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_bits ^= cmp_masks_cpu.unsqueeze(1)
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_bits ^= eq_masks_cpu.unsqueeze(1)
        messages = (cmp_bits << 1) | eq_bits
        
        end = time.perf_counter()
        cpu_times.append((end - start) * 1000)
    
    cpu_ot_time = np.mean(cpu_times)
    print(f"\nCPU OT textgenerate: {cpu_ot_time:.2f} ms")
    
    # GPU
    digits_gpu = digits_cpu.cuda()
    cmp_masks_gpu = cmp_masks_cpu.cuda()
    eq_masks_gpu = eq_masks_cpu.cuda()
    
    # warmup
    for _ in range(3):
        indices = torch.arange(N, device='cuda').unsqueeze(0)
        digits_expanded = digits_gpu.unsqueeze(1)
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_bits ^= cmp_masks_gpu.unsqueeze(1)
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_bits ^= eq_masks_gpu.unsqueeze(1)
        messages = (cmp_bits << 1) | eq_bits
        torch.cuda.synchronize()
    
    gpu_times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        indices = torch.arange(N, device='cuda').unsqueeze(0)
        digits_expanded = digits_gpu.unsqueeze(1)
        cmp_bits = (digits_expanded > indices).to(torch.uint8)
        cmp_bits ^= cmp_masks_gpu.unsqueeze(1)
        eq_bits = (digits_expanded == indices).to(torch.uint8)
        eq_bits ^= eq_masks_gpu.unsqueeze(1)
        messages = (cmp_bits << 1) | eq_bits
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        gpu_times.append((end - start) * 1000)
    
    gpu_ot_time = np.mean(gpu_times)
    print(f"GPU OT textgenerate: {gpu_ot_time:.2f} ms")
    print(f"GPU speedup: {cpu_ot_time/gpu_ot_time:.2f}x")
    
    # text
    print(f"\ntext GPU text:")
    total_cpu = cpu_time * 16 + cpu_ot_time * 16  # 16 digit batches each
    total_gpu = gpu_time * 16 + gpu_ot_time * 16
    print(f"  CPU textcompute: {total_cpu:.2f} ms")
    print(f"  GPU textcompute: {total_gpu:.2f} ms")
    print(f"  GPU speedup: {total_cpu/total_gpu:.2f}x")
    print(f"  text: {total_cpu - total_gpu:.2f} ms")


def main():
    print("=" * 80)
    print("text (200text) computebottleneckanalysis")
    print("=" * 80)
    
    # analysis 10044x200 text
    analyze_millionaire_components(2008800)
    
    # GPU text
    test_gpu_potential(2008800)
    
    print("\n" + "=" * 80)
    print("optimizationtext")
    print("=" * 80)
    print("""
1. GPU text(text)
   - textcomputetext: ~1000-2000 ms
   - text: text
   - LAN text: Millionaire text 18.8s → 17s text

2. WAN texttest(text)
   - textcommunicationtext: -70.9% (630 MB text)
   - text WAN (20mstext) text: Millionaire text

3. textoptimization
   - text 10044x200 text batch text
   - text,text
   
4. text
   - radix_base=4 text,texttest radix_base=8
   - text digit text,text AND text
    """)


if __name__ == "__main__":
    main()
