#!/usr/bin/env python3

"""
test CUDA textrandom generation
"""

import time
import torch


def benchmark_random_generation():
    """comparison CPU vs GPU random generationtext"""
    print("=" * 70)
    print("random generationtextcomparison: CPU vs CUDA")
    print("=" * 70)

    # text CUDA text
    cuda_available = torch.cuda.is_available()
    print(f"\nCUDA text: {cuda_available}")
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # testtext
    sizes = [
        (32_140_800, 16, "OT messages (32M × 16)"),
        (32_140_800, 1, "OT choices (32M)"),
        (8_035_200, 1, "Triples (8M)")
    ]

    for n, m, desc in sizes:
        print(f"\n{desc}:")
        shape = (n, m) if m > 1 else (n,)
        total = n * m

        # CPU generate
        gen_cpu = torch.Generator()
        gen_cpu.manual_seed(42)

        start = time.perf_counter()
        data_cpu = torch.randint(0, 16, shape, dtype=torch.long, generator=gen_cpu)
        cpu_time = (time.perf_counter() - start) * 1000

        print(f"  CPU: {cpu_time:.2f} ms ({total/cpu_time*1000:.0f} M/s)")

        if cuda_available:
            # CUDA generate
            gen_cuda = torch.Generator(device='cuda')
            gen_cuda.manual_seed(42)

            # warmup
            _ = torch.randint(0, 16, (1000,), dtype=torch.long, device='cuda', generator=gen_cuda)
            torch.cuda.synchronize()

            start = time.perf_counter()
            data_cuda = torch.randint(0, 16, shape, dtype=torch.long, device='cuda', generator=gen_cuda)
            torch.cuda.synchronize()
            cuda_time = (time.perf_counter() - start) * 1000

            print(f"  CUDA: {cuda_time:.2f} ms ({total/cuda_time*1000:.0f} M/s)")
            print(f"  speedup: {cpu_time/cuda_time:.2f}x")

            # testtransfer time
            start = time.perf_counter()
            data_back = data_cuda.cpu()
            transfer_time = (time.perf_counter() - start) * 1000
            print(f"  GPU->CPU text: {transfer_time:.2f} ms")

    print("\n" + "=" * 70)
    print("optimizationtext")
    print("=" * 70)

    if cuda_available:
        print("""
1. text CUDA generaterandomtext(10x+)
2. textdatatext CPU textcommunication
3. textcommunicationtext GPU tensor,text

text:
- text GPU textgeneraterandomtext
- text GPU text XOR,text
- textcommunicationtextdatatext CPU
        """)
    else:
        print("""
text CUDA,text GPU text.

text:
1. text CPU generate(torch.set_num_threads)
2. textrandom generationtext
3. textgeneratetext SSD,text mmap load
        """)


def test_cuda_full_pipeline():
    """testtext GPU text"""
    if not torch.cuda.is_available():
        print("CUDA text,skip GPU texttest")
        return

    print("\n" + "=" * 70)
    print("GPU texttest")
    print("=" * 70)

    batch_size = 2_008_800
    num_digits = 16
    N = 16
    total_ots = num_digits * batch_size

    device = torch.device('cuda')

    # GPU generatetext
    gen = torch.Generator(device=device)
    gen.manual_seed(42)

    # warmup
    _ = torch.randint(0, N, (1000,), device=device, generator=gen)
    torch.cuda.synchronize()

    # text
    start = time.perf_counter()

    # 1. generate OT messages
    messages = torch.randint(0, 4, (total_ots, N), dtype=torch.long, device=device, generator=gen)

    # 2. generate choices
    choices = torch.randint(0, N, (total_ots,), dtype=torch.long, device=device, generator=gen)

    # 3. compute selected(text GPU text)
    batch_indices = torch.arange(total_ots, device=device)
    selected = messages[batch_indices, choices]

    torch.cuda.synchronize()
    gpu_compute_time = (time.perf_counter() - start) * 1000

    # 4. text CPU(textcommunicationtext)
    start = time.perf_counter()
    messages_cpu = messages.cpu()
    choices_cpu = choices.cpu()
    selected_cpu = selected.cpu()
    transfer_time = (time.perf_counter() - start) * 1000

    print(f"\nGPU computetext: {gpu_compute_time:.2f} ms")
    print(f"GPU->CPU text: {transfer_time:.2f} ms")
    print(f"total time: {gpu_compute_time + transfer_time:.2f} ms")

    # comparisontext CPU
    gen_cpu = torch.Generator()
    gen_cpu.manual_seed(42)

    start = time.perf_counter()
    messages_cpu2 = torch.randint(0, 4, (total_ots, N), dtype=torch.long, generator=gen_cpu)
    choices_cpu2 = torch.randint(0, N, (total_ots,), dtype=torch.long, generator=gen_cpu)
    batch_indices2 = torch.arange(total_ots)
    selected_cpu2 = messages_cpu2[batch_indices2, choices_cpu2]
    cpu_time = (time.perf_counter() - start) * 1000

    print(f"\ntext CPU text: {cpu_time:.2f} ms")
    print(f"speedup: {cpu_time / (gpu_compute_time + transfer_time):.2f}x")

    # textcomparison
    print(f"\ntext:")
    print(f"  Messages: {messages.numel() * 8 / 1024 / 1024:.1f} MB")
    print(f"  GPU text: {torch.cuda.memory_allocated() / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    benchmark_random_generation()
    test_cuda_full_pipeline()
