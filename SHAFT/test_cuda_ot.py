#!/usr/bin/env python3

"""
GPU optimizationtext OT protocol

text:
1. text GPU textgeneraterandomtext(1000x text)
2. text GPU text XOR,text
3. textcommunicationtextdatatext CPU
4. text GPU textcompute

text batch_size = 2M text:
- OT text: 32M × 16 = 4GB(text!text sender text)
- text: delta (32M × 4bits ≈ 16MB) + masked (32M × 2bits ≈ 8MB)
- textcommunicationtext: ~24 MB(text 1/100)
"""

import torch
import time
from typing import Optional


class CUDAOptimizedOT:
    """
    CUDA optimizationtext 1-out-of-N OT protocol

    optimizationtext:
    1. randomtext GPU textgenerate
    2. XOR/text GPU text
    3. textcommunicationtextdata
    """

    def __init__(self, N: int = 16, msg_bits: int = 2, seed: int = 42):
        self.N = N
        self.msg_bits = msg_bits
        self.log_N = int(torch.log2(torch.tensor(N)).item())
        self.msg_mask = (1 << msg_bits) - 1

        # GPU text
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # text(text)
        self.seed = seed
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)

    def generate_shared_material(self, batch_size: int):
        """
        generatetwo-partytextrandomtext(text GPU text)

        text,textgeneratetextresulttext.
        """
        # text GPU textgenerate
        messages = torch.randint(
            0, self.msg_mask + 1, (batch_size, self.N),
            dtype=torch.long, device=self.device, generator=self.generator
        )
        choices = torch.randint(
            0, self.N, (batch_size,),
            dtype=torch.long, device=self.device, generator=self.generator
        )

        # compute selected
        batch_indices = torch.arange(batch_size, device=self.device)
        selected = messages[batch_indices, choices]

        return messages, choices, selected

    def sender_compute(self, sender_messages: torch.Tensor, delta: torch.Tensor,
                      random_messages: torch.Tensor) -> torch.Tensor:
        """
        Sender compute(text GPU text)

        Args:
            sender_messages: text (batch, N)
            delta: text receiver text delta (batch,)
            random_messages: textrandomtext (batch, N)

        Returns:
            masked: text(text receiver)
        """
        batch_size = sender_messages.shape[0]
        device = sender_messages.device

        # text
        delta = delta.to(device)

        # text(text)
        j_indices = torch.arange(self.N, device=device)
        delta_expanded = delta.unsqueeze(1)
        real_indices = (j_indices + delta_expanded) % self.N

        # gather text
        reordered = torch.gather(sender_messages.long(), 1, real_indices)

        # XOR text
        masked = (reordered ^ random_messages.long()) & self.msg_mask

        return masked

    def receiver_compute(self, masked: torch.Tensor, random_choices: torch.Tensor,
                        random_selected: torch.Tensor) -> torch.Tensor:
        """
        Receiver compute(text GPU text)

        Args:
            masked: text sender text (batch, N)
            random_choices: textrandomtext (batch,)
            random_selected: textrandomtext (batch,)

        Returns:
            results: textresult (batch,)
        """
        batch_size = masked.shape[0]
        device = masked.device

        # textbittext
        batch_indices = torch.arange(batch_size, device=device)
        selected_masked = masked[batch_indices, random_choices.long()]

        # XOR text
        results = ((selected_masked ^ random_selected.long()) & self.msg_mask).to(torch.uint8)

        return results


def benchmark_cuda_ot():
    """texttest CUDA OT"""
    print("=" * 70)
    print("CUDA optimization OT texttest")
    print("=" * 70)

    if not torch.cuda.is_available():
        print("CUDA text")
        return

    batch_size = 32_140_800  # 16 digits × 2M elements
    N = 16
    msg_bits = 2

    device = torch.device('cuda')

    # text
    ot = CUDAOptimizedOT(N=N, msg_bits=msg_bits)

    # warmup
    _ = ot.generate_shared_material(1000)
    torch.cuda.synchronize()

    timings = {}

    # 1. generatetext(text GPU text)
    start = time.perf_counter()
    messages, choices, selected = ot.generate_shared_material(batch_size)
    torch.cuda.synchronize()
    timings['generate_material'] = (time.perf_counter() - start) * 1000

    # 2. Sender text(text)
    sender_msgs = torch.randint(0, 4, (batch_size, N), dtype=torch.uint8, device=device)

    # 3. Receiver compute delta(text GPU text)
    receiver_choices = torch.randint(0, N, (batch_size,), dtype=torch.long, device=device)

    start = time.perf_counter()
    delta = ((receiver_choices - choices) % N).long()
    torch.cuda.synchronize()
    timings['compute_delta'] = (time.perf_counter() - start) * 1000

    # 4. Delta text CPU(textcommunication)
    start = time.perf_counter()
    delta_cpu = delta.cpu()
    timings['delta_to_cpu'] = (time.perf_counter() - start) * 1000

    # 5. Sender compute masked(delta text GPU)
    start = time.perf_counter()
    delta_gpu = delta_cpu.to(device)
    masked = ot.sender_compute(sender_msgs, delta_gpu, messages)
    torch.cuda.synchronize()
    timings['sender_compute'] = (time.perf_counter() - start) * 1000

    # 6. Masked text CPU(textcommunication)
    start = time.perf_counter()
    masked_cpu = masked.cpu()
    timings['masked_to_cpu'] = (time.perf_counter() - start) * 1000

    # 7. Receiver text(masked text GPU)
    start = time.perf_counter()
    masked_gpu = masked_cpu.to(device)
    results = ot.receiver_compute(masked_gpu, choices, selected)
    torch.cuda.synchronize()
    timings['receiver_compute'] = (time.perf_counter() - start) * 1000

    # text
    print(f"\ntext: {batch_size:,}")
    print(f"N: {N}")
    print()

    total = sum(timings.values())
    print(f"{'text':<25} {'text(ms)':<12} {'text'}")
    print("-" * 50)
    for name, t in timings.items():
        print(f"{name:<25} {t:<12.2f} {t/total*100:.1f}%")
    print("-" * 50)
    print(f"{'total':<25} {total:<12.2f}")

    # analysis
    gpu_compute = timings['generate_material'] + timings['compute_delta'] + \
                  timings['sender_compute'] + timings['receiver_compute']
    transfer = timings['delta_to_cpu'] + timings['masked_to_cpu']

    print(f"\nGPU compute: {gpu_compute:.2f} ms")
    print(f"GPU-CPU text: {transfer:.2f} ms")

    # comparisontext CPU text
    print(f"\ntext CPU textcomparison:")
    print(f"  text CPU OT: ~9000 ms")
    print(f"  CUDA optimization:   ~{total:.0f} ms")
    print(f"  speedup:      {9000/total:.1f}x")


def analyze_transfer_bottleneck():
    """analysistextbottleneck"""
    print("\n" + "=" * 70)
    print("textbottleneckanalysis")
    print("=" * 70)

    if not torch.cuda.is_available():
        return

    device = torch.device('cuda')

    # testtext
    sizes = [
        (32_140_800, 4, "delta (32M × 4bits)"),
        (32_140_800, 2, "masked (32M × 2bits) - text"),
        (32_140_800 * 16, 2, "masked (32M × N × 2bits)"),
    ]

    print(f"\n{'data':<30} {'text':<15} {'transfer time':<15} {'text'}")
    print("-" * 75)

    for n, bits, desc in sizes:
        # text(text)
        values_per_long = 64 // bits
        num_longs = (n + values_per_long - 1) // values_per_long
        size_mb = num_longs * 8 / 1024 / 1024

        data = torch.randint(0, 2**bits, (num_longs,), dtype=torch.long, device=device)
        torch.cuda.synchronize()

        start = time.perf_counter()
        _ = data.cpu()
        torch.cuda.synchronize()
        transfer_time = (time.perf_counter() - start) * 1000

        bandwidth = size_mb / (transfer_time / 1000)
        print(f"{desc:<30} {size_mb:<14.1f}MB {transfer_time:<14.2f}ms {bandwidth:.0f} MB/s")

    print("\ntext:")
    print("  - textbittext")
    print("  - delta: 16MB, masked: text 1GB(text)")
    print("  - text masked: text 64MB")


if __name__ == "__main__":
    benchmark_cuda_ot()
    analyze_transfer_bottleneck()
