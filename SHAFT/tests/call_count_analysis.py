#!/usr/bin/env python3
"""
textanalysis Millionaire ReLU textcomputetext
"""

import torch
import time
import sys
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, './SHAFT')

N_ELEMENTS = 10000


def analyze_call_counts():
    """analysisfunctiontext"""
    import crypten
    import crypten.communicator as comm
    import crypten.mpc as mpc
    from crypten.config import cfg

    @mpc.run_multiprocess(world_size=2)
    def _worker():
        from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic, reset_millionaire_stats
        from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol

        rank = comm.get().get_rank()

        cfg.functions.relu_method = "millionaire"
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
        ot = get_ot_protocol()

        # text
        original_generate_ot = ot._generate_ot_material_dynamic
        original_generate_triple = ot._generate_triple_material_dynamic

        call_counts = {'ot': 0, 'triple': 0}
        call_sizes = {'ot': [], 'triple': []}
        call_times = {'ot': [], 'triple': []}

        def counted_generate_ot(batch_size, N, msg_bits):
            call_counts['ot'] += 1
            call_sizes['ot'].append((batch_size, N, msg_bits))
            t0 = time.perf_counter()
            result = original_generate_ot(batch_size, N, msg_bits)
            call_times['ot'].append(time.perf_counter() - t0)
            return result

        def counted_generate_triple(batch_size):
            call_counts['triple'] += 1
            call_sizes['triple'].append(batch_size)
            t0 = time.perf_counter()
            result = original_generate_triple(batch_size)
            call_times['triple'].append(time.perf_counter() - t0)
            return result

        ot._generate_ot_material_dynamic = counted_generate_ot
        ot._generate_triple_material_dynamic = counted_generate_triple

        # createtestdata
        x = torch.randn(N_ELEMENTS)
        x_enc = crypten.cryptensor(x)

        # warmup
        reset_millionaire_stats()
        call_counts = {'ot': 0, 'triple': 0}
        call_sizes = {'ot': [], 'triple': []}
        call_times = {'ot': [], 'triple': []}

        # text ReLU
        t0 = time.perf_counter()
        y = x_enc.relu()
        total_time = time.perf_counter() - t0

        if rank == 0:
            print(f"\n{'='*60}")
            print(f"text Millionaire ReLU textanalysis ({N_ELEMENTS} text)")
            print(f"{'='*60}")

            print(f"\ntotal time: {total_time*1000:.3f} ms")

            print(f"\n[OT textgeneratetext]")
            print(f"  text: {call_counts['ot']}")
            if call_sizes['ot']:
                total_ot_time = sum(call_times['ot']) * 1000
                print(f"  total time: {total_ot_time:.3f} ms ({total_ot_time/total_time/10:.1f}%)")
                print(f"  text:")
                for i, (batch_size, N, msg_bits) in enumerate(call_sizes['ot']):
                    print(f"    {i+1}. batch_size={batch_size}, N={N}, msg_bits={msg_bits}, time={call_times['ot'][i]*1000:.3f}ms")

            print(f"\n[Triple textgeneratetext]")
            print(f"  text: {call_counts['triple']}")
            if call_sizes['triple']:
                total_triple_time = sum(call_times['triple']) * 1000
                print(f"  total time: {total_triple_time:.3f} ms ({total_triple_time/total_time/10:.1f}%)")
                print(f"  text:")
                for i, batch_size in enumerate(call_sizes['triple']):
                    print(f"    {i+1}. batch_size={batch_size}, time={call_times['triple'][i]*1000:.3f}ms")

            # computetextrandom generationtext
            total_random = 0
            for batch_size, N, msg_bits in call_sizes['ot']:
                total_random += batch_size * N  # messages text
                total_random += batch_size  # choices text
            for batch_size in call_sizes['triple']:
                total_random += batch_size * 6  # a, b, c textshare

            print(f"\n[textrandom generationtext]")
            print(f"  OT: {sum(b*n for b,n,_ in call_sizes['ot']) / 1e6:.2f}M textrandomtext")
            print(f"  Triple: {sum(call_sizes['triple']) * 6 / 1e6:.2f}M textrandomtext")

    _worker()


def test_material_generation_overhead():
    """texttesttextgeneratetext"""
    print("\n" + "=" * 60)
    print("textgeneratetexttest")
    print("=" * 60)

    # text Millionaire textgenerate
    batch_size = N_ELEMENTS * 16  # 10000 text × 16 digits
    N = 16  # 2^4
    msg_bits = 2

    print(f"\nconfiguration: batch_size={batch_size}, N={N}, msg_bits={msg_bits}")

    # 1. torch.randint with Generator
    print("\n[1. torch.randint with Generator]")
    times = []
    for _ in range(5):
        gen = torch.Generator()
        gen.manual_seed(42)
        t0 = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long, generator=gen)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long, generator=gen)
        selected = messages[torch.arange(batch_size), choices]
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text: {sum(times)/len(times):.3f} ms")

    # 2. torch.randint without Generator
    print("\n[2. torch.randint without Generator]")
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long)
        selected = messages[torch.arange(batch_size), choices]
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text: {sum(times)/len(times):.3f} ms")

    # 3. textgeneratetext (text)
    print("\n[3. textgeneratetext (text)]")
    pre_messages = torch.randint(0, 4, (batch_size * 10, N), dtype=torch.long)
    pre_choices = torch.randint(0, N, (batch_size * 10,), dtype=torch.long)
    pre_selected = pre_messages[torch.arange(batch_size * 10), pre_choices]

    times = []
    for i in range(5):
        start_idx = i * batch_size
        t0 = time.perf_counter()
        messages = pre_messages[start_idx:start_idx + batch_size]
        choices = pre_choices[start_idx:start_idx + batch_size]
        selected = pre_selected[start_idx:start_idx + batch_size]
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text: {sum(times)/len(times):.3f} ms")

    # 4. Triple generate
    print("\n[4. Triple generate (AND text)]")
    # AND text = 4, text triple text
    # text1text: batch_size / 2, text2text: batch_size / 4, ...
    triple_sizes = [batch_size // (2 ** i) for i in range(1, 5)]
    print(f"  text triple text: {triple_sizes}")

    times = []
    for _ in range(5):
        gen = torch.Generator()
        gen.manual_seed(42)
        t0 = time.perf_counter()
        for size in triple_sizes:
            a = torch.randint(0, 2, (size,), dtype=torch.long, generator=gen)
            b = torch.randint(0, 2, (size,), dtype=torch.long, generator=gen)
            c = a & b
            a0 = torch.randint(0, 2, (size,), dtype=torch.long, generator=gen)
            b0 = torch.randint(0, 2, (size,), dtype=torch.long, generator=gen)
            c0 = torch.randint(0, 2, (size,), dtype=torch.long, generator=gen)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text triple text: {sum(triple_sizes)}")
    print(f"  generatetext: {sum(times)/len(times):.3f} ms")

    # 5. analysisbottleneck
    print("\n" + "=" * 60)
    print("bottlenecktext")
    print("=" * 60)
    print("""
text:
1. OT textgenerate (160000 × 16 text): ~16 ms
2. Triple textgenerate (4text AND text): ~1-2 ms
3. textgeneratetext: ~0.001 ms (text0)

text:
  **textgeneratetextbottleneck!**
  text ReLU textgenerate 160000×16 = 2.56M textrandomtext

optimizationtext:
  1. textgeneratetext (amortize generatetext)
  2. textrandom generation (text AES-CTR)
  3. text radix digits (textlargertext radix_base)
""")


if __name__ == "__main__":
    analyze_call_counts()
    test_material_generation_overhead()
