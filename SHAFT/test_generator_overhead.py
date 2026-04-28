#!/usr/bin/env python3

"""
texttest:text Generator createtext

texttest torch.Generator createtext manual_seed text,
textcommunicationtext MPC protocol.
"""

import time
import torch


def benchmark_generator_creation(num_iterations=1000, batch_size=10000, N=16):
    """testtextcreatetext Generator text"""
    times = []

    for i in range(num_iterations):
        seed = 42 + batch_size + N * 1000 + i

        start = time.perf_counter()
        gen = torch.Generator()
        gen.manual_seed(seed)
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long, generator=gen)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long, generator=gen)
        end = time.perf_counter()

        times.append(end - start)

    return times


def benchmark_generator_reuse(num_iterations=1000, batch_size=10000, N=16):
    """testtext Generator text"""
    # textcreate Generator
    shared_seed = 42
    gen = torch.Generator()
    gen.manual_seed(shared_seed)

    times = []

    for i in range(num_iterations):
        start = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long, generator=gen)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long, generator=gen)
        end = time.perf_counter()

        times.append(end - start)

    return times


def benchmark_pure_generator_creation(num_iterations=10000):
    """text Generator createtext(textincludesrandom generation)"""
    times = []

    for i in range(num_iterations):
        seed = 42 + i

        start = time.perf_counter()
        gen = torch.Generator()
        gen.manual_seed(seed)
        end = time.perf_counter()

        times.append(end - start)

    return times


def main():
    print("=" * 70)
    print("texttest:Generator createtext")
    print("=" * 70)

    # 1. text Generator createtest
    print("\n[1] text Generator createtext manual_seed text(10000 text)")
    times = benchmark_pure_generator_creation(10000)
    avg_time = sum(times) / len(times)
    print(f"    text: {avg_time * 1e6:.2f} textseconds")
    print(f"    total time (10000text): {sum(times) * 1000:.2f} textseconds")

    # 2. text batch size test
    print("\n[2] includesrandom generationtexttest")
    print("\n{:>12} {:>15} {:>15} {:>12}".format(
        "Batch Size", "textcreate Gen", "text Gen", "text"))
    print("-" * 60)

    for batch_size in [100, 1000, 10000, 50000]:
        num_iter = 100

        # textcreatetext Generator
        times_create = benchmark_generator_creation(num_iter, batch_size, 16)
        avg_create = sum(times_create) / len(times_create)

        # text Generator
        times_reuse = benchmark_generator_reuse(num_iter, batch_size, 16)
        avg_reuse = sum(times_reuse) / len(times_reuse)

        saved = (avg_create - avg_reuse) * 1000
        saved_pct = (1 - avg_reuse / avg_create) * 100

        print("{:>12} {:>13.3f}ms {:>13.3f}ms {:>10.3f}ms ({:.1f}%)".format(
            batch_size,
            avg_create * 1000,
            avg_reuse * 1000,
            saved,
            saved_pct
        ))

    # 3. text Millionaire MSB textrandom generation
    print("\n[3] text Millionaire MSB textrandom generation (bitwidth=64, radix_base=4)")
    print("    num_digits = 16, N = 16")

    # text MSB textgenerate:
    # - OT: num_digits * batch_size text (batch_size, N) textrandomtext
    # - AND triples: (2 * num_digits - 2) * batch_size text

    num_digits = 16
    N = 16

    for batch_size in [100, 1000, 10000]:
        num_ot = num_digits * batch_size
        num_triples = (2 * num_digits - 2) * batch_size

        # textcreate
        start = time.perf_counter()
        for _ in range(5):  # 5 text
            # OT text
            seed = 42
            gen = torch.Generator()
            gen.manual_seed(seed)
            messages = torch.randint(0, 4, (num_ot, N), dtype=torch.long, generator=gen)
            choices = torch.randint(0, N, (num_ot,), dtype=torch.long, generator=gen)

            # AND triples
            seed2 = 12345
            gen2 = torch.Generator()
            gen2.manual_seed(seed2)
            a = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            b = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            c = a & b
            a0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            b0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            c0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
        time_create = (time.perf_counter() - start) / 5

        # text
        gen = torch.Generator()
        gen.manual_seed(42)
        gen2 = torch.Generator()
        gen2.manual_seed(12345)

        start = time.perf_counter()
        for _ in range(5):
            messages = torch.randint(0, 4, (num_ot, N), dtype=torch.long, generator=gen)
            choices = torch.randint(0, N, (num_ot,), dtype=torch.long, generator=gen)
            a = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            b = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            c = a & b
            a0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            b0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
            c0 = torch.randint(0, 2, (num_triples,), dtype=torch.long, generator=gen2)
        time_reuse = (time.perf_counter() - start) / 5

        saved = (time_create - time_reuse) * 1000
        saved_pct = (1 - time_reuse / time_create) * 100 if time_create > 0 else 0

        print(f"\n    Batch Size: {batch_size}")
        print(f"      textcreate Gen: {time_create*1000:.3f} ms")
        print(f"      text Gen:     {time_reuse*1000:.3f} ms")
        print(f"      text:         {saved:.3f} ms ({saved_pct:.1f}%)")

    print("\n" + "=" * 70)
    print("testcomplete")
    print("=" * 70)


if __name__ == "__main__":
    main()
