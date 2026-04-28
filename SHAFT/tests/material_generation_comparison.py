#!/usr/bin/env python3
"""
text ReLU vs Millionaire ReLU textgeneratecomparison

comparisontextgeneratetext
"""

import torch
import time
import sys
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, './SHAFT')

N_ELEMENTS = 10000


def compare_material_generation():
    """comparisontextgeneratetext"""

    # text crypten text generators
    import crypten
    crypten.init()

    print("=" * 80)
    print("text ReLU vs Millionaire ReLU textgeneratetextcomparison")
    print("=" * 80)
    print(f"\ntesttext: {N_ELEMENTS} text")

    # ============ text ReLU textanalysis ============
    print("\n" + "=" * 60)
    print("1. text ReLU text")
    print("=" * 60)

    print("""
text ReLU text: relu(x) = x * x.ge(0)
  = x * (1 - x._ltz())

_ltz() text:
  1. A2B text: _to_ptype(Ptype.binary)
  2. bittext: share >>= 63
  3. B2A text: _to_ptype(Ptype.arithmetic)

textgenerate:
  - BinarySharedTensor.PRZS(): 1text (A2B)
  - B2A_rng(): 1text (B2A)
  - generate_additive_triple(): 1text (text)
""")

    # testtext ReLU textgeneratetext
    # text torch.randint text crypten text
    print("\n[text ReLU textgeneratetexttest]")

    # 1. generaterandom ring element (text PRZS)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        r = torch.randint(-(2**62), 2**62, (N_ELEMENTS,), dtype=torch.long)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  generate ring element ({N_ELEMENTS}): {sum(times)/len(times):.3f} ms")

    # 2. generate 1-bit randomtext (text B2A)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        r = torch.randint(0, 2, (N_ELEMENTS,), dtype=torch.long)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  generate 1-bit randomtext ({N_ELEMENTS}): {sum(times)/len(times):.3f} ms")

    # 3. text triple generate
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        a = torch.randint(-(2**62), 2**62, (N_ELEMENTS,), dtype=torch.long)
        b = torch.randint(-(2**62), 2**62, (N_ELEMENTS,), dtype=torch.long)
        c = a * b
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text triple generate ({N_ELEMENTS}): {sum(times)/len(times):.3f} ms")

    # ============ Millionaire ReLU textanalysis ============
    print("\n" + "=" * 60)
    print("2. Millionaire ReLU text")
    print("=" * 60)

    print(f"""
Millionaire ReLU text: relu(x) = x * (1 - msb(x))

msb(x) text Millionaire protocol:
  1. Radix text: num_digits=16 (bitwidth=63, radix_base=4)
  2. Leaf OT: text digit text 1 text OT
  3. AND text: log2(16) = 4 text

textgenerate:
  - OT text: {N_ELEMENTS} × 16 = {N_ELEMENTS * 16} text OT
    text OT text N=16 text,2-bit text
  - AND triple: {N_ELEMENTS * 16} × 4 text = text {N_ELEMENTS * 16} text triple
  - B2A text: {N_ELEMENTS} text
  - text triple: {N_ELEMENTS} text
""")

    # test Millionaire textgeneratetext
    print("\n[Millionaire ReLU textgeneratetexttest]")

    batch_size = N_ELEMENTS * 16
    N = 16
    msg_bits = 2

    # 1. OT textgenerate (torch.randint with generator)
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
    print(f"  OT textgenerate ({batch_size}×{N}): {sum(times)/len(times):.3f} ms")

    # 2. OT textgenerate (text generator)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long)
        selected = messages[torch.arange(batch_size), choices]
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  OT textgenerate (text generator): {sum(times)/len(times):.3f} ms")

    # 3. AND triple generate (text)
    triple_sizes = [batch_size // (2 ** i) for i in range(1, 5)]
    total_triples = sum(triple_sizes)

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
    print(f"  AND triple generate ({total_triples} triples, 4text): {sum(times)/len(times):.3f} ms")

    # 4. OT textgenerate (batch_set_leaf_ot_messages)
    from crypten.mpc.primitives.millionaire.radix_decompose import batch_set_leaf_ot_messages

    digits = torch.randint(0, N, (batch_size,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        all_messages = batch_set_leaf_ot_messages(digits, N, cmp_masks, eq_masks, greater_than=True)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  OT textgenerate ({batch_size}×{N}): {sum(times)/len(times):.3f} ms")

    # ============ text ============
    print("\n" + "=" * 60)
    print("3. textcomparison")
    print("=" * 60)

    print("""
text ReLU textgenerate:
  - generate_random_ring_element: ~0.3 ms × text ≈ 1-2 ms
  - text **communication** (22 MB datatext)

Millionaire ReLU textgenerate:
  - OT text (160000×16 text): ~16 ms
  - AND triple (150000 text): ~1-2 ms
  - OT text: ~2 ms
  - total: ~20 ms

text:
  ┌─────────────────────────────────────────────────────────────┐
  │ text ReLU:                                                  │
  │   - generatetext tensor (N_ELEMENTS text)                     │
  │   - text generator (text)                          │
  │   - communicationtext,text                              │
  │                                                             │
  │ Millionaire ReLU:                                           │
  │   - generatetext tensor (160000 × 16)                        │
  │   - textcreatetext Generator text seed                       │
  │   - communicationtext,textgeneratetext                              │
  └─────────────────────────────────────────────────────────────┘

optimizationtext:
  1. **textgeneratetext**: text setup stagetextgeneratetext
  2. **text Generator**: text generator textcreate
  3. **text radix digits**: textlargertext radix_base (text 8)
     - radix_base=4: 16 digits, 160000 OT
     - radix_base=8: 8 digits, 80000 OT (text!)
  4. **textwarmup**: textgeneratetext
""")


def test_generator_overhead():
    """test Generator createtext"""
    print("\n" + "=" * 60)
    print("4. Generator createtexttest")
    print("=" * 60)

    batch_size = 10000

    # 1. textcreatetext Generator
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        gen = torch.Generator()
        gen.manual_seed(42)
        data = torch.randint(0, 100, (batch_size,), dtype=torch.long, generator=gen)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  textcreatetext Generator: {sum(times)/len(times):.3f} ms")

    # 2. text Generator
    global_gen = torch.Generator()
    times = []
    for i in range(10):
        global_gen.manual_seed(42 + i)
        t0 = time.perf_counter()
        data = torch.randint(0, 100, (batch_size,), dtype=torch.long, generator=global_gen)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text Generator: {sum(times)/len(times):.3f} ms")

    # 3. text Generator
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        data = torch.randint(0, 100, (batch_size,), dtype=torch.long)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text Generator: {sum(times)/len(times):.3f} ms")


if __name__ == "__main__":
    compare_material_generation()
    test_generator_overhead()
