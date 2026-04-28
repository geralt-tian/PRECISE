#!/usr/bin/env python3
"""
Millionaire ReLU text Tensor textanalysis

analysistextfunctiontext,text Python text tensor text
"""

import torch
import time
import sys
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, './SHAFT')


def analyze_tensor_friendliness():
    """analysistext tensor text"""

    print("=" * 80)
    print("Millionaire ReLU Tensor textanalysis")
    print("=" * 80)

    # ============ 1. analysis radix_decompose.py ============
    print("\n" + "=" * 60)
    print("1. radix_decompose.py analysis")
    print("=" * 60)

    print("""
[extract_radix_digits] ✅ Tensor text
  - textbittext
  - text Python text

[set_leaf_ot_messages] ❌ text Tensor text (text)
  - text Python for text: for i in range(N)
  - text digit text

[batch_set_leaf_ot_messages] ✅ Tensor text
  - textcomparison: digits_expanded > indices
  - textgeneratetext
""")

    # ============ 2. analysis dealer_ot_packed.py ============
    print("\n" + "=" * 60)
    print("2. dealer_ot_packed.py analysis")
    print("=" * 60)

    print("""
[pack_bits_to_longs] ✅ Tensor text
  - text reshape text sum text

[unpack_longs_to_bits] ✅ Tensor text
  - textbittext

[_generate_ot_material_dynamic] ⚠️ text
  - torch.randint text Generator,text
  - textgeneratetext

[_generate_triple_material_dynamic] ⚠️ text
  - text,textgeneratetext
  - text torch.randint text

[batch_one_out_of_n_ot] ✅ text Tensor text
  - text torch.gather text
  - text XOR text
""")

    # ============ 3. analysis and_tree.py ============
    print("\n" + "=" * 60)
    print("3. and_tree.py analysis")
    print("=" * 60)

    print("""
[and_tree_reduction] ⚠️ text Tensor text
  - while text: text (text)
  - text
  - text: text ot.batch_bit_and() textcommunication
""")

    # ============ 4. analysis millionaire_compare.py ============
    print("\n" + "=" * 60)
    print("4. millionaire_compare.py analysis")
    print("=" * 60)

    print("""
[millionaire_msb] ⚠️ text Tensor text
  - textcomputetext
  - text: textcommunicationtextfunction
""")

    # ============ 5. texttest: textgenerate vs textgenerate ============
    print("\n" + "=" * 60)
    print("5. texttest: textgenerate vs text")
    print("=" * 60)

    N_ELEMENTS = 10000
    N = 16  # radix base = 4, so N = 2^4 = 16
    num_digits = 16
    batch_size = N_ELEMENTS * num_digits

    # test 1: torch.randint text
    print("\n[torch.randint text]")
    times = []
    for _ in range(5):
        gen = torch.Generator()
        gen.manual_seed(42)
        t0 = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long, generator=gen)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long, generator=gen)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  generate {batch_size}x{N} randomtext: {sum(times)/len(times):.3f} ms")

    # test 2: text Generator text randint
    print("\n[torch.randint text Generator]")
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long)
        choices = torch.randint(0, N, (batch_size,), dtype=torch.long)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  generate {batch_size}x{N} randomtext: {sum(times)/len(times):.3f} ms")

    # test 3: OT textgenerate (batch_set_leaf_ot_messages)
    print("\n[batch_set_leaf_ot_messages text]")
    from crypten.mpc.primitives.millionaire.radix_decompose import batch_set_leaf_ot_messages

    digits = torch.randint(0, N, (batch_size,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        messages = batch_set_leaf_ot_messages(digits, N, cmp_masks, eq_masks, greater_than=True)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  generate {batch_size} text OT text: {sum(times)/len(times):.3f} ms")

    # test 4: bittext/text
    print("\n[bittext/text]")
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits

    data = torch.randint(0, 4, (batch_size,), dtype=torch.long)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        packed = pack_bits_to_longs(data, 2)
        unpacked = unpack_longs_to_bits(packed, batch_size, 2)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  text/text {batch_size} text 2-bit text: {sum(times)/len(times):.3f} ms")

    # test 5: torch.gather text
    print("\n[torch.gather text]")
    messages = torch.randint(0, 4, (batch_size, N), dtype=torch.long)
    indices = torch.randint(0, N, (batch_size, N), dtype=torch.long)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        result = torch.gather(messages, 1, indices)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    print(f"  gather {batch_size}x{N}: {sum(times)/len(times):.3f} ms")

    # ============ 6. textbottleneck ============
    print("\n" + "=" * 60)
    print("6. textbottleneckanalysis")
    print("=" * 60)

    print("""
texttest,textbottlenecktext:

1. **textgenerate** (text ReLU textgenerate)
   - torch.randint with Generator text
   - textgenerate batch_size × N textrandomtext

2. **OT textgenerate** (batch_set_leaf_ot_messages)
   - textcreate (batch_size, N) text
   - text 10000 text × 16 digits = 160000 text
   - text 16 text = 2.56M textcomparisontext

3. **textcommunication vs textcommunication**
   - AND textcommunicationtext
   - textcommunication

optimizationtext:
1. textgeneratetext,textgenerate
2. text radix_base (text 8),text digits text
3. text AND textcommunication
4. textrandom generation (text Generator)
""")


def benchmark_optimizations():
    """testoptimizationtext"""
    print("\n" + "=" * 80)
    print("optimizationtexttest")
    print("=" * 80)

    N_ELEMENTS = 10000

    # testtext radix_base texteffect
    print("\n[text radix_base text digit text]")
    for radix_base in [2, 4, 6, 8]:
        bitwidth = 63
        num_digits = (bitwidth + radix_base - 1) // radix_base
        N = 2 ** radix_base
        print(f"  radix_base={radix_base}: num_digits={num_digits}, N={N}, AND text={num_digits.bit_length()}")

    # testtext radix_base text OT textgenerate
    print("\n[radix_base=8 text OT textgenerate]")
    from crypten.mpc.primitives.millionaire.radix_decompose import batch_set_leaf_ot_messages

    radix_base = 8
    N = 2 ** radix_base  # 256
    num_digits = 8  # 63 / 8 ≈ 8
    batch_size = N_ELEMENTS * num_digits

    digits = torch.randint(0, N, (batch_size,), dtype=torch.long)
    cmp_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    eq_masks = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        messages = batch_set_leaf_ot_messages(digits, N, cmp_masks, eq_masks, greater_than=True)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    print(f"  batch_size={batch_size}, N={N}")
    print(f"  OT textgeneratetext: {sum(times)/len(times):.3f} ms")
    print(f"  text: {batch_size * N * 1 / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    analyze_tensor_friendliness()
    benchmark_optimizations()
