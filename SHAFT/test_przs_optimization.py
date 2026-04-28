#!/usr/bin/env python3
"""
test PRZS textoptimizationtext Millionaire textgenerate

comparison:
1. text:text (seed = 42 + ...)
2. text:CrypTen generators["next"] text

textcommunication,text:
- textrandomtext(crypten.init text)
- text CrypTen text PRZS text
- text(text)
"""

import torch
import time
import crypten


def benchmark_material_generation():
    """texttesttextgeneratetext"""
    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

    # createtextprotocol
    ot_protocol = DealerOTProtocolPacked(
        material=None,
        dynamic=True,
        bitwidth=64,
        radix_base=4
    )

    batch_sizes = [100, 1000, 10000, 100000]
    N = 16  # 2^radix_base
    msg_bits = 2

    print("=" * 60)
    print("Millionaire OT textgeneratetexttest (PRZS text)")
    print("=" * 60)
    print(f"text CrypTen generators['next'] text")
    print(f"N = {N}, msg_bits = {msg_bits}")
    print("-" * 60)

    for batch_size in batch_sizes:
        # OT textgenerate
        ot_protocol.reset_indices()

        t0 = time.time()
        for _ in range(10):  # text 10 text
            ot_material = ot_protocol._generate_ot_material_dynamic(batch_size, N, msg_bits)
        t1 = time.time()
        ot_time = (t1 - t0) / 10 * 1000  # ms

        # AND Triple textgenerate
        t2 = time.time()
        for _ in range(10):
            triple_material = ot_protocol._generate_triple_material_dynamic(batch_size)
        t3 = time.time()
        triple_time = (t3 - t2) / 10 * 1000  # ms

        print(f"batch_size={batch_size:>6}: OT={ot_time:>8.3f}ms, Triple={triple_time:>8.3f}ms")

    print("-" * 60)
    print("text:textgeneratetext,textonlinestagecommunication")
    print("=" * 60)

    crypten.uninit()


def compare_with_beaver():
    """text CrypTen Beaver Triple generatecomparison"""
    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.provider.tfp_provider import TrustedFirstParty

    tfp = TrustedFirstParty()
    ot_protocol = DealerOTProtocolPacked(material=None, dynamic=True, bitwidth=64, radix_base=4)

    batch_size = 10000

    print("\n" + "=" * 60)
    print("Beaver Triple vs Millionaire textgeneratecomparison")
    print("=" * 60)

    # Beaver Triple generate
    t0 = time.time()
    for _ in range(10):
        a, b, c = tfp.generate_additive_triple(
            (batch_size,), (batch_size,), "mul"
        )
    t1 = time.time()
    beaver_time = (t1 - t0) / 10 * 1000

    # Millionaire OT textgenerate
    ot_protocol.reset_indices()
    t2 = time.time()
    for _ in range(10):
        ot_material = ot_protocol._generate_ot_material_dynamic(batch_size, 16, 2)
    t3 = time.time()
    ot_time = (t3 - t2) / 10 * 1000

    # Millionaire AND Triple textgenerate
    t4 = time.time()
    for _ in range(10):
        triple_material = ot_protocol._generate_triple_material_dynamic(batch_size)
    t5 = time.time()
    triple_time = (t5 - t4) / 10 * 1000

    print(f"batch_size = {batch_size}")
    print("-" * 60)
    print(f"CrypTen Beaver Triple (TFP):     {beaver_time:>8.3f} ms")
    print(f"Millionaire OT text (PRZS):      {ot_time:>8.3f} ms")
    print(f"Millionaire AND Triple (PRZS):  {triple_time:>8.3f} ms")
    print("-" * 60)

    # analysis
    print("\nanalysis:")
    print(f"  Beaver Triple generate {batch_size} text {beaver_time:.3f} ms")
    print(f"  Millionaire text(text {batch_size} textcomparison)text {ot_time + triple_time:.3f} ms")
    print(f"  text: {(ot_time + triple_time) / beaver_time:.2f}x")

    crypten.uninit()


if __name__ == "__main__":
    benchmark_material_generation()
    compare_with_beaver()
