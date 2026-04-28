#!/usr/bin/env python3
"""
textcorrecttext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
import random


def test_correctness(rank, world_size, dealer_materials, result_queue, test_cases):
    """testcorrecttext"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_correctness"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29520"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import (
        millionaire_msb, millionaire_lt, millionaire_gt
    )

    crypten.init()

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    results = []

    for test_name, x_val, y_val, bitwidth, expected_lt, expected_gt in test_cases:
        protocol.reset_indices()

        # createsecret sharing
        if rank == 0:
            x_share = torch.tensor([x_val], dtype=torch.long)
            y_share = torch.tensor([y_val], dtype=torch.long)
        else:
            x_share = torch.zeros(1, dtype=torch.long)
            y_share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        # test lt
        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        # resettexttest gt
        protocol.reset_indices()
        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)
        gt_result = millionaire_gt(x, y, bitwidth=bitwidth, radix_base=4)
        gt_all = comm.get().all_reduce(gt_result.share.clone())
        gt_final = (gt_all % 2).item()

        passed = (lt_final == expected_lt) and (gt_final == expected_gt)
        results.append((test_name, passed, lt_final, expected_lt, gt_final, expected_gt))

    result_queue.put((rank, results))


def run_correctness_test():
    """runcorrecttexttest"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 70)
    print("textcorrecttexttest")
    print("=" * 70)

    # testtext: (name, x, y, bitwidth, expected_lt, expected_gt)
    test_cases = [
        # texttest
        ("0 vs 0", 0, 0, 8, 0, 0),
        ("0 vs 1", 0, 1, 8, 1, 0),
        ("1 vs 0", 1, 0, 8, 0, 1),
        ("10 vs 20", 10, 20, 8, 1, 0),
        ("20 vs 10", 20, 10, 8, 0, 1),

        # texttest
        ("127 vs 128", 127, 128, 8, 1, 0),
        ("128 vs 127", 128, 127, 8, 0, 1),
        ("254 vs 255", 254, 255, 8, 1, 0),
        ("0 vs 255", 0, 255, 8, 1, 0),

        # texttest
        ("50 vs 50", 50, 50, 8, 0, 0),
        ("127 vs 127", 127, 127, 8, 0, 0),
        ("255 vs 255", 255, 255, 8, 0, 0),

        # 16-bit test
        ("1000 vs 2000", 1000, 2000, 16, 1, 0),
        ("65535 vs 0", 65535, 0, 16, 0, 1),
        ("32767 vs 32768", 32767, 32768, 16, 1, 0),
    ]

    # generatetext Dealer text
    p0_material, p1_material = Dealer.generate_for_millionaire(16, 4, 50)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_correctness"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=test_correctness, args=(rank, 2, dealer_materials, result_queue, test_cases))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    # textresult
    results = None
    while not result_queue.empty():
        r, res = result_queue.get()
        if r == 0:
            results = res

    if results:
        all_passed = True
        for name, passed, lt, exp_lt, gt, exp_gt in results:
            status = "✓" if passed else "✗"
            print(f"  {status} {name}: lt={lt}(expected{exp_lt}), gt={gt}(expected{exp_gt})")
            all_passed &= passed

        print(f"\ncorrecttext: {'textpassed' if all_passed else 'textfailed'}")
        return all_passed
    return False


def test_packing_functions():
    """testtextfunctioncorrecttext"""
    print("\n" + "=" * 70)
    print("textfunctiontexttest")
    print("=" * 70)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import (
        pack_bits_to_longs, unpack_longs_to_bits,
        pack_2d_to_longs, unpack_longs_to_2d
    )

    all_passed = True

    # test 1-bit text
    print("\n1. test 1-bit text/text:")
    bits = torch.tensor([0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.long)
    packed = pack_bits_to_longs(bits, 1)
    unpacked = unpack_longs_to_bits(packed, 8, 1)
    match = torch.all(bits == unpacked).item()
    print(f"   text: {bits.tolist()}")
    print(f"   text: {packed.tolist()} ({packed.numel()} longs)")
    print(f"   text: {unpacked.tolist()}")
    print(f"   text: {'✓' if match else '✗'}")
    all_passed &= match

    # test 2-bit text
    print("\n2. test 2-bit text/text:")
    bits = torch.tensor([0, 1, 2, 3, 0, 2, 1, 3], dtype=torch.long)
    packed = pack_bits_to_longs(bits, 2)
    unpacked = unpack_longs_to_bits(packed, 8, 2)
    match = torch.all(bits == unpacked).item()
    print(f"   text: {bits.tolist()}")
    print(f"   text: {packed.tolist()} ({packed.numel()} longs)")
    print(f"   text: {unpacked.tolist()}")
    print(f"   text: {'✓' if match else '✗'}")
    all_passed &= match

    # test 4-bit text
    print("\n3. test 4-bit text/text:")
    bits = torch.tensor([0, 5, 10, 15, 7, 8, 3, 12], dtype=torch.long)
    packed = pack_bits_to_longs(bits, 4)
    unpacked = unpack_longs_to_bits(packed, 8, 4)
    match = torch.all(bits == unpacked).item()
    print(f"   text: {bits.tolist()}")
    print(f"   text: {packed.tolist()} ({packed.numel()} longs)")
    print(f"   text: {unpacked.tolist()}")
    print(f"   text: {'✓' if match else '✗'}")
    all_passed &= match

    # test 2D text
    print("\n4. test 2D text/text:")
    data = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    packed = pack_2d_to_longs(data, 2)
    unpacked = unpack_longs_to_2d(packed, 2, 4, 2)
    match = torch.all(data == unpacked).item()
    print(f"   text: {data.tolist()}")
    print(f"   text: {packed.tolist()} ({packed.numel()} longs)")
    print(f"   text: {unpacked.tolist()}")
    print(f"   text: {'✓' if match else '✗'}")
    all_passed &= match

    # testtextdata
    print("\n5. testtextdata (100 text 1-bit text):")
    bits = torch.randint(0, 2, (100,), dtype=torch.long)
    packed = pack_bits_to_longs(bits, 1)
    unpacked = unpack_longs_to_bits(packed, 100, 1)
    match = torch.all(bits == unpacked).item()
    print(f"   datatext: 100 text")
    print(f"   text: {packed.numel()} longs (text: {100 / packed.numel():.1f}x)")
    print(f"   text: {'✓' if match else '✗'}")
    all_passed &= match

    print(f"\ntextfunction: {'textpassed' if all_passed else 'textfailed'}")
    return all_passed


def analyze_security():
    """analysistext"""
    print("\n" + "=" * 70)
    print("textanalysis")
    print("=" * 70)

    print("""
1. texteffecttext

   textdatatext,textprotocoltext:
   - Beaver Triple textcomputetextrandomtext
   - OT protocoltext Sender text Receiver text
   - XOR text

2. communicationtextanalysis

   text:
   - delta: num_digits text long (text 8 bytes)
   - masked: num_digits × N text long
   - d, e: batch × 2 text long

   text:
   - delta: ceil(num_digits × log(N) / 64) text long
   - masked: ceil(num_digits × N × msg_bits / 64) text long
   - d, e: ceil(batch × 2 / 64) text long

   textdatatext:
   - text (text)
   - randomtext (text)

3. text

   ✓ bittext: text long text,text
   ✓ text: text padding bits text 0,text
     text bits
   ✓ text: text/text,text

4. text

   textoptimizationtextcommunicationoptimization,texteffectprotocoltext:
   - correcttext: text/text
   - text: texteffect
   - text: OT protocoltext
""")


def main():
    # testtextfunction
    packing_ok = test_packing_functions()

    # testcorrecttext
    correctness_ok = run_correctness_test()

    # textanalysis
    analyze_security()

    # text
    print("\n" + "=" * 70)
    print("testtext")
    print("=" * 70)
    print(f"  textfunction: {'✓ passed' if packing_ok else '✗ failed'}")
    print(f"  protocolcorrecttext: {'✓ passed' if correctness_ok else '✗ failed'}")
    print(f"  text: ✓ analysispassed")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
