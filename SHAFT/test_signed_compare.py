#!/usr/bin/env python3
"""
testtextcomparison
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def test_compare(rank, world_size, dealer_materials, result_queue, test_cases):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_signed_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29522"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

    crypten.init()

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    results = []

    for x_val, y_val, bitwidth, unsigned, expected in test_cases:
        protocol.reset_indices()

        if rank == 0:
            x_share = torch.tensor([x_val], dtype=torch.long)
            y_share = torch.tensor([y_val], dtype=torch.long)
        else:
            x_share = torch.zeros(1, dtype=torch.long)
            y_share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=unsigned)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        results.append((x_val, y_val, bitwidth, unsigned, expected, lt_final))

    result_queue.put((rank, results))


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 70)
    print("text vs textcomparisontest")
    print("=" * 70)

    # generatetext
    p0_material, p1_material = Dealer.generate_for_millionaire(16, 4, 20)
    dealer_materials = [p0_material, p1_material]

    # testtext: (x, y, bitwidth, unsigned, expected_lt)
    test_cases = [
        # text 8 bittest
        (0, 255, 8, True, 1),      # 0 < 255 (text) = True
        (255, 0, 8, True, 0),      # 255 < 0 (text) = False
        (127, 128, 8, True, 1),    # 127 < 128 (text) = True
        (128, 127, 8, True, 0),    # 128 < 127 (text) = False

        # text 8 bittest (text -128 text 127)
        # 255 text -1
        # 128 text -128
        (0, 255, 8, False, 0),     # 0 < -1 (text) = False
        (255, 0, 8, False, 1),     # -1 < 0 (text) = True
        (127, 128, 8, False, 0),   # 127 < -128 (text) = False
        (128, 127, 8, False, 1),   # -128 < 127 (text) = True

        # texttest
        (1, 255, 8, False, 0),     # 1 < -1 (text) = False
        (255, 1, 8, False, 1),     # -1 < 1 (text) = True
        (200, 100, 8, False, 1),   # -56 < 100 (text) = True
        (100, 200, 8, False, 0),   # 100 < -56 (text) = False
    ]

    rendezvous = "/tmp/crypten_signed_test"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    processes = []
    for rank in range(2):
        p = Process(target=test_compare, args=(rank, 2, dealer_materials, result_queue, test_cases))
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
        print("\ntextcomparisontest:")
        print("-" * 70)
        unsigned_pass = 0
        unsigned_total = 0
        for x, y, bw, unsigned, expected, actual in results:
            if unsigned:
                unsigned_total += 1
                status = "✓" if actual == expected else "✗"
                if actual == expected:
                    unsigned_pass += 1
                print(f"  {status} {x} < {y} (text {bw}bit): result={actual}, expected={expected}")

        print(f"\ntextcomparisontest:")
        print("-" * 70)
        signed_pass = 0
        signed_total = 0
        for x, y, bw, unsigned, expected, actual in results:
            if not unsigned:
                signed_total += 1
                # text
                x_signed = x if x < 128 else x - 256
                y_signed = y if y < 128 else y - 256
                status = "✓" if actual == expected else "✗"
                if actual == expected:
                    signed_pass += 1
                print(f"  {status} {x}({x_signed}) < {y}({y_signed}) (text {bw}bit): result={actual}, expected={expected}")

        print("\n" + "=" * 70)
        print(f"textcomparison: {unsigned_pass}/{unsigned_total} passed")
        print(f"textcomparison: {signed_pass}/{signed_total} passed")
        print("=" * 70)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
