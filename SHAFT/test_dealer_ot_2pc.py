#!/usr/bin/env python3

"""
Dealer OT protocoltwo-party(2PC)test

text Python multiprocessing texttwo-partytest.
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party(rank, world_size, dealer_materials, result_queue):
    """runtext party texttest"""
    # text
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_dealer"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot import DealerOTProtocol
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import (
        millionaire_msb,
        millionaire_lt,
        millionaire_gt,
    )

    # text crypten
    crypten.init()

    # text Dealer text
    material = dealer_materials[rank]

    # text Dealer OT protocol
    protocol = DealerOTProtocol(material)
    register_ot_protocol(protocol)

    all_passed = True

    # ========== test 1: MSB ==========
    if rank == 0:
        print(f"\n=== MSB test (Dealer OT, 2PC) ===")

    test_cases_msb = [
        (0, 8, 0),
        (127, 8, 0),
        (128, 8, 1),
        (255, 8, 1),
        (100, 8, 0),
        (200, 8, 1),
    ]

    for plaintext, bitwidth, expected_msb in test_cases_msb:
        # resetprotocoltext
        protocol.reset_indices()

        # createsecret sharing
        if rank == 0:
            share = torch.tensor([plaintext], dtype=torch.long)
        else:
            share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(share, precision=0)

        # compute MSB
        msb_result = millionaire_msb(x, bitwidth=bitwidth, radix_base=4)

        # textresult
        msb_all = comm.get().all_reduce(msb_result.share.clone())
        msb_final = (msb_all % 2).item()

        if rank == 0:
            passed = msb_final == expected_msb
            all_passed &= passed
            print(f"  plaintext={plaintext:3d}, MSBexpected={expected_msb}, got={msb_final} [{'PASS' if passed else 'FAIL'}]")

    # ========== test 2: comparison ==========
    if rank == 0:
        print(f"\n=== comparisontest (Dealer OT, 2PC) ===")

    test_cases_cmp = [
        (10, 20, 1, 0),
        (20, 10, 0, 1),
        (15, 15, 0, 0),
        (0, 100, 1, 0),
        (100, 0, 0, 1),
        (127, 128, 1, 0),
        (200, 100, 0, 1),
    ]

    for x_val, y_val, expected_lt, expected_gt in test_cases_cmp:
        # resetprotocoltext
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

        # compute lt
        lt_result = millionaire_lt(x, y, bitwidth=9, radix_base=4)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        # resettextcompute gt
        protocol.reset_indices()
        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)
        gt_result = millionaire_gt(x, y, bitwidth=9, radix_base=4)
        gt_all = comm.get().all_reduce(gt_result.share.clone())
        gt_final = (gt_all % 2).item()

        if rank == 0:
            passed = lt_final == expected_lt and gt_final == expected_gt
            all_passed &= passed
            print(f"  x={x_val:3d}, y={y_val:3d}: lt={lt_final}(expected{expected_lt}), gt={gt_final}(expected{expected_gt}) [{'PASS' if passed else 'FAIL'}]")

    # returnresult
    result_queue.put((rank, all_passed))


def main():
    print("=" * 60)
    print("Dealer OT protocoltwo-party(2PC)test")
    print("=" * 60)

    # text Dealer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    # testparameters
    bitwidth = 9  # 8bittext
    radix_base = 4
    batch_size = 20  # textcomputetext

    # generate Dealer text
    print("\ngenerate Dealer text...")
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, radix_base, batch_size)
    print(f"  Triples: {p0_material['triples']['a'].numel()}")
    print(f"  OT: {p0_material['ot']['messages'].shape}")

    dealer_materials = [p0_material, p1_material]

    # cleanuptext rendezvous text
    rendezvous_file = "/tmp/crypten_rendezvous_dealer"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    # text
    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_party, args=(rank, world_size, dealer_materials, result_queue))
        processes.append(p)
        p.start()

    # textcomplete
    for p in processes:
        p.join()

    # textresult
    results = {}
    while not result_queue.empty():
        rank, passed = result_queue.get()
        results[rank] = passed

    # outputresult
    print("\n" + "=" * 60)
    print("testtext")
    print("=" * 60)

    all_passed = all(results.values())
    if all_passed:
        print("texttestpassed!")
    else:
        print("texttestfailed:")
        for rank, passed in results.items():
            print(f"  Party {rank}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
