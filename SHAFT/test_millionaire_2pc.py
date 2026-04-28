#!/usr/bin/env python3

"""
Millionaire protocoltwo-party(2PC)test

text Python multiprocessing texttwo-partytest.
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party(rank, world_size, result_queue):
    """runtext party texttest"""
    # text
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ideal_ot import register_ideal_ot
    from crypten.mpc.primitives.millionaire.millionaire_compare import (
        millionaire_msb,
        millionaire_lt,
        millionaire_gt,
    )

    # text crypten
    crypten.init()

    # text OT
    register_ideal_ot()

    all_passed = True

    # ========== test 1: MSB ==========
    if rank == 0:
        print(f"\n=== MSB test (2PC, world_size={world_size}) ===")

    test_cases_msb = [
        (0, 8, 0),
        (127, 8, 0),
        (128, 8, 1),
        (255, 8, 1),
        (100, 8, 0),
        (200, 8, 1),
    ]

    for plaintext, bitwidth, expected_msb in test_cases_msb:
        # Party 0 generaterandomtext
        if rank == 0:
            share_0 = torch.randint(0, 256, (1,), dtype=torch.long)
        else:
            share_0 = torch.zeros(1, dtype=torch.long)

        # text share_0 text party(textbittextparameters)
        comm.get().broadcast(share_0, 0)

        # computetext(text,text long text)
        # plaintext = share_0 + share_1 (text mod,text 64 bit)
        if rank == 0:
            my_share = share_0.clone()
        else:
            # share_1 = plaintext - share_0(text,textcorrecttext)
            my_share = torch.tensor([plaintext], dtype=torch.long) - share_0

        # createsecret sharingtext
        x = ArithmeticSharedTensor.from_shares(my_share, precision=0)

        # compute MSB
        result = millionaire_msb(x, bitwidth=bitwidth, radix_base=4)

        # textresult
        result_share = result.share.clone()
        all_shares = comm.get().all_reduce(result_share)
        final_result = (all_shares % 2).item()

        if rank == 0:
            status = "PASS" if final_result == expected_msb else "FAIL"
            if final_result != expected_msb:
                all_passed = False
            print(f"  plaintext={plaintext:3d}, MSBexpected={expected_msb}, got={final_result} [{status}]")

    # ========== test 2: comparison ==========
    if rank == 0:
        print(f"\n=== comparisontest (2PC) ===")

    test_cases_cmp = [
        (10, 20, 1, 0),
        (20, 10, 0, 1),
        (15, 15, 0, 0),
        (0, 100, 1, 0),
        (100, 0, 0, 1),
        (127, 128, 1, 0),
        (200, 100, 0, 1),
    ]

    for x_plain, y_plain, exp_lt, exp_gt in test_cases_cmp:
        # x textsecret sharing
        if rank == 0:
            x_share_0 = torch.randint(0, 256, (1,), dtype=torch.long)
        else:
            x_share_0 = torch.zeros(1, dtype=torch.long)
        comm.get().broadcast(x_share_0, 0)

        if rank == 0:
            my_x = x_share_0.clone()
        else:
            # text:text mod
            my_x = torch.tensor([x_plain], dtype=torch.long) - x_share_0

        # y textsecret sharing
        if rank == 0:
            y_share_0 = torch.randint(0, 256, (1,), dtype=torch.long)
        else:
            y_share_0 = torch.zeros(1, dtype=torch.long)
        comm.get().broadcast(y_share_0, 0)

        if rank == 0:
            my_y = y_share_0.clone()
        else:
            # text:text mod
            my_y = torch.tensor([y_plain], dtype=torch.long) - y_share_0

        x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
        y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=8, radix_base=4)
        gt_result = millionaire_gt(x, y, bitwidth=8, radix_base=4)

        lt_all = comm.get().all_reduce(lt_result.share.clone())
        gt_all = comm.get().all_reduce(gt_result.share.clone())
        lt_final = (lt_all % 2).item()
        gt_final = (gt_all % 2).item()

        if rank == 0:
            lt_ok = lt_final == exp_lt
            gt_ok = gt_final == exp_gt
            status = "PASS" if lt_ok and gt_ok else "FAIL"
            if not (lt_ok and gt_ok):
                all_passed = False
            print(f"  x={x_plain:3d}, y={y_plain:3d}: lt={lt_final}(expected{exp_lt}), gt={gt_final}(expected{exp_gt}) [{status}]")

    # ========== test 3: text ==========
    if rank == 0:
        print(f"\n=== textcomparisontest (2PC) ===")

    x_plains = torch.tensor([10, 20, 15, 0, 127, 200], dtype=torch.long)
    y_plains = torch.tensor([20, 10, 15, 100, 128, 100], dtype=torch.long)
    expected_lt = torch.tensor([1, 0, 0, 1, 1, 0], dtype=torch.long)
    expected_gt = torch.tensor([0, 1, 0, 0, 0, 1], dtype=torch.long)
    batch_size = x_plains.shape[0]

    if rank == 0:
        x_share_0 = torch.randint(0, 256, (batch_size,), dtype=torch.long)
        y_share_0 = torch.randint(0, 256, (batch_size,), dtype=torch.long)
    else:
        x_share_0 = torch.zeros(batch_size, dtype=torch.long)
        y_share_0 = torch.zeros(batch_size, dtype=torch.long)

    comm.get().broadcast(x_share_0, 0)
    comm.get().broadcast(y_share_0, 0)

    if rank == 0:
        my_x = x_share_0.clone()
        my_y = y_share_0.clone()
    else:
        # text:text mod
        my_x = x_plains - x_share_0
        my_y = y_plains - y_share_0

    x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
    y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

    lt_result = millionaire_lt(x, y, bitwidth=8, radix_base=4)
    gt_result = millionaire_gt(x, y, bitwidth=8, radix_base=4)

    lt_all = comm.get().all_reduce(lt_result.share.clone())
    gt_all = comm.get().all_reduce(gt_result.share.clone())
    lt_final = lt_all % 2
    gt_final = gt_all % 2

    lt_correct = torch.all(lt_final == expected_lt).item()
    gt_correct = torch.all(gt_final == expected_gt).item()

    if rank == 0:
        print(f"  x plaintext: {x_plains.tolist()}")
        print(f"  y plaintext: {y_plains.tolist()}")
        print(f"  lt result: {lt_final.tolist()} (expected: {expected_lt.tolist()})")
        print(f"  gt result: {gt_final.tolist()} (expected: {expected_gt.tolist()})")
        status = "PASS" if lt_correct and gt_correct else "FAIL"
        if not (lt_correct and gt_correct):
            all_passed = False
        print(f"  text: {status}")

    # ========== test 4: textbittext ==========
    if rank == 0:
        print(f"\n=== textbittexttest (2PC) ===")

    for bitwidth in [4, 8, 12, 16]:
        max_val = (1 << bitwidth) - 1
        mid_val = 1 << (bitwidth - 1)
        x_plain = mid_val - 1
        y_plain = mid_val

        if rank == 0:
            x_share_0 = torch.randint(0, max_val + 1, (1,), dtype=torch.long)
            y_share_0 = torch.randint(0, max_val + 1, (1,), dtype=torch.long)
        else:
            x_share_0 = torch.zeros(1, dtype=torch.long)
            y_share_0 = torch.zeros(1, dtype=torch.long)

        comm.get().broadcast(x_share_0, 0)
        comm.get().broadcast(y_share_0, 0)

        if rank == 0:
            my_x = x_share_0.clone()
            my_y = y_share_0.clone()
        else:
            # text:text mod
            my_x = torch.tensor([x_plain], dtype=torch.long) - x_share_0
            my_y = torch.tensor([y_plain], dtype=torch.long) - y_share_0

        x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
        y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        if rank == 0:
            expected = 1
            status = "PASS" if lt_final == expected else "FAIL"
            if lt_final != expected:
                all_passed = False
            print(f"  bitwidth={bitwidth:2d}: {x_plain} < {y_plain} = {lt_final} [{status}]")

    # returnresult
    if rank == 0:
        result_queue.put(all_passed)

    crypten.uninit()


def main():
    print("=" * 60)
    print("Millionaire protocoltwo-party(2PC)test")
    print("text IdealOTProtocol(text,texttesttext)")
    print("=" * 60)

    # cleanuptext rendezvous text
    rendezvous_file = "/tmp/crypten_rendezvous"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = Queue()

    # createtext
    processes = []
    for rank in range(world_size):
        p = Process(target=run_party, args=(rank, world_size, result_queue))
        p.start()
        processes.append(p)

    # textcomplete
    for p in processes:
        p.join()

    # textresult
    all_passed = result_queue.get()

    print("\n" + "=" * 60)
    print("testtext")
    print("=" * 60)
    print("texttestpassed!" if all_passed else "texttestfailed!")

    return 0 if all_passed else 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
