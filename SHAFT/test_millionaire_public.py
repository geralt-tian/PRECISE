#!/usr/bin/env python3
"""
Millionaireprotocoltextplaintexttextcomparisontest

test64bittextplaintexttextcomparison
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party(rank, world_size, result_queue):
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
        millionaire_lt_public,
        millionaire_gt_public,
        millionaire_le_public,
        millionaire_ge_public,
    )

    crypten.init()
    register_ideal_ot()

    all_passed = True
    total_tests = 0
    total_correct = 0

    # ========== 64bittextplaintextcomparisontest ==========
    if rank == 0:
        print("\n=== 64bittextplaintextcomparisontest ===")

    # testtext: (secret_x, public_y)
    # includestext,text,text
    test_cases = [
        # textcomparison
        (10, 20),    # 10 < 20
        (20, 10),    # 20 > 10
        (15, 15),    # 15 == 15

        # textcomparison
        (-10, -20),  # -10 > -20
        (-20, -10),  # -20 < -10
        (-15, -15),  # -15 == -15

        # text
        (-10, 10),   # -10 < 10
        (10, -10),   # 10 > -10
        (0, 10),     # 0 < 10
        (0, -10),    # 0 > -10
        (-1, 0),     # -1 < 0
        (1, 0),      # 1 > 0
        (0, 0),      # 0 == 0

        # text
        (1000000, 2000000),
        (-1000000, -2000000),
        (1000000, -1000000),

        # texttest
        (2**62, 2**62 - 1),      # textcomparison
        (-(2**62), -(2**62) + 1), # textcomparison
        (2**62 - 1, -(2**62)),   # text > text
        (-(2**62), 2**62 - 1),   # text < text
    ]

    secret_vals = torch.tensor([t[0] for t in test_cases], dtype=torch.long)
    public_vals = torch.tensor([t[1] for t in test_cases], dtype=torch.long)
    batch_size = len(test_cases)

    # computeexpectedresult
    expected_lt = (secret_vals < public_vals).long()
    expected_gt = (secret_vals > public_vals).long()
    expected_le = (secret_vals <= public_vals).long()
    expected_ge = (secret_vals >= public_vals).long()

    # createsecret sharing
    if rank == 0:
        x_share_0 = torch.randint(-2**62, 2**62, (batch_size,), dtype=torch.long)
    else:
        x_share_0 = torch.zeros(batch_size, dtype=torch.long)

    comm.get().broadcast(x_share_0, 0)

    if rank == 0:
        my_x = x_share_0.clone()
    else:
        my_x = secret_vals - x_share_0

    x = ArithmeticSharedTensor.from_shares(my_x, precision=0)

    # test x < public_y
    if rank == 0:
        print("\n--- test x < public_y ---")

    lt_result = millionaire_lt_public(x, public_vals, bitwidth=64, radix_base=4, signed=True)
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct_count = torch.sum(lt_final == expected_lt).item()
        total_tests += batch_size
        total_correct += correct_count
        if correct_count == batch_size:
            print(f"  [PASS] x < y: {correct_count}/{batch_size} correct")
        else:
            all_passed = False
            print(f"  [FAIL] x < y: {correct_count}/{batch_size} correct")
            errors = torch.where(lt_final != expected_lt)[0][:5]
            for i in errors:
                print(f"    x={secret_vals[i].item()}, y={public_vals[i].item()}: "
                      f"got {lt_final[i].item()}, expected {expected_lt[i].item()}")

    # test x > public_y
    if rank == 0:
        print("\n--- test x > public_y ---")

    gt_result = millionaire_gt_public(x, public_vals, bitwidth=64, radix_base=4, signed=True)
    gt_all = comm.get().all_reduce(gt_result.share.clone())
    gt_final = gt_all % 2

    if rank == 0:
        correct_count = torch.sum(gt_final == expected_gt).item()
        total_tests += batch_size
        total_correct += correct_count
        if correct_count == batch_size:
            print(f"  [PASS] x > y: {correct_count}/{batch_size} correct")
        else:
            all_passed = False
            print(f"  [FAIL] x > y: {correct_count}/{batch_size} correct")
            errors = torch.where(gt_final != expected_gt)[0][:5]
            for i in errors:
                print(f"    x={secret_vals[i].item()}, y={public_vals[i].item()}: "
                      f"got {gt_final[i].item()}, expected {expected_gt[i].item()}")

    # test x <= public_y
    if rank == 0:
        print("\n--- test x <= public_y ---")

    le_result = millionaire_le_public(x, public_vals, bitwidth=64, radix_base=4, signed=True)
    le_all = comm.get().all_reduce(le_result.share.clone())
    le_final = le_all % 2

    if rank == 0:
        correct_count = torch.sum(le_final == expected_le).item()
        total_tests += batch_size
        total_correct += correct_count
        if correct_count == batch_size:
            print(f"  [PASS] x <= y: {correct_count}/{batch_size} correct")
        else:
            all_passed = False
            print(f"  [FAIL] x <= y: {correct_count}/{batch_size} correct")
            errors = torch.where(le_final != expected_le)[0][:5]
            for i in errors:
                print(f"    x={secret_vals[i].item()}, y={public_vals[i].item()}: "
                      f"got {le_final[i].item()}, expected {expected_le[i].item()}")

    # test x >= public_y
    if rank == 0:
        print("\n--- test x >= public_y ---")

    ge_result = millionaire_ge_public(x, public_vals, bitwidth=64, radix_base=4, signed=True)
    ge_all = comm.get().all_reduce(ge_result.share.clone())
    ge_final = ge_all % 2

    if rank == 0:
        correct_count = torch.sum(ge_final == expected_ge).item()
        total_tests += batch_size
        total_correct += correct_count
        if correct_count == batch_size:
            print(f"  [PASS] x >= y: {correct_count}/{batch_size} correct")
        else:
            all_passed = False
            print(f"  [FAIL] x >= y: {correct_count}/{batch_size} correct")
            errors = torch.where(ge_final != expected_ge)[0][:5]
            for i in errors:
                print(f"    x={secret_vals[i].item()}, y={public_vals[i].item()}: "
                      f"got {ge_final[i].item()}, expected {expected_ge[i].item()}")

    # ========== textrandomtest ==========
    if rank == 0:
        print("\n=== textrandomtest (1000text) ===")

    batch_size = 1000
    torch.manual_seed(42)

    # generaterandomtext64bittext
    secret_vals = torch.randint(-2**62, 2**62, (batch_size,), dtype=torch.long)
    public_vals = torch.randint(-2**62, 2**62, (batch_size,), dtype=torch.long)

    expected_lt = (secret_vals < public_vals).long()

    if rank == 0:
        x_share_0 = torch.randint(-2**62, 2**62, (batch_size,), dtype=torch.long)
    else:
        x_share_0 = torch.zeros(batch_size, dtype=torch.long)

    comm.get().broadcast(x_share_0, 0)

    if rank == 0:
        my_x = x_share_0.clone()
    else:
        my_x = secret_vals - x_share_0

    x = ArithmeticSharedTensor.from_shares(my_x, precision=0)

    lt_result = millionaire_lt_public(x, public_vals, bitwidth=64, radix_base=4, signed=True)
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct_count = torch.sum(lt_final == expected_lt).item()
        total_tests += batch_size
        total_correct += correct_count
        if correct_count == batch_size:
            print(f"  [PASS] randomtest: {correct_count}/{batch_size} correct")
        else:
            all_passed = False
            print(f"  [FAIL] randomtest: {correct_count}/{batch_size} correct")
            errors = torch.where(lt_final != expected_lt)[0][:5]
            for i in errors:
                print(f"    x={secret_vals[i].item()}, y={public_vals[i].item()}: "
                      f"got {lt_final[i].item()}, expected {expected_lt[i].item()}")

    # ========== text ==========
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"total: {total_correct}/{total_tests} correct ({100*total_correct/total_tests:.2f}%)")
        print(f"{'='*60}")
        result_queue.put(all_passed)

    crypten.uninit()


def main():
    print("=" * 60)
    print("Millionaireprotocoltextplaintexttextcomparisontest (64bittext)")
    print("=" * 60)

    rendezvous_file = "/tmp/crypten_rendezvous"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_party, args=(rank, world_size, result_queue))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    all_passed = result_queue.get()

    if all_passed:
        print("\ntexttestpassed!")
        return 0
    else:
        print("\ntexttestfailed!")
        return 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
