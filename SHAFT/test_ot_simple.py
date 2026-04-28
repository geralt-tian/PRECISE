#!/usr/bin/env python3
"""text OT test"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_ot_test(rank, world_size, result_queue):
    """test OT protocol"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_ot"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.ideal_ot import IdealOTProtocol

    ot = IdealOTProtocol()

    if rank == 0:
        print("\n=== text OT test ===")

    all_passed = True

    # test 1: text OT
    if rank == 0:
        print("\n1. test batch_one_out_of_n_ot")

    # ALICE createtext:4 text,text 2 bit
    N = 4
    batch_size = 2

    if rank == 0:
        # ALICE: createtesttext
        # text: [0, 1, 2, 3]
        # text: [4, 5, 6, 7]
        sender_messages = torch.tensor([
            [0, 1, 2, 3],
            [4, 5, 6, 7]
        ], dtype=torch.uint8)
        receiver_choices = None
        is_sender = True
    else:
        # BOB: text [2, 1](expectedgot [2, 5])
        sender_messages = None
        receiver_choices = torch.tensor([2, 1], dtype=torch.long)
        is_sender = False

    result = ot.batch_one_out_of_n_ot(
        sender_messages=sender_messages,
        receiver_choices=receiver_choices,
        N=N,
        msg_bits=2,
        is_sender=is_sender
    )

    if rank == 0:
        print(f"  ALICE return: {result.tolist()} (randomtext)")
    else:
        expected = [2, 5]
        print(f"  BOB return: {result.tolist()} (expected: {expected})")
        if result.tolist() != expected:
            all_passed = False
            print("  FAIL!")
        else:
            print("  PASS!")

    # test 2: bit_and
    if rank == 0:
        print("\n2. test batch_bit_and")

    # XOR texttest
    # x = 1, y = 1 -> x AND y = 1
    # x_0 = 0, x_1 = 1 -> x = 0 XOR 1 = 1
    # y_0 = 1, y_1 = 0 -> y = 1 XOR 0 = 1
    if rank == 0:
        x_share = torch.tensor([0], dtype=torch.uint8)
        y_share = torch.tensor([1], dtype=torch.uint8)
    else:
        x_share = torch.tensor([1], dtype=torch.uint8)
        y_share = torch.tensor([0], dtype=torch.uint8)

    result = ot.batch_bit_and(x_share, y_share, bitwidth=1)

    # text XOR text
    result_all = comm.get().all_gather(result.long())
    final = (result_all[0] ^ result_all[1]).item()

    if rank == 0:
        expected = 1  # 1 AND 1 = 1
        print(f"  x=1, y=1, ANDresult={final} (expected={expected})")
        if final != expected:
            all_passed = False
            print("  FAIL!")
        else:
            print("  PASS!")

    # test 3: text bit_and
    if rank == 0:
        x_share = torch.tensor([1], dtype=torch.uint8)
        y_share = torch.tensor([0], dtype=torch.uint8)
    else:
        x_share = torch.tensor([0], dtype=torch.uint8)
        y_share = torch.tensor([1], dtype=torch.uint8)

    result = ot.batch_bit_and(x_share, y_share, bitwidth=1)
    result_all = comm.get().all_gather(result.long())
    final = (result_all[0] ^ result_all[1]).item()

    if rank == 0:
        expected = 0  # 1 AND 1 = 1, text (1,0) text (0,1) -> text 1
        # x = 1 XOR 0 = 1
        # y = 0 XOR 1 = 1
        # x AND y = 1
        expected = 1
        print(f"  x=1, y=1, ANDresult={final} (expected={expected})")
        if final != expected:
            all_passed = False
            print("  FAIL!")
        else:
            print("  PASS!")

    if rank == 0:
        result_queue.put(all_passed)

    crypten.uninit()


def main():
    print("=" * 50)
    print("OT protocoltexttest")
    print("=" * 50)

    rendezvous_file = "/tmp/crypten_rendezvous_ot"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    result_queue = Queue()
    processes = []

    for rank in range(2):
        p = Process(target=run_ot_test, args=(rank, 2, result_queue))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    all_passed = result_queue.get()
    print("\n" + "=" * 50)
    print("result:", "passed" if all_passed else "failed")

    return 0 if all_passed else 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
