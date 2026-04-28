#!/usr/bin/env python3
"""
Millionaireprotocoltexttest

testtextprotocolcorrecttext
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
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()
    register_ideal_ot()

    all_passed = True

    # ========== testtextbittext ==========
    # text:text l bittextcomparison,text bitwidth = l + 1
    # text MSB(x-y) textbittextcorrecttext x >= 2^(l-1) text
    for value_bits in [4, 8, 12, 16]:
        # text value_bits bittext,text value_bits + 1 bittextcomparison
        bitwidth = value_bits + 1

        if rank == 0:
            print(f"\n=== {value_bits}bittexttest (textbitwidth={bitwidth}) ===")

        max_val = (1 << value_bits) - 1
        mid_val = 1 << (value_bits - 1)

        # texttesttext: (x, y, expected_lt)
        test_cases = [
            # text
            (0, 0, 0),                    # text
            (0, 1, 1),                    # text vs text+1
            (max_val, max_val, 0),        # text
            (max_val - 1, max_val, 1),    # text-1 vs text
            (max_val, 0, 0),              # text vs text (text!)
            (0, max_val, 1),              # text vs text

            # text
            (mid_val - 1, mid_val, 1),    # text-1 vs text
            (mid_val, mid_val - 1, 0),    # text vs text-1
            (mid_val, mid_val, 0),        # text
            (mid_val - 1, mid_val + 1, 1),# text
            (mid_val + 1, mid_val - 1, 0),# text

            # texttest
            (1, 2, 1),
            (2, 1, 0),
            (10, 11, 1),
            (11, 10, 0),
        ]

        x_vals = torch.tensor([t[0] for t in test_cases], dtype=torch.long)
        y_vals = torch.tensor([t[1] for t in test_cases], dtype=torch.long)
        expected = torch.tensor([t[2] for t in test_cases], dtype=torch.long)
        batch_size = len(test_cases)

        # createsecret sharing
        if rank == 0:
            x_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
            y_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
        else:
            x_share_0 = torch.zeros(batch_size, dtype=torch.long)
            y_share_0 = torch.zeros(batch_size, dtype=torch.long)

        comm.get().broadcast(x_share_0, 0)
        comm.get().broadcast(y_share_0, 0)

        if rank == 0:
            my_x = x_share_0.clone()
            my_y = y_share_0.clone()
        else:
            my_x = x_vals - x_share_0
            my_y = y_vals - y_share_0

        x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
        y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = lt_all % 2

        if rank == 0:
            correct = torch.all(lt_final == expected).item()
            if not correct:
                all_passed = False
                print(f"  [FAIL] texterror:")
                for i in range(batch_size):
                    if lt_final[i].item() != expected[i].item():
                        print(f"    {x_vals[i].item()} < {y_vals[i].item()}: "
                              f"got {lt_final[i].item()}, expected {expected[i].item()}")
            else:
                print(f"  [PASS] text {batch_size} texttesttextpassed")

    # ========== textrandomtest ==========
    if rank == 0:
        print(f"\n=== textrandomtest ===")

    for value_bits in [8, 16]:
        # text value_bits + 1 textcomparison
        bitwidth = value_bits + 1
        max_val = (1 << value_bits) - 1
        batch_size = 100

        # generaterandomtestdata
        torch.manual_seed(42 + value_bits)  # text
        x_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
        y_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)

        # computeexpectedresult(plaintextcomparison)
        expected = (x_vals < y_vals).long()

        # createsecret sharing
        if rank == 0:
            x_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
            y_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
        else:
            x_share_0 = torch.zeros(batch_size, dtype=torch.long)
            y_share_0 = torch.zeros(batch_size, dtype=torch.long)

        comm.get().broadcast(x_share_0, 0)
        comm.get().broadcast(y_share_0, 0)

        if rank == 0:
            my_x = x_share_0.clone()
            my_y = y_share_0.clone()
        else:
            my_x = x_vals - x_share_0
            my_y = y_vals - y_share_0

        x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
        y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = lt_all % 2

        if rank == 0:
            correct_count = torch.sum(lt_final == expected).item()
            if correct_count == batch_size:
                print(f"  {value_bits}bittext (bitwidth={bitwidth}): [PASS] {correct_count}/{batch_size} correct")
            else:
                all_passed = False
                print(f"  {value_bits}bittext (bitwidth={bitwidth}): [FAIL] {correct_count}/{batch_size} correct")
                # text5texterror
                errors = torch.where(lt_final != expected)[0][:5]
                for i in errors:
                    print(f"    x={x_vals[i].item()}, y={y_vals[i].item()}: "
                          f"got {lt_final[i].item()}, expected {expected[i].item()}")

    # ========== texttest ==========
    if rank == 0:
        print(f"\n=== texttest (8bittext, bitwidth=9) ===")

    # 8bittext9bitcomparison
    value_bits = 8
    bitwidth = value_bits + 1
    max_val = 255

    # testtext0,text1text
    special_cases = [
        # text0bit
        (0b00000000, 0b00000001, 1),
        (0b00000001, 0b00000000, 0),
        # text1bit
        (0b11111111, 0b11111110, 0),
        (0b11111110, 0b11111111, 1),
        # textbittext
        (0b10101010, 0b01010101, 0),
        (0b01010101, 0b10101010, 1),
        # textbittext
        (0b10000000, 0b00000000, 0),
        (0b00000000, 0b10000000, 1),
        (0b01000000, 0b00000000, 0),
        (0b00000000, 0b01000000, 1),
        # texttest
        (0b11111111, 0b00000000, 0),  # 255 > 0
        (0b00000000, 0b11111111, 1),  # 0 < 255
    ]

    x_vals = torch.tensor([t[0] for t in special_cases], dtype=torch.long)
    y_vals = torch.tensor([t[1] for t in special_cases], dtype=torch.long)
    expected = torch.tensor([t[2] for t in special_cases], dtype=torch.long)
    batch_size = len(special_cases)

    if rank == 0:
        x_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
        y_share_0 = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
    else:
        x_share_0 = torch.zeros(batch_size, dtype=torch.long)
        y_share_0 = torch.zeros(batch_size, dtype=torch.long)

    comm.get().broadcast(x_share_0, 0)
    comm.get().broadcast(y_share_0, 0)

    if rank == 0:
        my_x = x_share_0.clone()
        my_y = y_share_0.clone()
    else:
        my_x = x_vals - x_share_0
        my_y = y_vals - y_share_0

    x = ArithmeticSharedTensor.from_shares(my_x, precision=0)
    y = ArithmeticSharedTensor.from_shares(my_y, precision=0)

    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct = torch.all(lt_final == expected).item()
        if correct:
            print(f"  [PASS] text {batch_size} texttestpassed")
        else:
            all_passed = False
            print(f"  [FAIL] texttestfailed:")
            for i in range(batch_size):
                if lt_final[i].item() != expected[i].item():
                    print(f"    0b{x_vals[i].item():08b} < 0b{y_vals[i].item():08b}: "
                          f"got {lt_final[i].item()}, expected {expected[i].item()}")

    if rank == 0:
        result_queue.put(all_passed)

    crypten.uninit()


def main():
    print("=" * 60)
    print("Millionaireprotocoltexttest")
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

    print("\n" + "=" * 60)
    print("testtext")
    print("=" * 60)
    if all_passed:
        print("texttestpassed!")
    else:
        print("texttestfailed!")

    return 0 if all_passed else 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
