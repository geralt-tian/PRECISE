#!/usr/bin/env python3
"""
Millionaireprotocoltexttest (10000text)
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
import time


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
    total_tests = 0
    total_correct = 0

    # ========== 8bittext 10000textrandomtest ==========
    if rank == 0:
        print("\n=== 8bittext 10000textrandomtest (bitwidth=9) ===")

    value_bits = 8
    bitwidth = value_bits + 1  # textcomparisontext +1
    max_val = (1 << value_bits) - 1
    batch_size = 10000

    torch.manual_seed(12345)  # text
    x_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
    y_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
    expected = (x_vals < y_vals).long()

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

    start_time = time.time()
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
    elapsed = time.time() - start_time

    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct_count = torch.sum(lt_final == expected).item()
        total_tests += batch_size
        total_correct += correct_count

        if correct_count == batch_size:
            print(f"  [PASS] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
        else:
            all_passed = False
            print(f"  [FAIL] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
            errors = torch.where(lt_final != expected)[0][:10]
            for i in errors:
                print(f"    x={x_vals[i].item()}, y={y_vals[i].item()}: "
                      f"got {lt_final[i].item()}, expected {expected[i].item()}")

    # ========== 16bittext 10000textrandomtest ==========
    if rank == 0:
        print("\n=== 16bittext 10000textrandomtest (bitwidth=17) ===")

    value_bits = 16
    bitwidth = value_bits + 1
    max_val = (1 << value_bits) - 1
    batch_size = 10000

    torch.manual_seed(54321)
    x_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
    y_vals = torch.randint(0, max_val + 1, (batch_size,), dtype=torch.long)
    expected = (x_vals < y_vals).long()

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

    start_time = time.time()
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
    elapsed = time.time() - start_time

    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct_count = torch.sum(lt_final == expected).item()
        total_tests += batch_size
        total_correct += correct_count

        if correct_count == batch_size:
            print(f"  [PASS] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
        else:
            all_passed = False
            print(f"  [FAIL] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
            errors = torch.where(lt_final != expected)[0][:10]
            for i in errors:
                print(f"    x={x_vals[i].item()}, y={y_vals[i].item()}: "
                      f"got {lt_final[i].item()}, expected {expected[i].item()}")

    # ========== texttest 10000text ==========
    if rank == 0:
        print("\n=== 8bittexttest 10000text (bitwidth=9) ===")

    value_bits = 8
    bitwidth = value_bits + 1
    max_val = 255
    mid_val = 128
    batch_size = 10000

    # textgeneratetext
    torch.manual_seed(99999)

    # distribution:25% text,25% text,25% text,25% random
    n_each = batch_size // 4

    # texttest
    x_boundary = torch.cat([
        torch.zeros(n_each // 4, dtype=torch.long),           # x=0
        torch.full((n_each // 4,), max_val, dtype=torch.long), # x=255
        torch.randint(0, 2, (n_each // 4,), dtype=torch.long), # x=0text1
        torch.randint(max_val - 1, max_val + 1, (n_each // 4,), dtype=torch.long),  # x=254text255
    ])
    y_boundary = torch.randint(0, max_val + 1, (n_each,), dtype=torch.long)

    # texttest
    x_mid = torch.randint(mid_val - 10, mid_val + 10, (n_each,), dtype=torch.long).clamp(0, max_val)
    y_mid = torch.randint(mid_val - 10, mid_val + 10, (n_each,), dtype=torch.long).clamp(0, max_val)

    # texttest
    x_equal = torch.randint(0, max_val + 1, (n_each,), dtype=torch.long)
    y_equal = x_equal.clone()
    # text,text y = x + 1 text x - 1
    mask = torch.randint(0, 3, (n_each,))
    y_equal[mask == 1] = (x_equal[mask == 1] + 1).clamp(0, max_val)
    y_equal[mask == 2] = (x_equal[mask == 2] - 1).clamp(0, max_val)

    # randomtest
    x_random = torch.randint(0, max_val + 1, (batch_size - 3 * n_each,), dtype=torch.long)
    y_random = torch.randint(0, max_val + 1, (batch_size - 3 * n_each,), dtype=torch.long)

    x_vals = torch.cat([x_boundary, x_mid, x_equal, x_random])
    y_vals = torch.cat([y_boundary, y_mid, y_equal, y_random])
    expected = (x_vals < y_vals).long()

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

    start_time = time.time()
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
    elapsed = time.time() - start_time

    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = lt_all % 2

    if rank == 0:
        correct_count = torch.sum(lt_final == expected).item()
        total_tests += batch_size
        total_correct += correct_count

        if correct_count == batch_size:
            print(f"  [PASS] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
        else:
            all_passed = False
            print(f"  [FAIL] {correct_count}/{batch_size} correct ({elapsed:.2f}seconds)")
            errors = torch.where(lt_final != expected)[0][:10]
            for i in errors:
                print(f"    x={x_vals[i].item()}, y={y_vals[i].item()}: "
                      f"got {lt_final[i].item()}, expected {expected[i].item()}")

    # ========== text ==========
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"total: {total_correct}/{total_tests} correct ({100*total_correct/total_tests:.4f}%)")
        print(f"{'='*60}")
        result_queue.put(all_passed)

    crypten.uninit()


def main():
    print("=" * 60)
    print("Millionaireprotocoltexttest (30000text)")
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
