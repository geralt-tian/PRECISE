#!/usr/bin/env python3
"""
64bittextcomparisontest - text
textgeneratetext,textlargertext
"""

import os
import sys
import random
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_comparison_batch(rank, world_size, dealer_materials, result_queue, test_cases, bitwidth):
    """textruncomparisontest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_improved_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29532"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    results = []

    for i, (x_val, y_val) in enumerate(test_cases):
        protocol.reset_indices()

        if rank == 0:
            x_share = torch.tensor([x_val], dtype=torch.long)
            y_share = torch.tensor([y_val], dtype=torch.long)
        else:
            x_share = torch.zeros(1, dtype=torch.long)
            y_share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=False)

        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        results.append({
            'index': i,
            'x': x_val,
            'y': y_val,
            'result': lt_final,
        })

    result_queue.put({'rank': rank, 'results': results})


def run_batch_test(test_cases, bitwidth):
    """runtexttest"""
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    num_cases = len(test_cases)
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, num_cases * 20)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_improved_test"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()

    processes = []
    for rank in range(2):
        p = Process(target=run_comparison_batch,
                    args=(rank, 2, dealer_materials, result_queue, test_cases, bitwidth))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    all_results = {}
    while not result_queue.empty():
        r = result_queue.get()
        all_results[r['rank']] = r['results']

    if 0 not in all_results:
        return 0, num_cases, []

    results = all_results[0]
    correct_count = 0
    failed_cases = []

    for r in results:
        x, y = r['x'], r['y']
        actual = r['result']
        expected = 1 if x < y else 0

        if actual == expected:
            correct_count += 1
        else:
            failed_cases.append((x, y, expected, actual))

    return correct_count, num_cases, failed_cases


def generate_constrained_pair(max_abs_sum):
    """
    generatetext |x| + |y| < max_abs_sum textrandomtext

    text: textrandomtext |x| + |y| text s (text [0, max_abs_sum) text)
         textrandomtext x text y,textrandomtext
    """
    # randomtext
    total = random.randint(0, max_abs_sum - 1)

    # randomtext |x|
    abs_x = random.randint(0, total)
    abs_y = total - abs_x

    # randomtext
    x = abs_x if random.random() < 0.5 else -abs_x
    y = abs_y if random.random() < 0.5 else -abs_y

    return x, y


def generate_large_value_cases(n, max_abs_sum):
    """
    generateincludestexttesttext
    text
    """
    cases = []

    # text: text
    magnitudes = [
        (1 << 10, "text ~1K"),
        (1 << 20, "text ~1M"),
        (1 << 30, "text ~1B"),
        (1 << 40, "text ~1T"),
        (1 << 50, "text ~1000T"),
        (1 << 60, "text ~10^18"),
        (max_abs_sum - 1, "text"),
    ]

    cases_per_mag = n // len(magnitudes)

    for max_val, desc in magnitudes:
        for _ in range(cases_per_mag):
            # textrandomgenerate
            actual_max = min(max_val, max_abs_sum - 1)
            x, y = generate_constrained_pair(actual_max)
            cases.append((x, y))

    # text
    remaining = n - len(cases)
    for _ in range(remaining):
        x, y = generate_constrained_pair(max_abs_sum)
        cases.append((x, y))

    return cases


def generate_positive_only_cases(n, max_abs_sum):
    """generatetext"""
    cases = []
    for _ in range(n):
        total = random.randint(0, max_abs_sum - 1)
        x = random.randint(0, total)
        y = total - x
        cases.append((x, y))
    return cases


def generate_negative_only_cases(n, max_abs_sum):
    """generatetext"""
    cases = []
    for _ in range(n):
        total = random.randint(0, max_abs_sum - 1)
        abs_x = random.randint(0, total)
        abs_y = total - abs_x
        cases.append((-abs_x if abs_x > 0 else 0, -abs_y if abs_y > 0 else 0))
    return cases


def generate_cross_sign_cases(n, max_abs_sum):
    """generatetext"""
    cases = []
    for _ in range(n):
        total = random.randint(1, max_abs_sum - 1)  # text
        abs_x = random.randint(1, total)
        abs_y = total - abs_x
        if abs_y == 0:
            abs_y = 1
            abs_x = total - 1 if total > 1 else 0

        # text
        if random.random() < 0.5:
            cases.append((abs_x, -abs_y))
        else:
            cases.append((-abs_x, abs_y))
    return cases


def generate_boundary_cases(max_abs_sum):
    """generatetexttesttext"""
    cases = []

    # texttest (text 2^63)
    near_max = max_abs_sum - 1

    # text,text0text
    cases.append((near_max, 0))
    cases.append((0, near_max))
    cases.append((-near_max, 0))
    cases.append((0, -near_max))

    # text,text1
    cases.append((near_max - 1, 1))
    cases.append((1, near_max - 1))
    cases.append((-(near_max - 1), -1))
    cases.append((-1, -(near_max - 1)))

    # text
    half = max_abs_sum // 2
    cases.append((half, -half + 1))
    cases.append((-half, half - 1))

    # textcomparison
    for i in range(10):
        cases.append((i, i))       # text
        cases.append((i, i + 1))   # text1
        cases.append((i + 1, i))
        cases.append((-i, -i))
        cases.append((-i, -i - 1))
        cases.append((-i - 1, -i))

    return cases


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("64bittextcomparisontest - text")
    print("=" * 80)

    bitwidth = 64
    # text: |x| + |y| < 2^63
    max_abs_sum = 1 << 63

    print(f"\nconfiguration:")
    print(f"  bittext: {bitwidth}bit")
    print(f"  text: |x| + |y| < 2^63 = {max_abs_sum:,}")
    print(f"  text: text 2^63 - 1 = {max_abs_sum - 1:,}")

    # text (precision=16)
    precision = 16
    scale = 1 << precision
    max_float = (max_abs_sum - 1) / scale
    print(f"\ntext (precision={precision}):")
    print(f"  text: 2^{precision} = {scale:,}")
    print(f"  text: [-{max_float:,.2f}, {max_float:,.2f}]")

    # generatetesttext
    num_cases = 10000
    batch_size = 500

    print(f"\ngeneratetesttext...")
    random.seed(42)

    # text
    test_categories = [
        ("textcomparison", generate_positive_only_cases(num_cases, max_abs_sum)),
        ("textcomparison", generate_negative_only_cases(num_cases, max_abs_sum)),
        ("text", generate_cross_sign_cases(num_cases, max_abs_sum)),
        ("text", generate_large_value_cases(num_cases, max_abs_sum)),
        ("texttest", generate_boundary_cases(max_abs_sum)),
    ]

    for name, cases in test_categories:
        print(f"  {name}: {len(cases)} text")

    # text
    print(f"\ntext:")
    large_cases = test_categories[3][1][:10]
    for i, (x, y) in enumerate(large_cases):
        print(f"  {i+1}. x={x:>25,} vs y={y:>25,}")
        print(f"      |x|+|y| = {abs(x)+abs(y):,} < 2^63 = {max_abs_sum:,}")

    # runtest
    total_correct = 0
    total_count = 0

    for category_name, cases in test_categories:
        print(f"\n{'=' * 60}")
        print(f"testtext: {category_name} ({len(cases)} text)")
        print(f"{'=' * 60}")

        cat_correct = 0
        cat_count = 0
        cat_failed = []

        for batch_start in range(0, len(cases), batch_size):
            batch_end = min(batch_start + batch_size, len(cases))
            batch_cases = cases[batch_start:batch_end]
            batch_num = batch_start // batch_size + 1
            total_batches = max(1, (len(cases) + batch_size - 1) // batch_size)

            print(f"  text {batch_num}/{total_batches}...", end=" ", flush=True)

            try:
                correct, count, failed = run_batch_test(batch_cases, bitwidth)
                cat_correct += correct
                cat_count += count
                cat_failed.extend(failed)
                print(f"✓ ({correct}/{count})")
            except Exception as e:
                print(f"✗ error: {e}")
                cat_count += len(batch_cases)

        accuracy = cat_correct / cat_count * 100 if cat_count > 0 else 0
        print(f"\n  result: {cat_correct}/{cat_count} ({accuracy:.2f}%)")

        if cat_failed:
            print(f"  failedtext (text5text):")
            for x, y, expected, actual in cat_failed[:5]:
                print(f"    x={x:,}, y={y:,}, expected={expected}, text={actual}")

        total_correct += cat_correct
        total_count += cat_count

    # text
    print("\n" + "=" * 80)
    print("testtext")
    print("=" * 80)

    overall_accuracy = total_correct / total_count * 100 if total_count > 0 else 0
    print(f"  total: {total_correct}/{total_count} ({overall_accuracy:.2f}%)")

    if overall_accuracy == 100:
        print("\ntexttestpassed ✓")
    else:
        print(f"\ntext {total_count - total_correct} texttestfailed ✗")


if __name__ == "__main__":
    main()
