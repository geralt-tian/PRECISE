#!/usr/bin/env python3
"""
randomtesttextgeneratetext - verify Millionaire comparisonprotocolcorrecttext
generatetexttesttext10000text:
1. textcomparison
2. textcomparison
3. textcomparison
"""

import os
import sys
import random
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
from collections import defaultdict


def run_comparison_batch(rank, world_size, dealer_materials, result_queue, test_cases, bitwidth):
    """textruncomparisontest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_random_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29530"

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

        # createsecret sharing
        if rank == 0:
            x_share = torch.tensor([x_val], dtype=torch.long)
            y_share = torch.tensor([y_val], dtype=torch.long)
        else:
            x_share = torch.zeros(1, dtype=torch.long)
            y_share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        # textcomparison
        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=False)

        # textresult
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        results.append({
            'index': i,
            'x': x_val,
            'y': y_val,
            'result': lt_final,
        })

    result_queue.put({'rank': rank, 'results': results})


def run_batch_test(test_cases, bitwidth, category_name):
    """runtexttest"""
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    # generatetext
    num_cases = len(test_cases)
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, num_cases * 20)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_random_test"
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

    # textresult
    all_results = {}
    while not result_queue.empty():
        r = result_queue.get()
        all_results[r['rank']] = r['results']

    # verifyresult
    if 0 not in all_results:
        print(f"  error: text P0 result")
        return 0, num_cases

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


def generate_positive_cases(n, max_val):
    """generatetextcomparisontext"""
    cases = []
    for _ in range(n):
        x = random.randint(0, max_val)
        y = random.randint(0, max_val)
        cases.append((x, y))
    return cases


def generate_negative_cases(n, max_val):
    """generatetextcomparisontext"""
    cases = []
    for _ in range(n):
        x = -random.randint(1, max_val)
        y = -random.randint(1, max_val)
        cases.append((x, y))
    return cases


def generate_cross_cases(n, max_val):
    """generatetextcomparisontext"""
    cases = []
    for _ in range(n):
        if random.random() < 0.5:
            x = random.randint(0, max_val)
            y = -random.randint(1, max_val)
        else:
            x = -random.randint(1, max_val)
            y = random.randint(0, max_val)
        cases.append((x, y))
    return cases


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("Millionaire comparisonprotocolrandomtest")
    print("=" * 80)

    # parameterstext
    bitwidth = 64
    num_cases_per_category = 10000
    batch_size = 500  # texttesttext

    # text |x| + |y| < 2^63,text
    # text:|x|, |y| < 2^62
    max_val = (1 << 62) - 1

    print(f"\nconfiguration:")
    print(f"  bittext: {bitwidth}")
    print(f"  text: {num_cases_per_category}")
    print(f"  text: {batch_size}")
    print(f"  text: [-{max_val}, {max_val}]")

    # generatetesttext
    print("\ngeneratetesttext...")
    random.seed(42)  # text

    positive_cases = generate_positive_cases(num_cases_per_category, max_val)
    negative_cases = generate_negative_cases(num_cases_per_category, max_val)
    cross_cases = generate_cross_cases(num_cases_per_category, max_val)

    print(f"  textcomparisontext: {len(positive_cases)}")
    print(f"  textcomparisontext: {len(negative_cases)}")
    print(f"  textcomparisontext: {len(cross_cases)}")

    # runtest
    all_results = {}

    for category_name, cases in [
        ("textcomparison", positive_cases),
        ("textcomparison", negative_cases),
        ("textcomparison", cross_cases)
    ]:
        print(f"\n{'=' * 60}")
        print(f"testtext: {category_name}")
        print(f"{'=' * 60}")

        total_correct = 0
        total_count = 0
        all_failed = []

        # text
        for batch_start in range(0, len(cases), batch_size):
            batch_end = min(batch_start + batch_size, len(cases))
            batch_cases = cases[batch_start:batch_end]
            batch_num = batch_start // batch_size + 1
            total_batches = (len(cases) + batch_size - 1) // batch_size

            print(f"  text {batch_num}/{total_batches} ({batch_start}-{batch_end})...", end=" ", flush=True)

            try:
                correct, count, failed = run_batch_test(batch_cases, bitwidth, category_name)
                total_correct += correct
                total_count += count
                all_failed.extend(failed)
                print(f"✓ ({correct}/{count})")
            except Exception as e:
                print(f"✗ error: {e}")
                total_count += len(batch_cases)

        accuracy = total_correct / total_count * 100 if total_count > 0 else 0
        print(f"\n  result: {total_correct}/{total_count} correct ({accuracy:.2f}%)")

        if all_failed:
            print(f"  failedtext (text10text):")
            for x, y, expected, actual in all_failed[:10]:
                print(f"    x={x}, y={y}: expected={expected}, text={actual}")

        all_results[category_name] = {
            'correct': total_correct,
            'total': total_count,
            'accuracy': accuracy,
            'failed': all_failed
        }

    # text
    print("\n" + "=" * 80)
    print("testtext")
    print("=" * 80)

    total_correct = sum(r['correct'] for r in all_results.values())
    total_count = sum(r['total'] for r in all_results.values())
    overall_accuracy = total_correct / total_count * 100 if total_count > 0 else 0

    for category, result in all_results.items():
        status = "✓" if result['accuracy'] == 100 else "✗"
        print(f"  {category}: {result['correct']}/{result['total']} ({result['accuracy']:.2f}%) {status}")

    print(f"\n  total: {total_correct}/{total_count} ({overall_accuracy:.2f}%)")

    if overall_accuracy == 100:
        print("\ntexttestpassed ✓")
    else:
        print(f"\ntext {total_count - total_correct} texttestfailed ✗")


if __name__ == "__main__":
    main()
