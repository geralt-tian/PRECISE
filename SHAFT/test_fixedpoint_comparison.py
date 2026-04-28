#!/usr/bin/env python3
"""
64bittextcomparisontest
testtext(text)
"""

import os
import sys
import random
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def float_to_fixed(val, precision):
    """text"""
    return int(val * (1 << precision))


def fixed_to_float(fixed_val, precision):
    """text"""
    return fixed_val / (1 << precision)


def run_comparison_batch(rank, world_size, dealer_materials, result_queue, test_cases, bitwidth):
    """textruncomparisontest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_fixedpoint_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29531"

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

    for i, (x_fixed, y_fixed, precision) in enumerate(test_cases):
        protocol.reset_indices()

        # createsecret sharing
        if rank == 0:
            x_share = torch.tensor([x_fixed], dtype=torch.long)
            y_share = torch.tensor([y_fixed], dtype=torch.long)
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
            'x_fixed': x_fixed,
            'y_fixed': y_fixed,
            'precision': precision,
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

    rendezvous = "/tmp/crypten_fixedpoint_test"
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
        x_fixed, y_fixed = r['x_fixed'], r['y_fixed']
        actual = r['result']
        expected = 1 if x_fixed < y_fixed else 0

        if actual == expected:
            correct_count += 1
        else:
            failed_cases.append((x_fixed, y_fixed, r['precision'], expected, actual))

    return correct_count, num_cases, failed_cases


def generate_fixedpoint_cases(n, precision, max_float_val):
    """
    generatetexttesttext

    Args:
        n: text
        precision: textbittext (text precision=16 text Q47.16 text)
        max_float_val: text
    """
    cases = []
    for _ in range(n):
        # generatetext
        x_float = random.uniform(-max_float_val, max_float_val)
        y_float = random.uniform(-max_float_val, max_float_val)

        # text
        x_fixed = float_to_fixed(x_float, precision)
        y_fixed = float_to_fixed(y_float, precision)

        cases.append((x_fixed, y_fixed, precision))

    return cases


def generate_edge_cases(precision):
    """generatetexttesttext"""
    cases = []
    scale = 1 << precision

    # textprecisiontest
    for i in range(10):
        delta = 1  # textprecisiontext = 1/2^precision
        x = i * scale + delta
        y = i * scale
        cases.append((x, y, precision))  # xtextgreater-thany
        cases.append((y, x, precision))  # ytextless-thanx

    # text0text
    cases.append((1, 0, precision))      # text vs 0
    cases.append((0, 1, precision))
    cases.append((-1, 0, precision))     # text vs 0
    cases.append((0, -1, precision))
    cases.append((1, -1, precision))     # text vs text
    cases.append((-1, 1, precision))

    # text
    cases.append((scale, scale - 1, precision))  # 1.0 vs 0.999...
    cases.append((scale - 1, scale, precision))
    cases.append((-scale, -scale + 1, precision))  # -1.0 vs -0.999...
    cases.append((-scale + 1, -scale, precision))

    return cases


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("64bittextcomparisontest")
    print("=" * 80)

    # textconfiguration
    precision = 16  # Q47.16 text (47bittext + 16bittext)
    bitwidth = 64
    scale = 1 << precision

    # text |x| + |y| < 2^63 text,text
    # text: [-2^62, 2^62]
    # text: [-2^62 / 2^precision, 2^62 / 2^precision] = [-2^46, 2^46]
    max_float_val = (1 << 46) - 1

    print(f"\ntextconfiguration:")
    print(f"  text: Q{64-precision-1}.{precision} (text)")
    print(f"  bittext: {bitwidth}bit")
    print(f"  textbit: {precision}bit")
    print(f"  text: 2^{precision} = {scale}")
    print(f"  textprecision: 1/{scale} = {1/scale:.10f}")
    print(f"  text: [-{max_float_val:,}, {max_float_val:,}]")

    # generatetesttext
    num_random_cases = 10000
    batch_size = 500

    print(f"\ngeneratetesttext...")
    random.seed(42)

    # 1. randomtext
    random_cases = generate_fixedpoint_cases(num_random_cases, precision, max_float_val)
    print(f"  randomtext: {len(random_cases)}")

    # 2. texttest
    edge_cases = generate_edge_cases(precision)
    print(f"  texttest: {len(edge_cases)}")

    # textgeneratetext
    print(f"\ntextrandomtext:")
    for i in range(5):
        x_fixed, y_fixed, prec = random_cases[i]
        x_float = fixed_to_float(x_fixed, prec)
        y_float = fixed_to_float(y_fixed, prec)
        print(f"  {i+1}. x={x_float:>20.6f} ({x_fixed:>20}) vs y={y_float:>20.6f} ({y_fixed:>20})")

    print(f"\ntexttesttext:")
    for i in range(min(5, len(edge_cases))):
        x_fixed, y_fixed, prec = edge_cases[i]
        x_float = fixed_to_float(x_fixed, prec)
        y_float = fixed_to_float(y_fixed, prec)
        print(f"  {i+1}. x={x_float:>15.10f} ({x_fixed:>10}) vs y={y_float:>15.10f} ({y_fixed:>10})")

    # runtest
    all_cases = [
        ("randomtext", random_cases),
        ("texttest", edge_cases),
    ]

    total_correct = 0
    total_count = 0
    all_failed = []

    for category_name, cases in all_cases:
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
            total_batches = (len(cases) + batch_size - 1) // batch_size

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
            for x_fixed, y_fixed, prec, expected, actual in cat_failed[:5]:
                x_float = fixed_to_float(x_fixed, prec)
                y_float = fixed_to_float(y_fixed, prec)
                print(f"    x={x_float:.6f} ({x_fixed}), y={y_float:.6f} ({y_fixed})")
                print(f"    expected={expected}, text={actual}")

        total_correct += cat_correct
        total_count += cat_count
        all_failed.extend(cat_failed)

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
