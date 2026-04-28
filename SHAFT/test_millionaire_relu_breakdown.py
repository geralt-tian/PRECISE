#!/usr/bin/env python3

"""
Millionaire ReLU textanalysistest

test Millionaire protocoltext:
1. text (setup_dealer_relu_dynamic)
2. Radix text (extract_radix_digits)
3. OT textgenerate (_generate_ot_material_dynamic)
4. Leaf OT textgenerate (batch_set_leaf_ot_messages)
5. OT communication (batch_one_out_of_n_ot)
6. AND Triple generate (_generate_triple_material_dynamic)
7. AND text (and_tree_reduction)
8. MSB compute (millionaire_msb)
9. text ReLU (relu_millionaire_dealer)

text 2PC texttest.
"""

import os
import sys
import time
import json
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class StepTiming:
    """text"""
    name: str
    time_ms: float
    count: int = 1
    avg_time_ms: float = 0.0

    def __post_init__(self):
        if self.count > 0:
            self.avg_time_ms = self.time_ms / self.count


@dataclass
class BreakdownResult:
    """textresult"""
    batch_size: int
    bitwidth: int
    radix_base: int
    num_digits: int

    # text (ms)
    setup_time: float = 0.0
    radix_decompose_time: float = 0.0
    ot_material_gen_time: float = 0.0
    leaf_ot_msg_gen_time: float = 0.0
    ot_comm_time: float = 0.0
    triple_gen_time: float = 0.0
    and_tree_time: float = 0.0
    msb_total_time: float = 0.0
    relu_total_time: float = 0.0

    # communicationtext (bytes)
    ot_comm_bytes: int = 0
    and_tree_comm_bytes: int = 0
    total_comm_bytes: int = 0

    # communicationtext
    ot_comm_rounds: int = 0
    and_tree_comm_rounds: int = 0
    total_comm_rounds: int = 0


def run_breakdown_test(rank, world_size, result_queue, batch_size, bitwidth, radix_base, num_iterations):
    """runtexttest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_breakdown_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29600 + batch_size % 100)

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor

    crypten.init()

    # text millionaire module
    from crypten.mpc.primitives.millionaire.dealer_relu import (
        setup_dealer_relu_dynamic,
        reset_millionaire_stats,
        get_millionaire_offline_time
    )
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb
    from crypten.mpc.primitives.millionaire.dealer_relu import relu_millionaire_dealer
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol

    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
    num_digits = config.num_digits

    results = []

    for iteration in range(num_iterations):
        result = BreakdownResult(
            batch_size=batch_size,
            bitwidth=bitwidth,
            radix_base=radix_base,
            num_digits=num_digits
        )

        # ========== Step 1: Setup (text) ==========
        comm.get().reset_communication_stats()
        start = time.perf_counter()
        ot_protocol = setup_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base)
        result.setup_time = (time.perf_counter() - start) * 1000

        # ========== Step 2: texttestdata ==========
        if rank == 0:
            test_values = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
        else:
            test_values = torch.zeros(batch_size, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(test_values, precision=0)
        share = x.share

        # ========== Step 3: Radix text ==========
        start = time.perf_counter()
        l = config.bitwidth
        msb_local = (share >> (l - 1)) & 1
        cut_mask = (1 << (l - 1)) - 1
        low_bits = share & cut_mask

        is_alice = (rank == 0)
        comparison_rhs = (1 << (l - 1)) - 1
        if is_alice:
            input_value = low_bits
        else:
            input_value = comparison_rhs - low_bits

        config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=radix_base)
        digits = extract_radix_digits(input_value, config_cmp)
        result.radix_decompose_time = (time.perf_counter() - start) * 1000

        # ========== Step 4: OT textgenerate ==========
        ot_protocol.reset_indices()
        num_ot = num_digits * batch_size

        start = time.perf_counter()
        ot_material = ot_protocol._generate_ot_material_dynamic(
            batch_size=num_ot,
            N=config_cmp.beta_pow,
            msg_bits=2
        )
        result.ot_material_gen_time = (time.perf_counter() - start) * 1000

        # ========== Step 5: Leaf OT textgenerate (text Alice) ==========
        if is_alice:
            # text digits
            if digits.dim() == 1:
                digits_flat = digits.unsqueeze(1)
            else:
                digits_flat = digits.reshape(num_digits, -1)

            if digits_flat.is_cuda:
                digits_flat = digits_flat.cpu()

            cmp_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)
            eq_masks = torch.randint(0, 2, (num_digits, batch_size), dtype=torch.uint8)

            start = time.perf_counter()
            all_messages = batch_set_leaf_ot_messages(
                digits=digits_flat.flatten().to(torch.long),
                N=config_cmp.beta_pow,
                cmp_masks=cmp_masks.flatten(),
                eq_masks=eq_masks.flatten(),
                greater_than=True
            )
            result.leaf_ot_msg_gen_time = (time.perf_counter() - start) * 1000
        else:
            result.leaf_ot_msg_gen_time = 0.0

        # ========== Step 6: AND Triple generate ==========
        ot_protocol.reset_indices()
        num_triples = (2 * num_digits - 2) * batch_size  # AND text triple text

        start = time.perf_counter()
        triple_material = ot_protocol._generate_triple_material_dynamic(batch_size=num_triples)
        result.triple_gen_time = (time.perf_counter() - start) * 1000

        # ========== Step 7: text MSB compute ==========
        reset_millionaire_stats()
        comm.get().reset_communication_stats()

        x_msb = ArithmeticSharedTensor.from_shares(test_values.clone(), precision=0)

        start = time.perf_counter()
        msb_result = millionaire_msb(x_msb, bitwidth=bitwidth, radix_base=radix_base)
        result.msb_total_time = (time.perf_counter() - start) * 1000

        # textcommunicationtext
        stats = comm.get().get_communication_stats()
        result.total_comm_bytes = stats.get('bytes', 0)
        result.total_comm_rounds = stats.get('rounds', 0)

        # ========== Step 8: text ReLU compute ==========
        # text crypten.cryptensor create MPCTensor(text ArithmeticSharedTensor)
        reset_millionaire_stats()
        comm.get().reset_communication_stats()

        # text rank 0 text
        if rank == 0:
            plain_values = test_values.clone().float()
        else:
            plain_values = torch.zeros(batch_size, dtype=torch.float)

        # text crypten.cryptensor createcorrecttext MPCTensor
        import crypten
        x_relu = crypten.cryptensor(plain_values, precision=16)

        start = time.perf_counter()
        relu_result = x_relu.relu(method="millionaire")
        result.relu_total_time = (time.perf_counter() - start) * 1000

        # verifycorrecttext
        relu_plain = relu_result.get_plain_text()

        results.append(result)

    # computetextmean
    avg_result = BreakdownResult(
        batch_size=batch_size,
        bitwidth=bitwidth,
        radix_base=radix_base,
        num_digits=num_digits
    )

    for field in ['setup_time', 'radix_decompose_time', 'ot_material_gen_time',
                  'leaf_ot_msg_gen_time', 'triple_gen_time', 'msb_total_time',
                  'relu_total_time', 'total_comm_bytes', 'total_comm_rounds']:
        values = [getattr(r, field) for r in results]
        setattr(avg_result, field, sum(values) / len(values))

    result_queue.put((rank, asdict(avg_result)))


def run_single_test(batch_size, bitwidth=64, radix_base=4, num_iterations=3):
    """runtexttestconfiguration"""
    rendezvous_file = f"/tmp/crypten_rendezvous_breakdown_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_breakdown_test,
                   args=(rank, world_size, result_queue, batch_size, bitwidth, radix_base, num_iterations))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=300)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    return results


def main():
    print("=" * 80)
    print("Millionaire ReLU textanalysis")
    print("=" * 80)

    # testconfiguration
    bitwidth = 64
    radix_base = 4
    batch_sizes = [100, 1000, 5000, 10000]
    num_iterations = 3

    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)

    print(f"\nconfiguration:")
    print(f"  bitwidth = {bitwidth}")
    print(f"  radix_base = {radix_base}")
    print(f"  num_digits = {config.num_digits}")
    print(f"  beta_pow (N) = {config.beta_pow}")
    print(f"  text = {num_iterations}")

    all_results = []

    for batch_size in batch_sizes:
        print(f"\n{'='*80}")
        print(f"Batch Size: {batch_size}")
        print("=" * 80)

        results = run_single_test(batch_size, bitwidth, radix_base, num_iterations)

        if 0 in results:
            r = results[0]
            all_results.append(r)

            print(f"\n📊 time breakdown (textmean, {num_iterations} text):")
            print("-" * 60)

            # computetext
            total = r['relu_total_time']

            steps = [
                ("1. Setup (text)", r['setup_time']),
                ("2. Radix text", r['radix_decompose_time']),
                ("3. OT textgenerate", r['ot_material_gen_time']),
                ("4. Leaf OT textgenerate", r['leaf_ot_msg_gen_time']),
                ("5. AND Triple generate", r['triple_gen_time']),
                ("6. MSB compute (text)", r['msb_total_time']),
                ("7. ReLU compute (text)", r['relu_total_time']),
            ]

            for name, time_ms in steps:
                pct = (time_ms / total * 100) if total > 0 else 0
                bar_len = int(pct / 2)
                bar = "█" * bar_len + "░" * (50 - bar_len)
                print(f"  {name:30s} {time_ms:10.2f} ms  [{bar}] {pct:5.1f}%")

            print(f"\n📡 communicationtext:")
            print(f"  textcommunicationtext: {r['total_comm_bytes'] / 1024:.2f} KB")
            print(f"  communicationtext: {r['total_comm_rounds']:.0f}")

            # computetext
            print(f"\n📈 text:")
            print(f"  text: {r['relu_total_time'] / batch_size * 1000:.2f} μs/text")
            print(f"  communication: {r['total_comm_bytes'] / batch_size:.2f} bytes/text")
        else:
            print("  testfailed")

    # summary table
    print(f"\n\n{'='*80}")
    print("summary table")
    print("=" * 80)

    print(f"\n{'Batch':>8} {'Setup':>10} {'Radix':>10} {'OT Mat':>10} {'OT Msg':>10} {'Triple':>10} {'MSB':>10} {'ReLU':>10}")
    print("-" * 88)

    for r in all_results:
        print(f"{r['batch_size']:>8} {r['setup_time']:>9.2f}ms {r['radix_decompose_time']:>9.2f}ms "
              f"{r['ot_material_gen_time']:>9.2f}ms {r['leaf_ot_msg_gen_time']:>9.2f}ms "
              f"{r['triple_gen_time']:>9.2f}ms {r['msb_total_time']:>9.2f}ms {r['relu_total_time']:>9.2f}ms")

    # save resultstext JSON
    output_file = "./SHAFT/millionaire_relu_breakdown.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nresulttextsavetext: {output_file}")

    print("\n" + "=" * 80)
    print("testcomplete")
    print("=" * 80)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
