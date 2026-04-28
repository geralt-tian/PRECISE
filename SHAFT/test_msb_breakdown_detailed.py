#!/usr/bin/env python3

"""
MSB computetextdetailed analysis

textanalysis millionaire_msb text:
1. text(MSB/textbittext)
2. Radix text
3. OT textgenerate(Alice)
4. OT communication
5. AND text
6. text XOR

text:textoptimizationtextcomputebottleneck
"""

import os
import sys
import time
import json
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
from dataclasses import dataclass, asdict, field
from typing import Dict, List


@dataclass
class MSBBreakdown:
    """MSB computetext"""
    batch_size: int
    bitwidth: int
    radix_base: int
    num_digits: int

    # text (ms)
    local_preprocess_time: float = 0.0      # MSB/textbittext
    radix_decompose_time: float = 0.0       # Radix text
    ot_msg_gen_time: float = 0.0            # OT textgenerate
    ot_comm_time: float = 0.0               # OT communication
    and_tree_time: float = 0.0              # AND text
    final_xor_time: float = 0.0             # text XOR
    total_time: float = 0.0                 # total time

    # text
    local_preprocess_pct: float = 0.0
    radix_decompose_pct: float = 0.0
    ot_msg_gen_pct: float = 0.0
    ot_comm_pct: float = 0.0
    and_tree_pct: float = 0.0
    final_xor_pct: float = 0.0


def run_msb_breakdown(rank, world_size, result_queue, batch_size, bitwidth, radix_base, num_iterations):
    """run MSB textanalysis"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_rendezvous_msb_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29700 + batch_size % 100)

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic, reset_millionaire_stats
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol

    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
    num_digits = config.num_digits
    is_alice = (rank == 0)

    results = []

    for iteration in range(num_iterations):
        # text OT protocol
        ot_protocol = setup_dealer_relu_dynamic(bitwidth=bitwidth, radix_base=radix_base)
        ot = get_ot_protocol()

        result = MSBBreakdown(
            batch_size=batch_size,
            bitwidth=bitwidth,
            radix_base=radix_base,
            num_digits=num_digits
        )

        # texttestdata
        if rank == 0:
            test_values = torch.randint(-1000, 1000, (batch_size,), dtype=torch.long)
        else:
            test_values = torch.zeros(batch_size, dtype=torch.long)

        share = test_values.clone()
        l = config.bitwidth
        config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=radix_base)

        total_start = time.perf_counter()

        # ========== Step 1: text ==========
        start = time.perf_counter()
        msb_local = (share >> (l - 1)) & 1
        cut_mask = (1 << (l - 1)) - 1
        low_bits = share & cut_mask
        comparison_rhs = (1 << (l - 1)) - 1
        if is_alice:
            input_value = low_bits
        else:
            input_value = comparison_rhs - low_bits
        result.local_preprocess_time = (time.perf_counter() - start) * 1000

        # ========== Step 2: Radix text ==========
        start = time.perf_counter()
        digits = extract_radix_digits(input_value, config_cmp)
        original_shape = share.shape
        if digits.dim() == 1:
            num_cmps = 1
            digits = digits.unsqueeze(1)
        else:
            num_cmps = digits[0].numel()
            digits = digits.reshape(num_digits, -1)
        if digits.is_cuda:
            digits = digits.cpu()
        result.radix_decompose_time = (time.perf_counter() - start) * 1000

        # ========== Step 3: OT textgenerate (Alice) / text (Bob) ==========
        start = time.perf_counter()
        if is_alice:
            cmp_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)
            eq_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)
            all_messages = batch_set_leaf_ot_messages(
                digits=digits.flatten().to(torch.long),
                N=config_cmp.beta_pow,
                cmp_masks=cmp_masks.flatten(),
                eq_masks=eq_masks.flatten(),
                greater_than=True
            )
        else:
            choices = digits.flatten()
            cmp_masks = None
            eq_masks = None
            all_messages = None
        result.ot_msg_gen_time = (time.perf_counter() - start) * 1000

        # ========== Step 4: OT communication ==========
        start = time.perf_counter()
        if is_alice:
            ot.batch_one_out_of_n_ot(
                sender_messages=all_messages,
                receiver_choices=None,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=True
            )
            leaf_res_cmp = cmp_masks
            leaf_res_eq = eq_masks
        else:
            ot_results = ot.batch_one_out_of_n_ot(
                sender_messages=None,
                receiver_choices=choices,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=False
            )
            leaf_res_cmp = ((ot_results >> 1) & 1).to(torch.uint8)
            leaf_res_eq = (ot_results & 1).to(torch.uint8)
            leaf_res_cmp = leaf_res_cmp.reshape(num_digits, num_cmps)
            leaf_res_eq = leaf_res_eq.reshape(num_digits, num_cmps)
        result.ot_comm_time = (time.perf_counter() - start) * 1000

        # ========== Step 5: AND text ==========
        start = time.perf_counter()
        wrap = and_tree_reduction(leaf_res_cmp, leaf_res_eq, config_cmp)
        result.and_tree_time = (time.perf_counter() - start) * 1000

        # ========== Step 6: text XOR ==========
        start = time.perf_counter()
        msb_local_flat = msb_local.flatten()
        wrap_flat = wrap.flatten()
        if msb_local_flat.is_cuda and not wrap_flat.is_cuda:
            wrap_flat = wrap_flat.to(msb_local_flat.device)
        elif wrap_flat.is_cuda and not msb_local_flat.is_cuda:
            msb_local_flat = msb_local_flat.to(wrap_flat.device)
        msb_result = (msb_local_flat.to(torch.long) ^ wrap_flat.to(torch.long))
        if original_shape:
            msb_result = msb_result.reshape(original_shape)
        result.final_xor_time = (time.perf_counter() - start) * 1000

        result.total_time = (time.perf_counter() - total_start) * 1000

        # computetext
        if result.total_time > 0:
            result.local_preprocess_pct = result.local_preprocess_time / result.total_time * 100
            result.radix_decompose_pct = result.radix_decompose_time / result.total_time * 100
            result.ot_msg_gen_pct = result.ot_msg_gen_time / result.total_time * 100
            result.ot_comm_pct = result.ot_comm_time / result.total_time * 100
            result.and_tree_pct = result.and_tree_time / result.total_time * 100
            result.final_xor_pct = result.final_xor_time / result.total_time * 100

        results.append(result)

    # computetextmean
    avg_result = MSBBreakdown(
        batch_size=batch_size,
        bitwidth=bitwidth,
        radix_base=radix_base,
        num_digits=num_digits
    )

    for field_name in ['local_preprocess_time', 'radix_decompose_time', 'ot_msg_gen_time',
                       'ot_comm_time', 'and_tree_time', 'final_xor_time', 'total_time']:
        values = [getattr(r, field_name) for r in results]
        setattr(avg_result, field_name, sum(values) / len(values))

    # textcomputetext
    if avg_result.total_time > 0:
        avg_result.local_preprocess_pct = avg_result.local_preprocess_time / avg_result.total_time * 100
        avg_result.radix_decompose_pct = avg_result.radix_decompose_time / avg_result.total_time * 100
        avg_result.ot_msg_gen_pct = avg_result.ot_msg_gen_time / avg_result.total_time * 100
        avg_result.ot_comm_pct = avg_result.ot_comm_time / avg_result.total_time * 100
        avg_result.and_tree_pct = avg_result.and_tree_time / avg_result.total_time * 100
        avg_result.final_xor_pct = avg_result.final_xor_time / avg_result.total_time * 100

    result_queue.put((rank, asdict(avg_result)))


def run_single_test(batch_size, bitwidth=64, radix_base=4, num_iterations=5):
    """runtexttestconfiguration"""
    rendezvous_file = f"/tmp/crypten_rendezvous_msb_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=run_msb_breakdown,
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
    print("MSB computetextdetailed analysis")
    print("=" * 80)

    bitwidth = 64
    radix_base = 4
    batch_sizes = [100, 1000, 5000, 10000]
    num_iterations = 5

    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)

    print(f"\nconfiguration: bitwidth={bitwidth}, radix_base={radix_base}, num_digits={config.num_digits}")

    all_results = []

    for batch_size in batch_sizes:
        print(f"\n{'='*80}")
        print(f"Batch Size: {batch_size}")
        print("=" * 80)

        results = run_single_test(batch_size, bitwidth, radix_base, num_iterations)

        if 0 in results:
            r = results[0]
            all_results.append(r)

            print(f"\n📊 MSB text (textmean, {num_iterations} text):")
            print("-" * 70)

            steps = [
                ("1. text (MSB/textbit)", r['local_preprocess_time'], r['local_preprocess_pct']),
                ("2. Radix text", r['radix_decompose_time'], r['radix_decompose_pct']),
                ("3. OT textgenerate", r['ot_msg_gen_time'], r['ot_msg_gen_pct']),
                ("4. OT communication", r['ot_comm_time'], r['ot_comm_pct']),
                ("5. AND text", r['and_tree_time'], r['and_tree_pct']),
                ("6. text XOR", r['final_xor_time'], r['final_xor_pct']),
            ]

            for name, time_ms, pct in steps:
                bar_len = int(pct / 2)
                bar = "█" * bar_len + "░" * (50 - bar_len)
                print(f"  {name:30s} {time_ms:8.3f} ms  [{bar}] {pct:5.1f}%")

            print(f"\n  {'total':30s} {r['total_time']:8.3f} ms")

            # computeoptimizationtext
            compute_time = r['local_preprocess_time'] + r['radix_decompose_time'] + r['ot_msg_gen_time'] + r['final_xor_time']
            comm_time = r['ot_comm_time'] + r['and_tree_time']

            print(f"\n📈 overhead categories:")
            print(f"  textcomputetext: {compute_time:.3f} ms ({compute_time/r['total_time']*100:.1f}%)")
            print(f"  communication+text: {comm_time:.3f} ms ({comm_time/r['total_time']*100:.1f}%)")
        else:
            print("  testfailed")

    # summary table
    print(f"\n\n{'='*80}")
    print("summary table (textbit: ms)")
    print("=" * 80)

    print(f"\n{'Batch':>8} {'text':>10} {'Radix':>10} {'OTtext':>10} {'OTcommunication':>10} {'ANDtext':>10} {'XOR':>10} {'total':>10}")
    print("-" * 90)

    for r in all_results:
        print(f"{r['batch_size']:>8} {r['local_preprocess_time']:>9.3f} {r['radix_decompose_time']:>9.3f} "
              f"{r['ot_msg_gen_time']:>9.3f} {r['ot_comm_time']:>9.3f} {r['and_tree_time']:>9.3f} "
              f"{r['final_xor_time']:>9.3f} {r['total_time']:>9.3f}")

    # optimizationtext
    print(f"\n\n{'='*80}")
    print("🎯 optimizationtext")
    print("=" * 80)

    if all_results:
        # textbottleneck
        r = all_results[-1]  # text batch size textresult
        bottlenecks = [
            ('OT communication', r['ot_comm_pct'], r['ot_comm_time']),
            ('AND text', r['and_tree_pct'], r['and_tree_time']),
            ('OT textgenerate', r['ot_msg_gen_pct'], r['ot_msg_gen_time']),
            ('Radix text', r['radix_decompose_pct'], r['radix_decompose_time']),
        ]
        bottlenecks.sort(key=lambda x: x[1], reverse=True)

        print(f"\ntext (batch_size={r['batch_size']}):")
        for i, (name, pct, time_ms) in enumerate(bottlenecks, 1):
            priority = "🔴 text" if pct > 30 else ("🟡 text" if pct > 10 else "🟢 text")
            print(f"  {i}. {name}: {pct:.1f}% ({time_ms:.3f} ms) - optimizationtext: {priority}")

        print(f"\ntextoptimizationtext:")
        print(f"  1. OT communicationoptimization:")
        print(f"     - text OT Extension text OT text")
        print(f"     - textcommunicationtext")
        print(f"  2. AND textoptimization:")
        print(f"     - textcompute AND text,textcompute")
        print(f"     - text Turbo AND text(textcommunication)")
        print(f"  3. OT textgenerateoptimization:")
        print(f"     - text SIMD text")
        print(f"     - textgeneratetext OT text")

    # save results
    output_file = "./SHAFT/msb_breakdown_detailed.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nresulttextsavetext: {output_file}")

    print("\n" + "=" * 80)
    print("testcomplete")
    print("=" * 80)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
