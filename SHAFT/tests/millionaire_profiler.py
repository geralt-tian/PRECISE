#!/usr/bin/env python3
"""
Millionaire ReLU textbottleneckanalysis

texttesttext:
1. millionaire_msb() - MSB compute
   - Radix text
   - OT textgenerate (ALICE)
   - OT communication
   - AND text
2. B2A text
3. text
"""

import torch
import time
import sys
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, './SHAFT')

N_ELEMENTS = 10000
N_TRIALS = 3


def profile_millionaire_components():
    """analysis Millionaire ReLU text"""
    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg
    from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic, reset_millionaire_stats
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
    from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()
    is_alice = (rank == 0)

    print(f"\n[Party {rank}] Millionaire ReLU textbottleneckanalysis")
    print(f"[Party {rank}] testtext: {N_ELEMENTS} text, {N_TRIALS} text")
    print(f"[Party {rank}] configuration: bitwidth=64, radix_base=4")

    # text
    cfg.functions.relu_method = "millionaire"
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    ot = get_ot_protocol()

    config = MillionaireConfig(bitwidth=64, radix_base=4)
    config_cmp = MillionaireConfig(bitwidth=63, radix_base=4)

    # createtestdata
    x = torch.randn(N_ELEMENTS)
    x_enc = crypten.cryptensor(x)
    arith_tensor = x_enc._tensor

    # warmup
    for _ in range(2):
        reset_millionaire_stats()
        _ = x_enc.relu()

    # text
    timings = {
        'total_relu': [],
        'millionaire_msb': [],
        'radix_decompose': [],
        'ot_message_gen': [],
        'ot_communication': [],
        'and_tree': [],
        'b2a_convert': [],
        'multiplication': [],
        'other': [],
    }

    comm_stats = {
        'ot_bytes': [],
        'and_bytes': [],
        'b2a_bytes': [],
        'mul_bytes': [],
    }

    print(f"\n[Party {rank}] " + "=" * 60)
    print(f"[Party {rank}] starttextanalysis...")
    print(f"[Party {rank}] " + "=" * 60)

    for trial in range(N_TRIALS):
        reset_millionaire_stats()
        comm.get().reset_communication_stats()

        # ============ text ReLU text ============
        t_total_start = time.perf_counter()

        # ============ Step 1: MSB computestart ============
        t_msb_start = time.perf_counter()

        share = arith_tensor.share
        l = config.bitwidth

        # 1.1 text
        msb_local = (share >> (l - 1)) & 1
        cut_mask = (1 << (l - 1)) - 1
        low_bits = share & cut_mask

        comparison_rhs = (1 << (l - 1)) - 1
        if is_alice:
            input_value = low_bits
        else:
            input_value = comparison_rhs - low_bits

        # 1.2 Radix text
        t_radix_start = time.perf_counter()
        digits = extract_radix_digits(input_value, config_cmp)
        num_digits = config_cmp.num_digits
        original_shape = share.shape

        if digits.dim() == 1:
            num_cmps = 1
            digits = digits.unsqueeze(1)
        else:
            num_cmps = digits[0].numel()
            digits = digits.reshape(num_digits, -1)

        t_radix_end = time.perf_counter()
        timings['radix_decompose'].append(t_radix_end - t_radix_start)

        # 1.3 OT textgenerate + communication
        comm.get().reset_communication_stats()

        t_ot_gen_start = time.perf_counter()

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
            t_ot_gen_end = time.perf_counter()
            timings['ot_message_gen'].append(t_ot_gen_end - t_ot_gen_start)

            t_ot_comm_start = time.perf_counter()
            ot.batch_one_out_of_n_ot(
                sender_messages=all_messages,
                receiver_choices=None,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=True
            )
            t_ot_comm_end = time.perf_counter()

            leaf_res_cmp = cmp_masks
            leaf_res_eq = eq_masks
        else:
            t_ot_gen_end = time.perf_counter()
            timings['ot_message_gen'].append(t_ot_gen_end - t_ot_gen_start)

            choices = digits.flatten()

            t_ot_comm_start = time.perf_counter()
            ot_results = ot.batch_one_out_of_n_ot(
                sender_messages=None,
                receiver_choices=choices,
                N=config_cmp.beta_pow,
                msg_bits=2,
                is_sender=False
            )
            t_ot_comm_end = time.perf_counter()

            leaf_res_cmp = ((ot_results >> 1) & 1).to(torch.uint8).reshape(num_digits, num_cmps)
            leaf_res_eq = (ot_results & 1).to(torch.uint8).reshape(num_digits, num_cmps)

        timings['ot_communication'].append(t_ot_comm_end - t_ot_comm_start)
        ot_stats = comm.get().get_communication_stats()
        comm_stats['ot_bytes'].append(ot_stats.get('bytes', 0))

        # 1.4 AND text
        comm.get().reset_communication_stats()
        t_and_start = time.perf_counter()
        wrap = and_tree_reduction(leaf_res_cmp, leaf_res_eq, config_cmp)
        t_and_end = time.perf_counter()
        timings['and_tree'].append(t_and_end - t_and_start)
        and_stats = comm.get().get_communication_stats()
        comm_stats['and_bytes'].append(and_stats.get('bytes', 0))

        # 1.5 computetext MSB
        msb_local_flat = msb_local.flatten()
        wrap_flat = wrap.flatten() if wrap.dim() > 0 else wrap
        msb_result = (msb_local_flat.to(torch.long) ^ wrap_flat.to(torch.long))
        if original_shape:
            msb_result = msb_result.reshape(original_shape)

        t_msb_end = time.perf_counter()
        timings['millionaire_msb'].append(t_msb_end - t_msb_start)

        # ============ Step 2: B2A text ============
        comm.get().reset_communication_stats()
        t_b2a_start = time.perf_counter()

        msb_xor = ArithmeticSharedTensor.from_shares(msb_result, precision=0)
        msb_binary = BinarySharedTensor.from_shares(msb_xor.share, precision=0)
        msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1, precision=0)
        msb_arith_share = msb_arith.share

        t_b2a_end = time.perf_counter()
        timings['b2a_convert'].append(t_b2a_end - t_b2a_start)
        b2a_stats = comm.get().get_communication_stats()
        comm_stats['b2a_bytes'].append(b2a_stats.get('bytes', 0))

        # ============ Step 3: compute sign text ============
        comm.get().reset_communication_stats()
        t_mul_start = time.perf_counter()

        if rank == 0:
            one_share = torch.ones_like(msb_arith_share)
        else:
            one_share = torch.zeros_like(msb_arith_share)
        sign_share = one_share - msb_arith_share

        scale = x_enc.encoder.scale
        sign_scaled = sign_share * scale

        from crypten.mpc import MPCTensor
        sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
        sign_mpc.encoder = x_enc.encoder

        result = x_enc * sign_mpc

        t_mul_end = time.perf_counter()
        timings['multiplication'].append(t_mul_end - t_mul_start)
        mul_stats = comm.get().get_communication_stats()
        comm_stats['mul_bytes'].append(mul_stats.get('bytes', 0))

        t_total_end = time.perf_counter()
        timings['total_relu'].append(t_total_end - t_total_start)

        # computetext
        accounted = (timings['radix_decompose'][-1] + timings['ot_message_gen'][-1] +
                    timings['ot_communication'][-1] + timings['and_tree'][-1] +
                    timings['b2a_convert'][-1] + timings['multiplication'][-1])
        timings['other'].append(timings['total_relu'][-1] - accounted)

        if rank == 0:
            print(f"  Trial {trial+1}: total time {timings['total_relu'][-1]*1000:.3f} ms")

    # ============ text ============
    if rank == 0:
        print("\n" + "=" * 80)
        print("Millionaire ReLU textbottleneckanalysistext")
        print("=" * 80)
        print(f"testtext: {N_ELEMENTS} text, {N_TRIALS} text")
        print(f"configuration: bitwidth=64, radix_base=4, num_digits={config_cmp.num_digits}")
        print()

        # textanalysis
        print("-" * 80)
        print("textanalysis (text ReLU text)")
        print("-" * 80)
        print(f"{'text':<25} {'text(ms)':<12} {'text(%)':<10} {'text(ms)':<12} {'text(ms)':<12}")
        print("-" * 80)

        total_mean = sum(timings['total_relu']) / len(timings['total_relu']) * 1000

        for name, times in timings.items():
            if times:
                mean_ms = sum(times) / len(times) * 1000
                min_ms = min(times) * 1000
                max_ms = max(times) * 1000
                pct = mean_ms / total_mean * 100 if total_mean > 0 else 0
                display_name = {
                    'total_relu': 'total',
                    'millionaire_msb': 'MSB compute (text)',
                    'radix_decompose': '  Radix text',
                    'ot_message_gen': '  OT textgenerate',
                    'ot_communication': '  OT communication',
                    'and_tree': '  AND text',
                    'b2a_convert': 'B2A text',
                    'multiplication': 'text',
                    'other': 'text',
                }.get(name, name)
                print(f"{display_name:<25} {mean_ms:<12.3f} {pct:<10.1f} {min_ms:<12.3f} {max_ms:<12.3f}")

        # communicationanalysis
        print("\n" + "-" * 80)
        print("communicationtextanalysis (text ReLU text)")
        print("-" * 80)
        print(f"{'text':<25} {'text(KB)':<12} {'text(%)':<10}")
        print("-" * 80)

        total_bytes = 0
        for name, bytes_list in comm_stats.items():
            if bytes_list:
                total_bytes += sum(bytes_list) / len(bytes_list)

        for name, bytes_list in comm_stats.items():
            if bytes_list:
                mean_bytes = sum(bytes_list) / len(bytes_list)
                mean_kb = mean_bytes / 1024
                pct = mean_bytes / total_bytes * 100 if total_bytes > 0 else 0
                display_name = {
                    'ot_bytes': 'OT communication',
                    'and_bytes': 'AND textcommunication',
                    'b2a_bytes': 'B2A textcommunication',
                    'mul_bytes': 'textcommunication',
                }.get(name, name)
                print(f"{display_name:<25} {mean_kb:<12.2f} {pct:<10.1f}")

        print(f"{'total':<25} {total_bytes/1024:<12.2f} {'100.0':<10}")

        # bottleneckanalysis
        print("\n" + "=" * 80)
        print("bottleneckanalysistextoptimizationtext")
        print("=" * 80)

        # text
        time_breakdown = []
        for name in ['radix_decompose', 'ot_message_gen', 'ot_communication', 'and_tree', 'b2a_convert', 'multiplication', 'other']:
            if timings[name]:
                mean_ms = sum(timings[name]) / len(timings[name]) * 1000
                time_breakdown.append((name, mean_ms))

        time_breakdown.sort(key=lambda x: x[1], reverse=True)

        print("\ntextbottleneck (text):")
        for i, (name, ms) in enumerate(time_breakdown[:3], 1):
            pct = ms / total_mean * 100
            display_name = {
                'radix_decompose': 'Radix text',
                'ot_message_gen': 'OT textgenerate',
                'ot_communication': 'OT communication',
                'and_tree': 'AND text',
                'b2a_convert': 'B2A text',
                'multiplication': 'text',
                'other': 'text',
            }.get(name, name)
            print(f"  {i}. {display_name}: {ms:.3f} ms ({pct:.1f}%)")

        print("\noptimizationtext:")
        if time_breakdown[0][0] == 'b2a_convert':
            print("  - B2A textbottleneck,text Dealer textgenerate B2A text")
            print("  - text B2A optimization")
        if time_breakdown[0][0] == 'ot_communication':
            print("  - OT communicationtextbottleneck,text:")
            print("    * textlargertext radix_base text OT text")
            print("    * text SIMD OT text")
        if time_breakdown[0][0] == 'and_tree':
            print("  - AND textbottleneck,textcompute AND triples")
        if time_breakdown[0][0] == 'multiplication':
            print("  - textbottleneck,text Dealer textgenerate Beaver triples")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Millionaire ReLU textbottleneckanalysis')
    parser.add_argument('--n-elements', type=int, default=10000, help='testtext')
    parser.add_argument('--n-trials', type=int, default=3, help='testtext')

    args = parser.parse_args()

    global N_ELEMENTS, N_TRIALS
    N_ELEMENTS = args.n_elements
    N_TRIALS = args.n_trials

    print("=" * 80)
    print("Millionaire ReLU textbottleneckanalysis")
    print("=" * 80)

    import crypten.mpc as mpc
    decorated_worker = mpc.run_multiprocess(world_size=2)(profile_millionaire_components)
    decorated_worker()


if __name__ == "__main__":
    main()
