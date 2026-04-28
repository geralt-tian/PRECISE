#!/usr/bin/env python3
"""
Millionaire ReLU textbottleneckanalysis

text:
1. textcomputetext (textcommunication)
2. communicationtext (text)
3. communicationtext
"""

import torch
import time
import sys
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, './SHAFT')

N_ELEMENTS = 10000
N_TRIALS = 3


def analyze_bottleneck():
    """analysistextbottleneck"""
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
    is_alice = (rank == 0)

    print(f"\n[Party {rank}] textbottleneckanalysis")
    print(f"[Party {rank}] testtext: {N_ELEMENTS} text")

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
    share = arith_tensor.share

    # warmup
    for _ in range(2):
        reset_millionaire_stats()
        _ = x_enc.relu()

    if rank == 0:
        print("\n" + "=" * 80)
        print("analysis 1: textcomputetext (textcommunication)")
        print("=" * 80)

    # ============ testtextcomputetext ============

    # 1. Radix text (textcompute)
    times_radix = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        l = config.bitwidth
        msb_local = (share >> (l - 1)) & 1
        cut_mask = (1 << (l - 1)) - 1
        low_bits = share & cut_mask
        comparison_rhs = (1 << (l - 1)) - 1
        input_value = low_bits if is_alice else comparison_rhs - low_bits
        digits = extract_radix_digits(input_value, config_cmp)
        t1 = time.perf_counter()
        times_radix.append((t1 - t0) * 1000)

    # 2. OT textgenerate (textcompute, text ALICE)
    num_digits = config_cmp.num_digits
    digits_flat = digits.flatten().to(torch.long) if digits.dim() > 1 else digits.to(torch.long)
    num_cmps = digits_flat.numel() // num_digits

    times_ot_gen = []
    if is_alice:
        for _ in range(N_TRIALS):
            cmp_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)
            eq_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)

            t0 = time.perf_counter()
            all_messages = batch_set_leaf_ot_messages(
                digits=digits_flat,
                N=config_cmp.beta_pow,
                cmp_masks=cmp_masks.flatten(),
                eq_masks=eq_masks.flatten(),
                greater_than=True
            )
            t1 = time.perf_counter()
            times_ot_gen.append((t1 - t0) * 1000)
    else:
        times_ot_gen = [0.0] * N_TRIALS

    # 3. bittext/text (textcompute)
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits

    test_data = torch.randint(0, 16, (N_ELEMENTS * 16,), dtype=torch.long)
    times_pack = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        packed = pack_bits_to_longs(test_data, 4)
        unpacked = unpack_longs_to_bits(packed, N_ELEMENTS * 16, 4)
        t1 = time.perf_counter()
        times_pack.append((t1 - t0) * 1000)

    # 4. AND textcomputetext (text,textcommunication)
    leaf_cmp = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)
    leaf_eq = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)

    times_and_local = []
    for _ in range(N_TRIALS):
        cmp = leaf_cmp.clone()
        eq = leaf_eq.clone()

        t0 = time.perf_counter()
        stride = 1
        while stride < num_digits:
            j_values = torch.arange(0, num_digits - stride, 2 * stride)
            if len(j_values) == 0:
                break
            # text XOR compute
            diff = cmp[j_values] ^ cmp[j_values + stride]
            # text AND result
            and_result = eq[j_values + stride] & diff
            eq_result = eq[j_values] & eq[j_values + stride]
            cmp[j_values] = cmp[j_values + stride] ^ and_result
            eq[j_values] = eq_result
            stride *= 2
        t1 = time.perf_counter()
        times_and_local.append((t1 - t0) * 1000)

    # 5. B2A textcompute
    test_binary = torch.randint(0, 2, (N_ELEMENTS,), dtype=torch.long)
    times_b2a_local = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        # text B2A textcompute
        binary_bits = torch.stack([test_binary >> i for i in range(1)])
        binary_bits = binary_bits & 1
        multiplier = torch.tensor([1], dtype=torch.long)
        t1 = time.perf_counter()
        times_b2a_local.append((t1 - t0) * 1000)

    # 6. textcompute
    test_a = torch.randn(N_ELEMENTS)
    test_b = torch.randn(N_ELEMENTS)
    times_mul_local = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        result = test_a * test_b
        t1 = time.perf_counter()
        times_mul_local.append((t1 - t0) * 1000)

    if rank == 0:
        print(f"\n{'text':<30} {'text(ms)':<15}")
        print("-" * 50)
        print(f"{'Radix text':<30} {sum(times_radix)/len(times_radix):.3f}")
        print(f"{'OT textgenerate (ALICE)':<30} {sum(times_ot_gen)/len(times_ot_gen):.3f}")
        print(f"{'bittext/text':<30} {sum(times_pack)/len(times_pack):.3f}")
        print(f"{'AND textcompute':<30} {sum(times_and_local)/len(times_and_local):.3f}")
        print(f"{'B2A textcompute':<30} {sum(times_b2a_local)/len(times_b2a_local):.3f}")
        print(f"{'textcompute':<30} {sum(times_mul_local)/len(times_mul_local):.3f}")

        total_local = (sum(times_radix) + sum(times_ot_gen) + sum(times_pack) +
                      sum(times_and_local) + sum(times_b2a_local) + sum(times_mul_local)) / N_TRIALS
        print(f"\n{'textcomputetotal':<30} {total_local:.3f}")

    # ============ testcommunicationtext ============
    if rank == 0:
        print("\n" + "=" * 80)
        print("analysis 2: communicationtexttest")
        print("=" * 80)

    # testtextcommunicationtext
    test_tensor = torch.zeros(1, dtype=torch.long)
    times_single_comm = []
    for _ in range(10):
        t0 = time.perf_counter()
        if rank == 0:
            comm.get().send(test_tensor, dst=1)
            comm.get().recv(test_tensor, src=1)
        else:
            comm.get().recv(test_tensor, src=0)
            comm.get().send(test_tensor, dst=0)
        t1 = time.perf_counter()
        times_single_comm.append((t1 - t0) * 1000)

    # testtextcommunicationtext
    test_tensor_large = torch.zeros(N_ELEMENTS, dtype=torch.long)
    times_batch_comm = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        if rank == 0:
            comm.get().send(test_tensor_large, dst=1)
            comm.get().recv(test_tensor_large, src=1)
        else:
            comm.get().recv(test_tensor_large, src=0)
            comm.get().send(test_tensor_large, dst=0)
        t1 = time.perf_counter()
        times_batch_comm.append((t1 - t0) * 1000)

    # test all_gather text
    times_allgather = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        _ = comm.get().all_gather(test_tensor_large)
        t1 = time.perf_counter()
        times_allgather.append((t1 - t0) * 1000)

    if rank == 0:
        print(f"\n{'communicationtext':<30} {'text(ms)':<15}")
        print("-" * 50)
        print(f"{'text (1 text)':<30} {sum(times_single_comm)/len(times_single_comm):.3f}")
        print(f"{'text ({N_ELEMENTS} text)':<30} {sum(times_batch_comm)/len(times_batch_comm):.3f}")
        print(f"{'all_gather ({N_ELEMENTS} text)':<30} {sum(times_allgather)/len(times_allgather):.3f}")

    # ============ analysiscommunicationtext ============
    if rank == 0:
        print("\n" + "=" * 80)
        print("analysis 3: Millionaire protocolcommunicationtext")
        print("=" * 80)

        num_and_layers = 0
        stride = 1
        while stride < num_digits:
            num_and_layers += 1
            stride *= 2

        print(f"\nconfiguration: bitwidth=64, radix_base=4")
        print(f"  num_digits = {num_digits}")
        print(f"  AND text = {num_and_layers}")
        print(f"\ncommunicationtextestimate:")
        print(f"  OT communication: 2 text (send + recv)")
        print(f"  AND text: {num_and_layers} text × 1 text = {num_and_layers} text")
        print(f"  B2A text: ~2 text")
        print(f"  text: ~2 text")
        print(f"  total: ~{2 + num_and_layers + 2 + 2} text")

        single_round_latency = sum(times_single_comm) / len(times_single_comm)
        estimated_comm_time = (2 + num_and_layers + 2 + 2) * single_round_latency
        print(f"\nestimatecommunicationtext: {(2 + num_and_layers + 2 + 2)} text × {single_round_latency:.3f} ms = {estimated_comm_time:.3f} ms")

    # ============ text ReLU text ============
    if rank == 0:
        print("\n" + "=" * 80)
        print("analysis 4: text Millionaire ReLU time breakdown")
        print("=" * 80)

    reset_millionaire_stats()
    comm.get().reset_communication_stats()

    # text ReLU
    times_full = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        y = x_enc.relu()
        t1 = time.perf_counter()
        times_full.append((t1 - t0) * 1000)

    stats = comm.get().get_communication_stats()

    if rank == 0:
        full_time = sum(times_full) / len(times_full)
        comm_bytes = stats.get('bytes', 0) / 1024
        comm_rounds = stats.get('rounds', 0)

        print(f"\ntext ReLU text: {full_time:.3f} ms")
        print(f"communicationtext: {comm_bytes:.2f} KB")
        print(f"communicationtext: {comm_rounds}")

        single_round_latency = sum(times_single_comm) / len(times_single_comm)
        estimated_comm_latency = comm_rounds * single_round_latency

        print(f"\ntime breakdownestimate:")
        print(f"  communicationtext ({comm_rounds} text × {single_round_latency:.3f} ms): ~{estimated_comm_latency:.3f} ms ({estimated_comm_latency/full_time*100:.1f}%)")
        print(f"  computetext: ~{full_time - estimated_comm_latency:.3f} ms ({(full_time - estimated_comm_latency)/full_time*100:.1f}%)")

        print("\n" + "=" * 80)
        print("text")
        print("=" * 80)
        print(f"""
textbottlenecktext **communicationtext**,text:
  - Millionaire protocoltext {comm_rounds} textcommunication
  - textcommunicationtext ~{single_round_latency:.3f} ms (textcommunication)
  - text: {comm_rounds} × {single_round_latency:.3f} = {estimated_comm_latency:.3f} ms

comparisontext ReLU:
  - communicationtextlarger (22 MB vs 6.6 MB)
  - textcommunicationtext (~45 text vs Millionaire)
  - text ReLU textcommunication

optimizationtext:
  1. textcommunicationtext (text radix_base)
  2. textcommunicationtext
  3. textcommunicationtext
""")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-elements', type=int, default=10000)
    parser.add_argument('--n-trials', type=int, default=3)
    args = parser.parse_args()

    global N_ELEMENTS, N_TRIALS
    N_ELEMENTS = args.n_elements
    N_TRIALS = args.n_trials

    print("=" * 80)
    print("Millionaire ReLU textbottleneckanalysis")
    print("=" * 80)

    import crypten.mpc as mpc
    decorated = mpc.run_multiprocess(world_size=2)(analyze_bottleneck)
    decorated()


if __name__ == "__main__":
    main()
