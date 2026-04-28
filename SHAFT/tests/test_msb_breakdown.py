#!/usr/bin/env python3
"""
Millionaire MSB texttime breakdown
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc.primitives.millionaire import Dealer, setup_dealer_relu
from crypten.mpc.primitives.millionaire.config import MillionaireConfig
from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, batch_set_leaf_ot_messages
from crypten.mpc.primitives.millionaire.and_tree import and_tree_reduction
from crypten.mpc.primitives import ArithmeticSharedTensor
from multiprocess_launcher import MultiProcessLauncher


def run():
    party = comm.get().get_rank()
    batch_size = 10000
    bitwidth = 64
    radix_base = 4

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    # generatetext
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1
    setup_dealer_relu(mat, bitwidth, radix_base)

    # createtext
    x = crypten.cryptensor(x_plain)
    share = x._tensor.share
    l = bitwidth
    is_alice = (party == 0)

    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
    ot = get_ot_protocol()

    # ===== textstagetext =====

    # 1. text
    comm.get().barrier()
    start = time.time()

    msb_local = (share >> (l - 1)) & 1
    cut_mask = (1 << (l - 1)) - 1
    low_bits = share & cut_mask
    comparison_rhs = (1 << (l - 1)) - 1

    if is_alice:
        input_value = low_bits
    else:
        input_value = comparison_rhs - low_bits

    config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=radix_base)
    digits = extract_radix_digits(input_value, config_cmp)
    num_digits = config_cmp.num_digits

    original_shape = share.shape
    if digits.dim() == 1:
        num_cmps = 1
        digits = digits.unsqueeze(1)
    else:
        num_cmps = digits[0].numel()
        digits = digits.reshape(num_digits, -1)

    preprocess_time = time.time() - start

    comm.get().barrier()

    # 2. OT textgenerate (ALICE) / text (BOB)
    crypten.reset_communication_stats()
    start = time.time()

    if is_alice:
        cmp_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8, device=share.device)
        eq_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8, device=share.device)

        all_messages = batch_set_leaf_ot_messages(
            digits=digits.flatten().to(torch.long),
            N=config_cmp.beta_pow,
            cmp_masks=cmp_masks.flatten(),
            eq_masks=eq_masks.flatten(),
            greater_than=True
        )
    else:
        choices = digits.flatten().to(share.device)

    ot_prep_time = time.time() - start

    comm.get().barrier()

    # 3. OT text
    crypten.reset_communication_stats()
    start = time.time()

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

    ot_time = time.time() - start
    ot_stats = crypten.get_communication_stats()

    comm.get().barrier()

    # 4. AND text
    crypten.reset_communication_stats()
    start = time.time()
    wrap = and_tree_reduction(leaf_res_cmp, leaf_res_eq, config_cmp)
    and_tree_time = time.time() - start
    and_tree_stats = crypten.get_communication_stats()

    comm.get().barrier()

    # 5. text MSB compute
    start = time.time()
    msb_local_flat = msb_local.flatten() if msb_local.dim() > 0 else msb_local
    wrap_flat = wrap.flatten() if wrap.dim() > 0 else wrap
    msb_result = (msb_local_flat.to(torch.long) ^ wrap_flat.to(torch.long))
    final_time = time.time() - start

    # ===== outputresult =====
    if party == 0:
        total_time = preprocess_time + ot_prep_time + ot_time + and_tree_time + final_time
        print("=" * 60)
        print(f"Millionaire MSB time breakdown (batch={batch_size})")
        print("=" * 60)

        print(f"\n1. text (bittext,radixtext):")
        print(f"   text: {preprocess_time*1000:.2f} ms ({preprocess_time/total_time*100:.1f}%)")

        print(f"\n2. OT textgenerate/text:")
        print(f"   text: {ot_prep_time*1000:.2f} ms ({ot_prep_time/total_time*100:.1f}%)")

        print(f"\n3. OT text:")
        print(f"   text: {ot_time*1000:.2f} ms ({ot_time/total_time*100:.1f}%)")
        print(f"   communication: {ot_stats['bytes']/1024:.2f} KB, {ot_stats['rounds']} text")

        print(f"\n4. AND text:")
        print(f"   text: {and_tree_time*1000:.2f} ms ({and_tree_time/total_time*100:.1f}%)")
        print(f"   communication: {and_tree_stats['bytes']/1024:.2f} KB, {and_tree_stats['rounds']} text")

        print(f"\n5. text MSB XOR:")
        print(f"   text: {final_time*1000:.2f} ms ({final_time/total_time*100:.1f}%)")

        print(f"\ntotal: {total_time*1000:.2f} ms")
        print("=" * 60)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
