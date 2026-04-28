#!/usr/bin/env python3
"""
text Leaf OT textresult
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def trace_leaf_ot(rank, world_size, dealer_materials, result_queue, test_case):
    """text Leaf OT text"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_ot_trace"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29524"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol, get_ot_protocol
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, set_leaf_ot_messages

    crypten.init()

    x_val, y_val, bitwidth = test_case

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)
    protocol.reset_indices()

    results = {'rank': rank}

    # ========== createsecret sharing ==========
    if rank == 0:
        x_share = torch.tensor([x_val], dtype=torch.long)
        y_share = torch.tensor([y_val], dtype=torch.long)
    else:
        x_share = torch.zeros(1, dtype=torch.long)
        y_share = torch.zeros(1, dtype=torch.long)

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # ========== computetext ==========
    diff = x - y
    msb_bitwidth = bitwidth + 1  # textcomparison

    results['diff_share'] = diff.share.item()
    results['diff_share_hex'] = hex(diff.share.item() & 0xFFFFFFFFFFFFFFFF)

    # verifytext
    diff_revealed = comm.get().all_reduce(diff.share.clone())
    results['diff_revealed'] = diff_revealed.item()
    results['diff_revealed_hex'] = hex(diff_revealed.item() & 0xFFFFFFFFFFFFFFFF)

    # ========== MSB text ==========
    config = MillionaireConfig(bitwidth=msb_bitwidth, radix_base=4)
    l = config.bitwidth
    share = diff.share

    results['l'] = l
    results['share_raw'] = share.item()
    results['share_hex'] = hex(share.item() & 0xFFFFFFFFFFFFFFFF)

    # text MSB textbit
    msb_local = (share >> (l - 1)) & 1
    cut_mask = (1 << (l - 1)) - 1
    low_bits = share & cut_mask

    results['msb_local'] = msb_local.item()
    results['cut_mask'] = cut_mask
    results['cut_mask_hex'] = hex(cut_mask)
    results['low_bits'] = low_bits.item()
    results['low_bits_hex'] = hex(low_bits.item())

    # ========== inputtext ==========
    comparison_rhs = (1 << (l - 1)) - 1
    is_alice = (rank == 0)

    if is_alice:
        input_value = low_bits
    else:
        input_value = comparison_rhs - low_bits

    results['comparison_rhs'] = comparison_rhs
    results['input_value'] = input_value.item()
    results['input_value_hex'] = hex(input_value.item())

    # ========== Radix text ==========
    config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=4)
    digits = extract_radix_digits(input_value, config_cmp)

    results['num_digits'] = config_cmp.num_digits
    results['beta_pow'] = config_cmp.beta_pow
    results['digits'] = digits.flatten().tolist()

    # ========== Leaf OT text ==========
    ot = get_ot_protocol()
    num_digits = config_cmp.num_digits

    if digits.dim() == 1:
        num_cmps = 1
        digits = digits.unsqueeze(1)
    else:
        num_cmps = digits[0].numel()
        digits = digits.reshape(num_digits, -1)

    if is_alice:
        # ALICE: generate OT text
        cmp_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)
        eq_masks = torch.randint(0, 2, (num_digits, num_cmps), dtype=torch.uint8)

        results['cmp_masks'] = cmp_masks.flatten().tolist()
        results['eq_masks'] = eq_masks.flatten().tolist()

        # generate OT text
        all_messages = []
        messages_detail = []
        for d in range(num_digits):
            for c in range(num_cmps):
                digit_val = digits[d, c].item()
                msg = set_leaf_ot_messages(
                    digit=digit_val,
                    N=config_cmp.beta_pow,
                    mask_cmp=cmp_masks[d, c].item(),
                    mask_eq=eq_masks[d, c].item(),
                    greater_than=True,
                    include_eq=True
                )
                all_messages.append(msg)
                messages_detail.append({
                    'digit': d,
                    'digit_val': digit_val,
                    'mask_cmp': cmp_masks[d, c].item(),
                    'mask_eq': eq_masks[d, c].item(),
                    'messages': msg.tolist()
                })

        results['ot_messages_detail'] = messages_detail

        all_messages = torch.stack(all_messages)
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
        # BOB: text digits text
        choices = digits.flatten()
        results['ot_choices'] = choices.tolist()

        ot_results = ot.batch_one_out_of_n_ot(
            sender_messages=None,
            receiver_choices=choices,
            N=config_cmp.beta_pow,
            msg_bits=2,
            is_sender=False
        )

        results['ot_results_raw'] = ot_results.tolist()

        leaf_res_cmp = ((ot_results >> 1) & 1).to(torch.uint8)
        leaf_res_eq = (ot_results & 1).to(torch.uint8)
        leaf_res_cmp = leaf_res_cmp.reshape(num_digits, num_cmps)
        leaf_res_eq = leaf_res_eq.reshape(num_digits, num_cmps)

    results['leaf_res_cmp'] = leaf_res_cmp.flatten().tolist()
    results['leaf_res_eq'] = leaf_res_eq.flatten().tolist()

    result_queue.put(results)


def run_trace(x_val, y_val, bitwidth):
    """runtext"""
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth + 1, 4, 20)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_ot_trace"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    test_case = (x_val, y_val, bitwidth)

    processes = []
    for rank in range(2):
        p = Process(target=trace_leaf_ot, args=(rank, 2, dealer_materials, result_queue, test_case))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    results = {}
    while not result_queue.empty():
        r = result_queue.get()
        results[r['rank']] = r

    return results


def print_trace(results, x_val, y_val, bitwidth):
    """textresult"""
    r0 = results.get(0, {})
    r1 = results.get(1, {})

    print("\n" + "=" * 80)
    print(f"Leaf OT text: {x_val} vs {y_val} ({bitwidth}bittext)")
    print("=" * 80)

    print("\n[1. textcompute]")
    print(f"  P0 diff_share = {r0.get('diff_share')} ({r0.get('diff_share_hex')})")
    print(f"  P1 diff_share = {r1.get('diff_share')} ({r1.get('diff_share_hex')})")
    print(f"  text diff = {r0.get('diff_revealed')} ({r0.get('diff_revealed_hex')})")
    print(f"  expected diff = {x_val} - {y_val} = {x_val - y_val}")

    # text:text64bittext,text
    expected_diff = (x_val - y_val) % (2**64)
    print(f"  expected diff (64bittext) = {expected_diff} ({hex(expected_diff)})")

    print("\n[2. MSB text]")
    print(f"  MSB bittext l = {r0.get('l')}")
    print(f"  cut_mask = {r0.get('cut_mask')} ({r0.get('cut_mask_hex')})")
    print(f"  ")
    print(f"  P0: share = {r0.get('share_raw')} ({r0.get('share_hex')})")
    print(f"      msb_local = {r0.get('msb_local')}")
    print(f"      low_bits = {r0.get('low_bits')} ({r0.get('low_bits_hex')})")
    print(f"  ")
    print(f"  P1: share = {r1.get('share_raw')} ({r1.get('share_hex')})")
    print(f"      msb_local = {r1.get('msb_local')}")
    print(f"      low_bits = {r1.get('low_bits')} ({r1.get('low_bits_hex')})")

    print("\n[3. inputtext]")
    print(f"  comparison_rhs = 2^({r0.get('l')}-1) - 1 = {r0.get('comparison_rhs')}")
    print(f"  P0 (ALICE): input_value = low_bits = {r0.get('input_value')} ({r0.get('input_value_hex')})")
    print(f"  P1 (BOB):   input_value = {r0.get('comparison_rhs')} - {r1.get('low_bits')} = {r1.get('input_value')} ({r1.get('input_value_hex')})")

    print("\n[4. Radix text]")
    print(f"  num_digits = {r0.get('num_digits')}")
    print(f"  beta_pow (N) = {r0.get('beta_pow')}")
    print(f"  P0 digits = {r0.get('digits')}")
    print(f"  P1 digits = {r1.get('digits')}")

    print("\n[5. Leaf OT text]")

    if 'ot_messages_detail' in r0:
        print("\n  ALICE (Sender) generatetext OT text:")
        print(f"  cmp_masks = {r0.get('cmp_masks')}")
        print(f"  eq_masks = {r0.get('eq_masks')}")
        for detail in r0.get('ot_messages_detail', []):
            print(f"\n  Digit {detail['digit']}: digit_val={detail['digit_val']}, mask_cmp={detail['mask_cmp']}, mask_eq={detail['mask_eq']}")
            print(f"    text (N={len(detail['messages'])}): {detail['messages']}")
            # text
            print(f"    text:")
            for i, msg in enumerate(detail['messages']):
                cmp_bit = (msg >> 1) & 1
                eq_bit = msg & 1
                raw_cmp = cmp_bit ^ detail['mask_cmp']
                raw_eq = eq_bit ^ detail['mask_eq']
                print(f"      msg[{i:2d}] = {msg:02b} -> cmp={cmp_bit}(raw:{raw_cmp}={detail['digit_val']}>{i}), eq={eq_bit}(raw:{raw_eq}={detail['digit_val']}=={i})")

    if 'ot_choices' in r1:
        print(f"\n  BOB (Receiver) text:")
        print(f"  choices = {r1.get('ot_choices')}")
        print(f"  OT result (raw) = {r1.get('ot_results_raw')}")

    print("\n[6. Leaf OT result]")
    print(f"  P0 leaf_res_cmp = {r0.get('leaf_res_cmp')}")
    print(f"  P0 leaf_res_eq  = {r0.get('leaf_res_eq')}")
    print(f"  P1 leaf_res_cmp = {r1.get('leaf_res_cmp')}")
    print(f"  P1 leaf_res_eq  = {r1.get('leaf_res_eq')}")

    # verify XOR result
    print("\n[7. verify Leaf OT result]")
    cmp0 = r0.get('leaf_res_cmp', [])
    cmp1 = r1.get('leaf_res_cmp', [])
    eq0 = r0.get('leaf_res_eq', [])
    eq1 = r1.get('leaf_res_eq', [])

    if cmp0 and cmp1:
        print("  cmp XOR result:")
        for i, (c0, c1) in enumerate(zip(cmp0, cmp1)):
            xor_result = c0 ^ c1
            # computeexpectedtext
            d0 = r0.get('digits', [])[i] if i < len(r0.get('digits', [])) else 0
            d1 = r1.get('digits', [])[i] if i < len(r1.get('digits', [])) else 0
            expected = 1 if d0 > d1 else 0
            print(f"    digit {i}: {c0} XOR {c1} = {xor_result}, expected (d0={d0} > d1={d1}) = {expected}, {'✓' if xor_result == expected else '✗'}")

        print("  eq XOR result:")
        for i, (e0, e1) in enumerate(zip(eq0, eq1)):
            xor_result = e0 ^ e1
            d0 = r0.get('digits', [])[i] if i < len(r0.get('digits', [])) else 0
            d1 = r1.get('digits', [])[i] if i < len(r1.get('digits', [])) else 0
            expected = 1 if d0 == d1 else 0
            print(f"    digit {i}: {e0} XOR {e1} = {xor_result}, expected (d0={d0} == d1={d1}) = {expected}, {'✓' if xor_result == expected else '✗'}")


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("Leaf OT text")
    print("=" * 80)

    # testtext
    test_cases = [
        (0, 255, 8),    # 0 < 255 (text)
        (100, 150, 8),  # 100 < 150
    ]

    for x, y, bw in test_cases:
        results = run_trace(x, y, bw)
        print_trace(results, x, y, bw)
        print("\n")


if __name__ == "__main__":
    main()
