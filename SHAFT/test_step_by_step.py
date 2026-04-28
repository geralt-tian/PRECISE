#!/usr/bin/env python3
"""
textverify Millionaire protocoltextresult
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def detailed_test(rank, world_size, dealer_materials, result_queue, test_case):
    """texttesttextcomparison,text"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_step_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29523"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.radix_decompose import extract_radix_digits, set_leaf_ot_messages

    crypten.init()

    x_val, y_val, bitwidth, unsigned = test_case

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)
    protocol.reset_indices()

    results = {
        'rank': rank,
        'x_val': x_val,
        'y_val': y_val,
        'bitwidth': bitwidth,
        'unsigned': unsigned,
    }

    # ========== Step 0: createsecret sharing ==========
    if rank == 0:
        x_share = torch.tensor([x_val], dtype=torch.long)
        y_share = torch.tensor([y_val], dtype=torch.long)
    else:
        x_share = torch.zeros(1, dtype=torch.long)
        y_share = torch.zeros(1, dtype=torch.long)

    results['x_share'] = x_share.item()
    results['y_share'] = y_share.item()

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # verifysecret sharing
    x_revealed = comm.get().all_reduce(x.share.clone())
    y_revealed = comm.get().all_reduce(y.share.clone())
    results['x_revealed'] = x_revealed.item()
    results['y_revealed'] = y_revealed.item()

    # ========== Step 1: computetext ==========
    if unsigned:
        diff = x - y
        msb_bitwidth = bitwidth + 1
        results['comparison_type'] = 'unsigned'
    else:
        # textcomparison:text
        party = comm.get().get_rank()
        offset = 1 << (bitwidth - 1)
        mask = (1 << bitwidth) - 1

        x_masked = x.share & mask
        y_masked = y.share & mask

        if party == 0:
            x_shifted = (x_masked + offset) & mask
            y_shifted = (y_masked + offset) & mask
        else:
            x_shifted = x_masked
            y_shifted = y_masked

        results['x_masked'] = x_masked.item()
        results['y_masked'] = y_masked.item()
        results['x_shifted'] = x_shifted.item()
        results['y_shifted'] = y_shifted.item()
        results['offset'] = offset

        x_shifted_tensor = ArithmeticSharedTensor.from_shares(x_shifted, precision=0)
        y_shifted_tensor = ArithmeticSharedTensor.from_shares(y_shifted, precision=0)

        # verifytext
        x_shifted_revealed = comm.get().all_reduce(x_shifted_tensor.share.clone())
        y_shifted_revealed = comm.get().all_reduce(y_shifted_tensor.share.clone())
        results['x_shifted_revealed'] = x_shifted_revealed.item()
        results['y_shifted_revealed'] = y_shifted_revealed.item()

        diff = x_shifted_tensor - y_shifted_tensor
        msb_bitwidth = bitwidth + 1
        results['comparison_type'] = 'signed'

    results['msb_bitwidth'] = msb_bitwidth

    # verifytext
    diff_revealed = comm.get().all_reduce(diff.share.clone())
    results['diff_share'] = diff.share.item()
    results['diff_revealed'] = diff_revealed.item()

    # ========== Step 2: MSB computetext ==========
    config = MillionaireConfig(bitwidth=msb_bitwidth, radix_base=4)
    l = config.bitwidth

    share = diff.share
    msb_local = (share >> (l - 1)) & 1
    cut_mask = (1 << (l - 1)) - 1
    low_bits = share & cut_mask

    results['l'] = l
    results['msb_local'] = msb_local.item()
    results['low_bits'] = low_bits.item()
    results['cut_mask'] = cut_mask

    # ========== Step 3: inputtext ==========
    comparison_rhs = (1 << (l - 1)) - 1
    is_alice = (rank == 0)

    if is_alice:
        input_value = low_bits
    else:
        input_value = comparison_rhs - low_bits

    results['comparison_rhs'] = comparison_rhs
    results['input_value'] = input_value.item()

    # ========== Step 4: Radix text ==========
    config_cmp = MillionaireConfig(bitwidth=l-1, radix_base=4)
    digits = extract_radix_digits(input_value, config_cmp)

    results['num_digits'] = config_cmp.num_digits
    results['digits'] = digits.flatten().tolist()

    # ========== Step 5: Leaf OT (text) ==========
    # text,text OT
    results['beta_pow'] = config_cmp.beta_pow

    # ========== Step 6: textcomparison ==========
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    protocol.reset_indices()
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=unsigned)

    lt_share = lt_result.share.item()
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = (lt_all % 2).item()

    results['lt_share'] = lt_share
    results['lt_all'] = lt_all.item()
    results['lt_final'] = lt_final

    # computeexpectedtext
    if unsigned:
        expected = 1 if x_val < y_val else 0
    else:
        # text
        half = 1 << (bitwidth - 1)
        x_signed = x_val if x_val < half else x_val - (1 << bitwidth)
        y_signed = y_val if y_val < half else y_val - (1 << bitwidth)
        expected = 1 if x_signed < y_signed else 0
        results['x_signed'] = x_signed
        results['y_signed'] = y_signed

    results['expected'] = expected
    results['correct'] = (lt_final == expected)

    result_queue.put(results)


def run_detailed_test(x_val, y_val, bitwidth, unsigned):
    """runtexttest"""
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    # generatetext
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth + 1, 4, 20)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_step_test"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    test_case = (x_val, y_val, bitwidth, unsigned)

    processes = []
    for rank in range(2):
        p = Process(target=detailed_test, args=(rank, 2, dealer_materials, result_queue, test_case))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    # textresult
    results = {}
    while not result_queue.empty():
        r = result_queue.get()
        results[r['rank']] = r

    return results


def print_detailed_results(results):
    """textresult"""
    r0 = results.get(0, {})
    r1 = results.get(1, {})

    print("\n" + "=" * 80)
    print(f"test: {r0.get('x_val')} vs {r0.get('y_val')} ({r0.get('bitwidth')}bit, {'text' if r0.get('unsigned') else 'text'})")
    print("=" * 80)

    print("\n[Step 0: secret sharing]")
    print(f"  P0 text x_share = {r0.get('x_share')}, y_share = {r0.get('y_share')}")
    print(f"  P1 text x_share = {r1.get('x_share')}, y_share = {r1.get('y_share')}")
    print(f"  text: x = {r0.get('x_revealed')}, y = {r0.get('y_revealed')}")
    print(f"  verify: x == {r0.get('x_val')}? {r0.get('x_revealed') == r0.get('x_val')}")
    print(f"  verify: y == {r0.get('y_val')}? {r0.get('y_revealed') == r0.get('y_val')}")

    if not r0.get('unsigned'):
        print("\n[Step 1: text]")
        print(f"  offset = 2^({r0.get('bitwidth')}-1) = {r0.get('offset')}")
        print(f"  P0: x_masked={r0.get('x_masked')}, x_shifted={r0.get('x_shifted')}")
        print(f"  P0: y_masked={r0.get('y_masked')}, y_shifted={r0.get('y_shifted')}")
        print(f"  P1: x_masked={r1.get('x_masked')}, x_shifted={r1.get('x_shifted')}")
        print(f"  P1: y_masked={r1.get('y_masked')}, y_shifted={r1.get('y_shifted')}")
        print(f"  text: x_shifted = {r0.get('x_shifted_revealed')}")
        print(f"  text: y_shifted = {r0.get('y_shifted_revealed')}")

        # verifytext
        x_val = r0.get('x_val')
        y_val = r0.get('y_val')
        bitwidth = r0.get('bitwidth')
        offset = r0.get('offset')
        mask = (1 << bitwidth) - 1
        expected_x_shifted = (x_val + offset) & mask
        expected_y_shifted = (y_val + offset) & mask
        print(f"  expected: x_shifted = ({x_val} + {offset}) & {mask} = {expected_x_shifted}")
        print(f"  expected: y_shifted = ({y_val} + {offset}) & {mask} = {expected_y_shifted}")
        print(f"  verify: x_shifted correct? {r0.get('x_shifted_revealed') == expected_x_shifted}")
        print(f"  verify: y_shifted correct? {r0.get('y_shifted_revealed') == expected_y_shifted}")

    print("\n[Step 2: textcompute]")
    print(f"  P0 text diff_share = {r0.get('diff_share')}")
    print(f"  P1 text diff_share = {r1.get('diff_share')}")
    print(f"  text: diff = {r0.get('diff_revealed')}")

    if r0.get('unsigned'):
        expected_diff = (r0.get('x_val') - r0.get('y_val')) % (1 << 64)
    else:
        expected_diff = (r0.get('x_shifted_revealed') - r0.get('y_shifted_revealed')) % (1 << 64)
    print(f"  expected: diff = {expected_diff}")
    print(f"  verify: diff correct? {r0.get('diff_revealed') == expected_diff}")

    print("\n[Step 3: MSB text]")
    print(f"  MSB bittext l = {r0.get('l')}")
    print(f"  P0: msb_local = {r0.get('msb_local')}, low_bits = {r0.get('low_bits')}")
    print(f"  P1: msb_local = {r1.get('msb_local')}, low_bits = {r1.get('low_bits')}")

    # verify MSB text
    diff = r0.get('diff_revealed')
    l = r0.get('l')
    expected_msb = (diff >> (l - 1)) & 1
    expected_low = diff & ((1 << (l - 1)) - 1)
    print(f"  expected: MSB(diff) = {expected_msb}, low(diff) = {expected_low}")
    print(f"  verify: msb_local XOR = {r0.get('msb_local') ^ r1.get('msb_local')}, expected = {expected_msb}")

    print("\n[Step 4: inputtext]")
    print(f"  comparison_rhs = 2^({l}-1) - 1 = {r0.get('comparison_rhs')}")
    print(f"  P0 (ALICE): input_value = low_bits = {r0.get('input_value')}")
    print(f"  P1 (BOB):   input_value = {r0.get('comparison_rhs')} - low_bits = {r1.get('input_value')}")

    # verify wrap text
    low_A = r0.get('low_bits')
    low_B = r1.get('low_bits')
    wrap_condition = low_A + low_B >= (1 << (l - 1))
    wrap_expected = 1 if wrap_condition else 0
    print(f"  wrap text: low_A + low_B = {low_A} + {low_B} = {low_A + low_B}")
    print(f"  wrap text: >= 2^({l}-1) = {1 << (l-1)}? {wrap_condition}")
    print(f"  expected wrap = {wrap_expected}")

    print("\n[Step 5: Radix text]")
    print(f"  num_digits = {r0.get('num_digits')}")
    print(f"  P0 digits = {r0.get('digits')}")
    print(f"  P1 digits = {r1.get('digits')}")

    print("\n[Step 6: textresult]")
    print(f"  P0 text lt_share = {r0.get('lt_share')}")
    print(f"  P1 text lt_share = {r1.get('lt_share')}")
    print(f"  lt_all = {r0.get('lt_all')}")
    print(f"  lt_final = lt_all % 2 = {r0.get('lt_final')}")

    # computeexpectedtext MSB
    final_msb_expected = (r0.get('msb_local') ^ r1.get('msb_local') ^ wrap_expected) % 2
    print(f"\n[verify MSB text]")
    print(f"  MSB = msb_A XOR msb_B XOR wrap")
    print(f"      = {r0.get('msb_local')} XOR {r1.get('msb_local')} XOR {wrap_expected}")
    print(f"      = {final_msb_expected}")

    print(f"\n[textverify]")
    if not r0.get('unsigned'):
        print(f"  text: x = {r0.get('x_signed')}, y = {r0.get('y_signed')}")
    print(f"  expected: {r0.get('x_val')} < {r0.get('y_val')} = {r0.get('expected')}")
    print(f"  text: {r0.get('lt_final')}")
    print(f"  correct: {'✓' if r0.get('correct') else '✗'}")


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("Millionaire protocoltextverify")
    print("=" * 80)

    # testtext
    test_cases = [
        # (x, y, bitwidth, unsigned)
        # texttest
        (0, 255, 8, True),      # text: 0 < 255
        (255, 0, 8, True),      # text: 255 > 0
        (100, 150, 8, True),    # text: 100 < 150

        # texttest
        (0, 255, 8, False),     # 0 < -1? No
        (255, 0, 8, False),     # -1 < 0? Yes
        (127, 128, 8, False),   # 127 < -128? No
        (128, 127, 8, False),   # -128 < 127? Yes
        (200, 100, 8, False),   # -56 < 100? Yes
    ]

    for x, y, bw, unsigned in test_cases:
        results = run_detailed_test(x, y, bw, unsigned)
        print_detailed_results(results)
        print("\n")


if __name__ == "__main__":
    main()
