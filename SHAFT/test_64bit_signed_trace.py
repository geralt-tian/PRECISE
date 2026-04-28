#!/usr/bin/env python3
"""
64bittextcomparisonprotocoltext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def trace_64bit_signed(rank, world_size, dealer_materials, result_queue, test_case):
    """text64bittextcomparisontext"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_64bit_trace"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29525"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()

    x_val, y_val, bitwidth, precision = test_case

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)
    protocol.reset_indices()

    results = {
        'rank': rank,
        'x_val': x_val,
        'y_val': y_val,
        'bitwidth': bitwidth,
        'precision': precision,
    }

    # ========== createsecret sharing ==========
    # text:text * 2^precision
    x_fixed = int(x_val * (1 << precision)) if isinstance(x_val, float) else x_val
    y_fixed = int(y_val * (1 << precision)) if isinstance(y_val, float) else y_val

    results['x_fixed'] = x_fixed
    results['y_fixed'] = y_fixed
    results['x_fixed_hex'] = hex(x_fixed & ((1 << 64) - 1))
    results['y_fixed_hex'] = hex(y_fixed & ((1 << 64) - 1))

    if rank == 0:
        x_share = torch.tensor([x_fixed], dtype=torch.long)
        y_share = torch.tensor([y_fixed], dtype=torch.long)
    else:
        x_share = torch.zeros(1, dtype=torch.long)
        y_share = torch.zeros(1, dtype=torch.long)

    results['x_share'] = x_share.item()
    results['y_share'] = y_share.item()
    results['x_share_hex'] = hex(x_share.item() & ((1 << 64) - 1))
    results['y_share_hex'] = hex(y_share.item() & ((1 << 64) - 1))

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # verifysecret sharing
    x_revealed = comm.get().all_reduce(x.share.clone())
    y_revealed = comm.get().all_reduce(y.share.clone())
    results['x_revealed'] = x_revealed.item()
    results['y_revealed'] = y_revealed.item()
    results['x_revealed_hex'] = hex(x_revealed.item() & ((1 << 64) - 1))
    results['y_revealed_hex'] = hex(y_revealed.item() & ((1 << 64) - 1))

    # ========== textcomparisontext ==========
    party = comm.get().get_rank()
    offset = 1 << (bitwidth - 1)
    mask = (1 << bitwidth) - 1

    x_masked = x.share & mask
    y_masked = y.share & mask

    results['offset'] = offset
    results['offset_hex'] = hex(offset)
    results['mask'] = mask
    results['mask_hex'] = hex(mask)
    results['x_masked'] = x_masked.item()
    results['y_masked'] = y_masked.item()
    results['x_masked_hex'] = hex(x_masked.item())
    results['y_masked_hex'] = hex(y_masked.item())

    if party == 0:
        x_shifted = (x_masked + offset) & mask
        y_shifted = (y_masked + offset) & mask
    else:
        x_shifted = x_masked
        y_shifted = y_masked

    results['x_shifted'] = x_shifted.item()
    results['y_shifted'] = y_shifted.item()
    results['x_shifted_hex'] = hex(x_shifted.item())
    results['y_shifted_hex'] = hex(y_shifted.item())

    # verifytext
    x_shifted_tensor = ArithmeticSharedTensor.from_shares(x_shifted, precision=0)
    y_shifted_tensor = ArithmeticSharedTensor.from_shares(y_shifted, precision=0)
    x_shifted_revealed = comm.get().all_reduce(x_shifted_tensor.share.clone())
    y_shifted_revealed = comm.get().all_reduce(y_shifted_tensor.share.clone())
    results['x_shifted_revealed'] = x_shifted_revealed.item()
    results['y_shifted_revealed'] = y_shifted_revealed.item()
    results['x_shifted_revealed_hex'] = hex(x_shifted_revealed.item())
    results['y_shifted_revealed_hex'] = hex(y_shifted_revealed.item())

    # ========== textcompute ==========
    diff = x_shifted_tensor - y_shifted_tensor
    diff_revealed = comm.get().all_reduce(diff.share.clone())
    results['diff_share'] = diff.share.item()
    results['diff_share_hex'] = hex(diff.share.item() & ((1 << 64) - 1))
    results['diff_revealed'] = diff_revealed.item()
    results['diff_revealed_hex'] = hex(diff_revealed.item() & ((1 << 64) - 1))

    # ========== MSB text ==========
    msb_bitwidth = bitwidth + 1
    config = MillionaireConfig(bitwidth=msb_bitwidth, radix_base=4)
    l = config.bitwidth

    share = diff.share
    msb_local = (share >> (l - 1)) & 1
    cut_mask = (1 << (l - 1)) - 1
    low_bits = share & cut_mask

    results['msb_bitwidth'] = msb_bitwidth
    results['l'] = l
    results['num_digits'] = config.num_digits
    results['msb_local'] = msb_local.item()
    results['cut_mask'] = cut_mask
    results['cut_mask_hex'] = hex(cut_mask)
    results['low_bits'] = low_bits.item()
    results['low_bits_hex'] = hex(low_bits.item())

    # ========== textcomparison ==========
    protocol.reset_indices()
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=False)

    lt_share = lt_result.share.item()
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = (lt_all % 2).item()

    results['lt_share'] = lt_share
    results['lt_all'] = lt_all.item()
    results['lt_final'] = lt_final

    # computeexpectedtext(textcomparison)
    # text
    half = 1 << (bitwidth - 1)
    x_signed = x_fixed if x_fixed < half else x_fixed - (1 << bitwidth)
    y_signed = y_fixed if y_fixed < half else y_fixed - (1 << bitwidth)

    # textPythontextint,textcorrecttext
    if x_fixed < 0:
        x_signed = x_fixed
    if y_fixed < 0:
        y_signed = y_fixed

    expected = 1 if x_signed < y_signed else 0

    results['x_signed'] = x_signed
    results['y_signed'] = y_signed
    results['expected'] = expected
    results['correct'] = (lt_final == expected)

    result_queue.put(results)


def run_trace(x_val, y_val, bitwidth, precision):
    """runtext"""
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    # text64bit+1bitcomparisongeneratetext
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth + 1, 4, 50)
    dealer_materials = [p0_material, p1_material]

    rendezvous = "/tmp/crypten_64bit_trace"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    test_case = (x_val, y_val, bitwidth, precision)

    processes = []
    for rank in range(2):
        p = Process(target=trace_64bit_signed, args=(rank, 2, dealer_materials, result_queue, test_case))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=120)

    results = {}
    while not result_queue.empty():
        r = result_queue.get()
        results[r['rank']] = r

    return results


def print_trace(results, x_val, y_val, bitwidth, precision):
    """textresult"""
    r0 = results.get(0, {})
    r1 = results.get(1, {})

    print("\n" + "=" * 100)
    print(f"64bittextcomparison: x={x_val} vs y={y_val}")
    print(f"bittext={bitwidth}, precision={precision}")
    print("=" * 100)

    print("\n[0. text]")
    print(f"  x text = {r0.get('x_fixed')} ({r0.get('x_fixed_hex')})")
    print(f"  y text = {r0.get('y_fixed')} ({r0.get('y_fixed_hex')})")

    print("\n[1. secret sharing]")
    print(f"  P0: x_share = {r0.get('x_share')} ({r0.get('x_share_hex')})")
    print(f"  P0: y_share = {r0.get('y_share')} ({r0.get('y_share_hex')})")
    print(f"  P1: x_share = {r1.get('x_share')} ({r1.get('x_share_hex')})")
    print(f"  P1: y_share = {r1.get('y_share')} ({r1.get('y_share_hex')})")
    print(f"  text x = {r0.get('x_revealed')} ({r0.get('x_revealed_hex')})")
    print(f"  text y = {r0.get('y_revealed')} ({r0.get('y_revealed_hex')})")

    print("\n[2. text→text]")
    print(f"  offset = 2^({bitwidth}-1) = {r0.get('offset')} ({r0.get('offset_hex')})")
    print(f"  mask = 2^{bitwidth} - 1 = {r0.get('mask')} ({r0.get('mask_hex')})")
    print(f"  ")
    print(f"  P0: x_masked = {r0.get('x_masked')} ({r0.get('x_masked_hex')})")
    print(f"  P0: y_masked = {r0.get('y_masked')} ({r0.get('y_masked_hex')})")
    print(f"  P0: x_shifted = (x_masked + offset) & mask = {r0.get('x_shifted')} ({r0.get('x_shifted_hex')})")
    print(f"  P0: y_shifted = (y_masked + offset) & mask = {r0.get('y_shifted')} ({r0.get('y_shifted_hex')})")
    print(f"  ")
    print(f"  P1: x_masked = {r1.get('x_masked')} ({r1.get('x_masked_hex')})")
    print(f"  P1: y_masked = {r1.get('y_masked')} ({r1.get('y_masked_hex')})")
    print(f"  P1: x_shifted = {r1.get('x_shifted')} ({r1.get('x_shifted_hex')})")
    print(f"  P1: y_shifted = {r1.get('y_shifted')} ({r1.get('y_shifted_hex')})")
    print(f"  ")
    print(f"  text x_shifted = {r0.get('x_shifted_revealed')} ({r0.get('x_shifted_revealed_hex')})")
    print(f"  text y_shifted = {r0.get('y_shifted_revealed')} ({r0.get('y_shifted_revealed_hex')})")

    print("\n[3. textcompute]")
    print(f"  P0 diff_share = {r0.get('diff_share')} ({r0.get('diff_share_hex')})")
    print(f"  P1 diff_share = {r1.get('diff_share')} ({r1.get('diff_share_hex')})")
    print(f"  text diff = {r0.get('diff_revealed')} ({r0.get('diff_revealed_hex')})")

    print("\n[4. MSB text]")
    print(f"  MSB bittext l = {r0.get('l')} (bitwidth+1={r0.get('msb_bitwidth')})")
    print(f"  num_digits = {r0.get('num_digits')}")
    print(f"  cut_mask = {r0.get('cut_mask')} ({r0.get('cut_mask_hex')})")
    print(f"  ")
    print(f"  P0: msb_local = {r0.get('msb_local')}")
    print(f"  P0: low_bits = {r0.get('low_bits')} ({r0.get('low_bits_hex')})")
    print(f"  P1: msb_local = {r1.get('msb_local')}")
    print(f"  P1: low_bits = {r1.get('low_bits')} ({r1.get('low_bits_hex')})")

    print("\n[5. textresult]")
    print(f"  P0 lt_share = {r0.get('lt_share')}")
    print(f"  P1 lt_share = {r1.get('lt_share')}")
    print(f"  lt_all = {r0.get('lt_all')}")
    print(f"  lt_final = lt_all % 2 = {r0.get('lt_final')}")

    print("\n[6. verify]")
    print(f"  x text = {r0.get('x_signed')}")
    print(f"  y text = {r0.get('y_signed')}")
    print(f"  expected: {r0.get('x_signed')} < {r0.get('y_signed')} = {r0.get('expected')}")
    print(f"  text: {r0.get('lt_final')}")
    print(f"  correct: {'✓' if r0.get('correct') else '✗'}")

    return r0.get('correct', False)


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 100)
    print("64bittextcomparisonprotocol - text")
    print("=" * 100)

    # testtext:(x, y, bitwidth, precision)
    # text64bittext(precision=0text)
    # text:MSB-based textcomparisontext |x| + |y| < 2^(l-1)
    # text,resulttextcorrect
    test_cases = [
        # textcomparison
        (100, 200, 64, 0),           # 100 < 200
        (200, 100, 64, 0),           # 200 > 100
        (100, 100, 64, 0),           # 100 == 100

        # textcomparison
        (-100, -200, 64, 0),         # -100 > -200
        (-200, -100, 64, 0),         # -200 < -100
        (-100, -100, 64, 0),         # -100 == -100

        # text
        (-100, 100, 64, 0),          # -100 < 100
        (100, -100, 64, 0),          # 100 > -100
        (0, -1, 64, 0),              # 0 > -1
        (-1, 0, 64, 0),              # -1 < 0

        # text(text |x| + |y| < 2^63 text)
        (2**62, 2**62 - 1, 64, 0),   # textcomparison
        (-(2**62), -(2**62) + 1, 64, 0),  # textcomparison

        # text:texttesttext |x| + |y| < 2^63 text,textfailed
        # (2**63 - 1, -(2**63), 64, 0),     # text vs text - text!

        # text(precision=16, text)
        # (1.5, 2.5, 64, 16),          # 1.5 < 2.5
        # (-1.5, 1.5, 64, 16),         # -1.5 < 1.5
    ]

    all_correct = True
    for x, y, bw, prec in test_cases:
        try:
            results = run_trace(x, y, bw, prec)
            correct = print_trace(results, x, y, bw, prec)
            if not correct:
                all_correct = False
            print("\n")
        except Exception as e:
            print(f"\ntest {x} vs {y} failed: {e}")
            all_correct = False

    print("\n" + "=" * 100)
    print(f"text: {'texttestpassed ✓' if all_correct else 'texttestfailed ✗'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
