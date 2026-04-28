#!/usr/bin/env python3
"""
test Dealer OT protocol

text:
    python test_dealer_ot.py          # single-partytest
    torchrun --nproc_per_node=2 test_dealer_ot.py  # two-partytest
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import crypten
import crypten.communicator as comm


def test_dealer_beaver_triple():
    """test Beaver Triple generate"""
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("\n=== test Beaver Triple generate ===")

    num_triples = 100
    p0_material, p1_material = Dealer.generate_beaver_triples(num_triples, bitwidth=1)

    # verify c = a AND b
    a = p0_material['a'] ^ p1_material['a']
    b = p0_material['b'] ^ p1_material['b']
    c = p0_material['c'] ^ p1_material['c']

    expected_c = a & b
    correct = torch.all(c == expected_c).item()

    print(f"  generate {num_triples} text triples")
    print(f"  verify c = a AND b: {'PASS' if correct else 'FAIL'}")

    return correct


def test_dealer_random_ot():
    """test Random OT generate"""
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("\n=== test Random OT generate ===")

    num_ot = 50
    N = 16
    msg_bits = 2

    sender, receiver = Dealer.generate_random_ot(num_ot, N, msg_bits)

    # verify selected = messages[choice]
    correct_count = 0
    for i in range(num_ot):
        choice = receiver['choices'][i].item()
        expected = sender['messages'][i, choice].item()
        actual = receiver['selected'][i].item()
        if expected == actual:
            correct_count += 1

    print(f"  generate {num_ot} text 1-out-of-{N} OT")
    print(f"  verify selected = messages[choice]: {correct_count}/{num_ot}")

    return correct_count == num_ot


def test_dealer_millionaire_single_party():
    """single-partytexttest Dealer Millionaire"""
    from crypten.mpc.primitives.millionaire.dealer_ot import register_dealer_ot
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt
    from crypten.mpc.primitives import ArithmeticSharedTensor

    print("\n=== single-partytexttest Dealer Millionaire ===")

    crypten.init()
    rank = comm.get().get_rank()

    # text Dealer OT
    bitwidth = 9  # 8bittext + 1
    batch_size = 10
    register_dealer_ot(bitwidth=bitwidth, radix_base=4, batch_size=batch_size)

    # testdata
    x_vals = torch.tensor([10, 20, 30, 100, 200, 0, 255, 128, 127, 1], dtype=torch.long)
    y_vals = torch.tensor([15, 15, 15, 100, 100, 1, 0, 127, 128, 2], dtype=torch.long)
    expected = (x_vals < y_vals).long()

    # createsecret sharing(single-partytext)
    x = ArithmeticSharedTensor.from_shares(x_vals, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_vals, precision=0)

    # textcomparison
    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    # verifyresult
    result_vals = result.share
    correct = torch.sum(result_vals == expected).item()

    print(f"  test {batch_size} textcomparison")
    print(f"  correct: {correct}/{batch_size}")

    if correct < batch_size:
        for i in range(batch_size):
            if result_vals[i] != expected[i]:
                print(f"    error: x={x_vals[i].item()}, y={y_vals[i].item()}, "
                      f"got {result_vals[i].item()}, expected {expected[i].item()}")

    return correct == batch_size


def test_dealer_millionaire_two_party():
    """two-partytexttest Dealer Millionaire"""
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer, DealerOTProtocol
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt
    from crypten.mpc.primitives import ArithmeticSharedTensor

    print("\n=== two-partytexttest Dealer Millionaire ===")

    crypten.init()
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    if world_size < 2:
        print("  skip(requires both parties)")
        return True

    # testparameters
    bitwidth = 9
    batch_size = 20

    # generate Dealer text(textcomplete)
    # text rank 0 generatetext
    if rank == 0:
        p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, batch_size)
        # text p1_material text rank 1
        comm.get().send(torch.tensor([p1_material['num_digits'], p1_material['N'], p1_material['batch_size']], dtype=torch.long), dst=1)
        comm.get().send(p1_material['triples']['a'].contiguous(), dst=1)
        comm.get().send(p1_material['triples']['b'].contiguous(), dst=1)
        comm.get().send(p1_material['triples']['c'].contiguous(), dst=1)
        comm.get().send(p1_material['ot']['choices'].contiguous(), dst=1)
        comm.get().send(p1_material['ot']['selected'].contiguous(), dst=1)
        material = p0_material
    else:
        # rank 1 text
        meta = torch.zeros(3, dtype=torch.long)
        meta = comm.get().recv(meta, src=0)
        num_digits, N, bs = meta[0].item(), meta[1].item(), meta[2].item()

        num_triples = (2 * num_digits - 2) * bs
        num_ot = num_digits * bs

        a = torch.zeros(num_triples, dtype=torch.long)
        b = torch.zeros(num_triples, dtype=torch.long)
        c = torch.zeros(num_triples, dtype=torch.long)
        choices = torch.zeros(num_ot, dtype=torch.long)
        selected = torch.zeros(num_ot, dtype=torch.long)

        a = comm.get().recv(a, src=0)
        b = comm.get().recv(b, src=0)
        c = comm.get().recv(c, src=0)
        choices = comm.get().recv(choices, src=0)
        selected = comm.get().recv(selected, src=0)

        material = {
            'triples': {'a': a, 'b': b, 'c': c},
            'ot': {'choices': choices, 'selected': selected},
            'num_digits': num_digits,
            'N': N,
            'batch_size': bs
        }

    # textprotocol
    protocol = DealerOTProtocol(material)
    register_ot_protocol(protocol)

    if rank == 0:
        print(f"  [Party 0] Dealer text")

    # testdata
    torch.manual_seed(42)
    x_vals = torch.randint(0, 256, (batch_size,), dtype=torch.long)
    y_vals = torch.randint(0, 256, (batch_size,), dtype=torch.long)
    expected = (x_vals < y_vals).long()

    # createsecret sharing
    if rank == 0:
        x_share = x_vals
        y_share = y_vals
    else:
        x_share = torch.zeros_like(x_vals)
        y_share = torch.zeros_like(y_vals)

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # textcomparison
    protocol.reset_indices()  # resettext
    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    # textresult
    result_all = comm.get().all_reduce(result.share.clone())
    result_final = result_all % 2

    if rank == 0:
        correct = torch.sum(result_final == expected).item()
        print(f"  test {batch_size} textcomparison")
        print(f"  correct: {correct}/{batch_size}")

        if correct < batch_size:
            errors = torch.where(result_final != expected)[0][:5]
            for i in errors:
                print(f"    error: x={x_vals[i].item()}, y={y_vals[i].item()}, "
                      f"got {result_final[i].item()}, expected {expected[i].item()}")

        return correct == batch_size

    return True


def test_communication_overhead():
    """testcommunication overhead"""
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer
    import math

    print("\n=== communication overheadanalysis ===")

    for bitwidth in [9, 17, 33, 65]:
        radix_base = 4
        batch_size = 1

        num_digits = math.ceil((bitwidth - 1) / radix_base)
        N = 1 << radix_base

        # Leaf OT communication
        # P1 → P0: batch × num_digits × log(N) bits (text)
        # P0 → P1: batch × num_digits × N × 2 bits (text)
        leaf_p1_to_p0 = batch_size * num_digits * radix_base  # bits
        leaf_p0_to_p1 = batch_size * num_digits * N * 2  # bits

        # AND textcommunication
        # text AND: text 1 bit (d, e)
        num_ands = 2 * num_digits - 2
        and_comm = num_ands * 2  # bits (text 1 bit × 2)

        total_bits = leaf_p1_to_p0 + leaf_p0_to_p1 + and_comm
        total_bytes = total_bits / 8

        print(f"\n  {bitwidth-1}bitcomparison (bitwidth={bitwidth}):")
        print(f"    Digits: {num_digits}, N: {N}")
        print(f"    Leaf OT: {leaf_p1_to_p0 + leaf_p0_to_p1} bits")
        print(f"    AND text: {and_comm} bits")
        print(f"    total: {total_bits} bits = {total_bytes:.1f} bytes")


if __name__ == '__main__':
    all_passed = True

    # texttest
    all_passed &= test_dealer_beaver_triple()
    all_passed &= test_dealer_random_ot()

    # communication overheadanalysis
    test_communication_overhead()

    # Millionaire test
    all_passed &= test_dealer_millionaire_single_party()

    # two-partytest(text)
    try:
        all_passed &= test_dealer_millionaire_two_party()
    except Exception as e:
        print(f"\ntwo-partytestfailed: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n{'='*50}")
    if all_passed:
        print("texttestpassed!")
    else:
        print("texttestfailed!")
