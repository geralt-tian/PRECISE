#!/usr/bin/env python3
"""
test Dealer OT protocol - two-partytext

text:
    torchrun --nproc_per_node=2 test_dealer_ot_2party.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import crypten
import crypten.communicator as comm


def main():
    # text
    crypten.init()
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    if rank == 0:
        print(f"\n{'='*50}")
        print(f"Dealer OT two-partytest")
        print(f"World size: {world_size}")
        print(f"{'='*50}")

    if world_size < 2:
        if rank == 0:
            print("requires both parties,text: torchrun --nproc_per_node=2 test_dealer_ot_2party.py")
        return

    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer, DealerOTProtocol
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt
    from crypten.mpc.primitives import ArithmeticSharedTensor

    # testparameters
    bitwidth = 9  # 8bittext
    batch_size = 100

    # ========== Step 1: Dealer generatetext ==========
    if rank == 0:
        print("\n[Step 1] Dealer generatetext...")

    # text rank 0 generatetext(text Dealer)
    if rank == 0:
        p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, batch_size)

        # textdata
        meta = torch.tensor([
            p1_material['num_digits'],
            p1_material['N'],
            p1_material['batch_size'],
            p1_material['triples']['a'].numel(),
            p1_material['ot']['choices'].numel()
        ], dtype=torch.long)
        comm.get().send(meta, dst=1)

        # text triples
        comm.get().send(p1_material['triples']['a'].contiguous(), dst=1)
        comm.get().send(p1_material['triples']['b'].contiguous(), dst=1)
        comm.get().send(p1_material['triples']['c'].contiguous(), dst=1)

        # text OT text
        comm.get().send(p1_material['ot']['choices'].contiguous(), dst=1)
        comm.get().send(p1_material['ot']['selected'].contiguous(), dst=1)

        material = p0_material
        print(f"  [Party 0] textgeneratetext")
        print(f"    Triples: {p0_material['triples']['a'].numel()}")
        print(f"    OT: {p0_material['ot']['messages'].shape}")

    else:
        # Rank 1 text
        meta = torch.zeros(5, dtype=torch.long)
        meta = comm.get().recv(meta, src=0)
        num_digits = meta[0].item()
        N = meta[1].item()
        bs = meta[2].item()
        num_triples = meta[3].item()
        num_ot = meta[4].item()

        # text triples
        a = torch.zeros(num_triples, dtype=torch.long)
        b = torch.zeros(num_triples, dtype=torch.long)
        c = torch.zeros(num_triples, dtype=torch.long)
        a = comm.get().recv(a, src=0)
        b = comm.get().recv(b, src=0)
        c = comm.get().recv(c, src=0)

        # text OT text
        choices = torch.zeros(num_ot, dtype=torch.long)
        selected = torch.zeros(num_ot, dtype=torch.long)
        choices = comm.get().recv(choices, src=0)
        selected = comm.get().recv(selected, src=0)

        material = {
            'triples': {'a': a, 'b': b, 'c': c},
            'ot': {'choices': choices, 'selected': selected},
            'num_digits': num_digits,
            'N': N,
            'batch_size': bs
        }
        print(f"  [Party 1] text")
        print(f"    Triples: {num_triples}")
        print(f"    OT: {num_ot}")

    # synchronize
    comm.get().barrier()

    # ========== Step 2: textprotocol ==========
    protocol = DealerOTProtocol(material)
    register_ot_protocol(protocol)

    if rank == 0:
        print("\n[Step 2] protocoltext")

    # ========== Step 3: textcomparisontest ==========
    if rank == 0:
        print(f"\n[Step 3] text {batch_size} textcomparison...")

    # generatetestdata(two-partytext)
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
    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    # textresult
    result_all = comm.get().all_reduce(result.share.clone())
    result_final = result_all % 2

    # ========== Step 4: verifyresult ==========
    if rank == 0:
        correct = torch.sum(result_final == expected).item()
        print(f"\n[Step 4] verifyresult")
        print(f"  correct: {correct}/{batch_size}")

        if correct < batch_size:
            print(f"\n  errortext (text5text):")
            errors = torch.where(result_final != expected)[0][:5]
            for i in errors:
                print(f"    x={x_vals[i].item()}, y={y_vals[i].item()}: "
                      f"got {result_final[i].item()}, expected {expected[i].item()}")

        # communicationtext
        print(f"\n[communication overhead]")
        num_digits = material['num_digits']
        N = material['N']
        leaf_ot_bits = batch_size * num_digits * (4 + N * 2)  # text + text
        and_bits = (2 * num_digits - 2) * batch_size * 2  # text AND 2 bits
        total_bits = leaf_ot_bits + and_bits
        print(f"  Leaf OT: {leaf_ot_bits} bits")
        print(f"  AND text: {and_bits} bits")
        print(f"  total: {total_bits} bits = {total_bits/8:.1f} bytes")
        print(f"  textcomparison: {total_bits/batch_size:.1f} bits = {total_bits/batch_size/8:.1f} bytes")

        print(f"\n{'='*50}")
        if correct == batch_size:
            print("testpassed!")
        else:
            print("testfailed!")
        print(f"{'='*50}")


if __name__ == '__main__':
    main()
