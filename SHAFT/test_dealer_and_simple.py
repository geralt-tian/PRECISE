#!/usr/bin/env python3
"""
text Dealer AND test

text:
    torchrun --nproc_per_node=2 test_dealer_and_simple.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import crypten
import crypten.communicator as comm


def main():
    crypten.init()
    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    if rank == 0:
        print(f"World size: {world_size}")

    if world_size < 2:
        print("requires both parties")
        return

    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer, DealerOTProtocol

    # texttest:10 text AND text
    num_ands = 10

    # generate Beaver Triples
    p0_triples, p1_triples = Dealer.generate_beaver_triples(num_ands, bitwidth=1)

    if rank == 0:
        triples = p0_triples
    else:
        triples = p1_triples

    # createprotocol
    material = {'triples': triples, 'ot': {'messages': torch.zeros(1, 16), 'choices': torch.zeros(1), 'selected': torch.zeros(1)}}
    protocol = DealerOTProtocol(material)

    if rank == 0:
        print("protocolcreatesuccess")

    # testdata
    torch.manual_seed(42)
    x_full = torch.randint(0, 2, (num_ands,), dtype=torch.long)
    y_full = torch.randint(0, 2, (num_ands,), dtype=torch.long)
    expected = x_full & y_full

    if rank == 0:
        print(f"x: {x_full.tolist()}")
        print(f"y: {y_full.tolist()}")
        print(f"expected (x AND y): {expected.tolist()}")

    # XOR share
    torch.manual_seed(100 + rank)
    if rank == 0:
        x_share = x_full
        y_share = y_full
    else:
        x_share = torch.zeros_like(x_full)
        y_share = torch.zeros_like(y_full)

    if rank == 0:
        print(f"\nstart AND text...")

    # text AND
    result_share = protocol.batch_bit_and(x_share, y_share, bitwidth=1)

    if rank == 0:
        print(f"AND textcomplete")

    # textresult
    result_all = comm.get().all_gather(result_share)
    result_final = (result_all[0] ^ result_all[1]) & 1

    if rank == 0:
        correct = torch.sum(result_final == expected).item()
        print(f"\nresult: {result_final.tolist()}")
        print(f"correct: {correct}/{num_ands}")
        if correct == num_ands:
            print("testpassed!")
        else:
            print("testfailed!")


if __name__ == '__main__':
    main()
