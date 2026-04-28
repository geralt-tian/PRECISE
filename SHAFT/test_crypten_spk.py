#!/usr/bin/env python3
"""
text crypten SPK textcommunicationtext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party(rank, world_size, result_queue):
    """runtext party texttest"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_spk"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29503"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc import MPCTensor
    from crypten.mpc.ptype import ptype as Ptype
    from crypten.mpc.primitives import ArithmeticSharedTensor

    crypten.init()

    # text communicator textcommunicationtext
    communicator = comm.get()

    # resetcommunicationtext
    if hasattr(communicator, 'reset_communication_stats'):
        communicator.reset_communication_stats()

    # createtestdata - text share textcreate
    if rank == 0:
        share = torch.tensor([100], dtype=torch.long)
    else:
        share = torch.tensor([0], dtype=torch.long)

    # create ArithmeticSharedTensor
    x = ArithmeticSharedTensor.from_shares(share, precision=0)

    # text MPCTensor textcomparisontext
    x_mpc = MPCTensor.from_shares(share, precision=0)

    # synchronize
    communicator.barrier()

    # textstarttext
    comm_start = communicator.comm_bytes if hasattr(communicator, 'comm_bytes') else 0

    # textcomparison (text _ltz)
    # MPCTensor text lt text _ltz
    result = x_mpc._ltz()

    # synchronize
    communicator.barrier()

    # text
    comm_end = communicator.comm_bytes if hasattr(communicator, 'comm_bytes') else 0

    comm_bytes = comm_end - comm_start

    if rank == 0:
        print(f"\n=== crypten SPK textcommunicationtextanalysis ===")
        print(f"communicationtext: {comm_bytes} bytes = {comm_bytes * 8} bits")

        # analysis SPK text
        print(f"\ntextanalysis:")
        print(f"  A2B text:")
        print(f"    - binary_sum() text circuit.add()")
        print(f"    - add() = 1 AND (S=x&y) + SPK (6 ANDs)")
        print(f"    - text AND: reveal 2 tensors × 64 bits = 128 bits")
        print(f"    - text: 7 × 128 = 896 bits")
        print(f"  B2A text (1 bit):")
        print(f"    - reveal 1 tensor × 64 bits = 64 bits")
        print(f"  ----------------------------------------")
        print(f"  texttotal: 896 + 64 = 960 bits = 120 bytes")

    result_queue.put((rank, comm_bytes))


def analyze_spk_circuit():
    """analysis SPK text"""
    print("=" * 60)
    print("crypten SPK textanalysis")
    print("=" * 60)

    print("""
SPK text (text A2B text binary addition):

circuit.add(x, y):
    S = x & y           # 1 AND
    P = x ^ y           # local XOR
    carry, _ = SPK(S, P)
    return P ^ (carry << 1)

__SPK_circuit(S, P):
    SP = stack([S, P])
    for i in range(6):  # log2(64) = 6 iterations
        P0 = SP[1] & out_mask      # local
        S1P1 = SP & in_mask        # local
        update = P0 & S1P1         # 1 AND
        SP ^= update
    return SP[0], SP[1]

text AND text (Beaver protocol):
    - reveal epsilon = x ^ a
    - reveal delta = y ^ b
    - text reveal: all_reduce 64-bit tensor
    - communication: 2 × 64 = 128 bits text
""")

    print("\ncommunicationtextcompute:")
    print("  A2B (binary addition):")
    print("    - add() text 1 AND: 128 bits")
    print("    - SPK text 6 ANDs: 6 × 128 = 768 bits")
    print("    - text: 896 bits")
    print("  B2A (1-bit):")
    print("    - reveal 1 tensor: 64 bits")
    print("  ----------------------------------------")
    print("  total: 960 bits = 120 bytes (textcomparison)")

    print("\ntext Dealer COT comparison (textcomparison):")
    print(f"  {'bittext':<10} {'Dealer COT':<15} {'crypten SPK':<15} {'text':<10}")
    print("-" * 50)

    dealer_costs = {
        8: 76,
        16: 156,
        32: 316,
        64: 636
    }
    crypten_cost = 960

    for bw, dealer_cost in dealer_costs.items():
        savings = (crypten_cost - dealer_cost) / crypten_cost * 100
        print(f"  {bw:<10} {dealer_cost:<15} {crypten_cost:<15} {savings:.1f}%")


def main():
    analyze_spk_circuit()

    print("\n" + "=" * 60)
    print("textcommunicationtexttest")
    print("=" * 60)

    # cleanup rendezvous
    if os.path.exists("/tmp/crypten_rendezvous_spk"):
        os.remove("/tmp/crypten_rendezvous_spk")

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=run_party, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
