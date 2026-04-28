#!/usr/bin/env python3
"""
testbittextoptimizationtext Dealer COT communicationtext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def test_packed(rank, world_size, dealer_materials, result_queue, bitwidth):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_packed_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29515"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()

    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    communicator = comm.get()
    communicator.reset_communication_stats()

    share = torch.tensor([100], dtype=torch.long) if rank == 0 else torch.tensor([0], dtype=torch.long)
    x = ArithmeticSharedTensor.from_shares(share, precision=0)
    y = ArithmeticSharedTensor.from_shares(share, precision=0)

    communicator.barrier()
    comm_start = communicator.comm_bytes

    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    communicator.barrier()
    comm_bytes = communicator.comm_bytes - comm_start

    result_queue.put((rank, comm_bytes))


def test_unpacked(rank, world_size, dealer_materials, result_queue, bitwidth):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_unpacked_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29516"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot import DealerOTProtocol
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()

    material = dealer_materials[rank]
    protocol = DealerOTProtocol(material)
    register_ot_protocol(protocol)

    communicator = comm.get()
    communicator.reset_communication_stats()

    share = torch.tensor([100], dtype=torch.long) if rank == 0 else torch.tensor([0], dtype=torch.long)
    x = ArithmeticSharedTensor.from_shares(share, precision=0)
    y = ArithmeticSharedTensor.from_shares(share, precision=0)

    communicator.barrier()
    comm_start = communicator.comm_bytes

    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    communicator.barrier()
    comm_bytes = communicator.comm_bytes - comm_start

    result_queue.put((rank, comm_bytes))


def run_test(test_func, dealer_materials, bitwidth, rendezvous_file):
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    result_queue = mp.Queue()
    processes = []
    for rank in range(2):
        p = Process(target=test_func, args=(rank, 2, dealer_materials, result_queue, bitwidth))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=30)

    comm_bytes = 0
    while not result_queue.empty():
        r, b = result_queue.get()
        if r == 0:
            comm_bytes = b
    return comm_bytes


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 70)
    print("bittextoptimizationcommunicationtexttest")
    print("=" * 70)

    results = {}

    for bitwidth in [8, 16, 32, 64]:
        p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, 1)
        dealer_materials = [p0_material, p1_material]

        # testtext
        packed_bytes = run_test(test_packed, dealer_materials, bitwidth, "/tmp/crypten_packed_test")

        # testtext
        unpacked_bytes = run_test(test_unpacked, dealer_materials, bitwidth, "/tmp/crypten_unpacked_test")

        results[bitwidth] = (packed_bytes, unpacked_bytes)
        print(f"\n{bitwidth}-bit:")
        print(f"  text:   {packed_bytes} bytes")
        print(f"  text: {unpacked_bytes} bytes")
        if unpacked_bytes > 0:
            savings = (1 - packed_bytes / unpacked_bytes) * 100
            print(f"  text: {savings:.1f}%")

    # comparisontext
    print("\n" + "=" * 70)
    print("communicationtextcomparisontext (bytes)")
    print("=" * 70)
    print(f"{'bittext':<10} {'text':<15} {'text':<15} {'crypten SPK':<15} {'text vs text':<15}")
    print("-" * 70)

    crypten_spk = 432  # text

    for bw in [8, 16, 32, 64]:
        packed, unpacked = results[bw]
        savings = f"{(1 - packed / unpacked) * 100:.1f}%" if unpacked > 0 else "N/A"
        print(f"{bw:<10} {packed:<15} {unpacked:<15} {crypten_spk:<15} {savings:<15}")

    # text
    print("\n" + "=" * 70)
    print("textcommunicationtext (bytes)")
    print("=" * 70)
    import math
    for bw in [8, 16, 32, 64]:
        num_digits = math.ceil((bw - 1) / 4)
        N = 16
        num_and = 2 * num_digits - 2

        # text
        delta_bytes = (num_digits * 4 + 7) // 8  # log2(N) = 4 bits
        masked_bytes = (num_digits * N * 2 + 7) // 8  # msg_bits = 2
        and_bytes = (num_and * 2 + 7) // 8  # 1 bit each for d, e

        total = delta_bytes + masked_bytes + and_bytes
        print(f"  {bw}-bit: delta={delta_bytes}B, masked={masked_bytes}B, and={and_bytes}B, total={total}B")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
