#!/usr/bin/env python3
"""
textcommunicationtext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def test_dealer(rank, world_size, dealer_materials, result_queue, bitwidth):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_dealer_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29512"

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


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 60)
    print("textcommunicationtext")
    print("=" * 60)

    # crypten SPK text: 432 bytes
    print(f"\ncrypten SPK (64-bit): 432 bytes (text)")

    # testtextbittext
    for bitwidth in [8, 16, 32, 64]:
        rendezvous = "/tmp/crypten_dealer_test"
        if os.path.exists(rendezvous):
            os.remove(rendezvous)

        p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, 4, 1)
        dealer_materials = [p0_material, p1_material]

        result_queue = mp.Queue()
        processes = []
        for rank in range(2):
            p = Process(target=test_dealer, args=(rank, 2, dealer_materials, result_queue, bitwidth))
            processes.append(p)
            p.start()

        for p in processes:
            p.join(timeout=30)

        comm_bytes = 0
        while not result_queue.empty():
            r, b = result_queue.get()
            if r == 0:
                comm_bytes = b

        print(f"Dealer COT ({bitwidth}-bit): {comm_bytes} bytes")

    print("\ncomparison (crypten SPK = 432 bytes):")
    print("  - 8-bit Dealer COT text 300-400 bytes")
    print("  - text torch.long (8 bytes) text")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
