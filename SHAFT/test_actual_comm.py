#!/usr/bin/env python3
"""
text Dealer COT text crypten SPK textcommunicationtext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def test_dealer_cot(rank, world_size, dealer_materials, result_queue, bitwidth):
    """test Dealer COT communicationtext"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_dealer_{bitwidth}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29510"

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

    # createtestdata
    if rank == 0:
        share = torch.tensor([100], dtype=torch.long)
    else:
        share = torch.tensor([0], dtype=torch.long)

    x = ArithmeticSharedTensor.from_shares(share, precision=0)
    y = ArithmeticSharedTensor.from_shares(share, precision=0)

    communicator.barrier()
    comm_start = communicator.comm_bytes

    # textcomparison
    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)

    communicator.barrier()
    comm_end = communicator.comm_bytes

    comm_bytes = comm_end - comm_start
    result_queue.put((rank, comm_bytes))


def test_crypten_spk(rank, world_size, result_queue):
    """test crypten SPK communicationtext"""
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_spk_test"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29511"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc import MPCTensor

    crypten.init()

    communicator = comm.get()
    communicator.reset_communication_stats()

    # createtestdata
    if rank == 0:
        share = torch.tensor([100], dtype=torch.long)
    else:
        share = torch.tensor([0], dtype=torch.long)

    x_mpc = MPCTensor.from_shares(share, precision=0)

    communicator.barrier()
    comm_start = communicator.comm_bytes

    # text _ltz (SPK text)
    result = x_mpc._ltz()

    communicator.barrier()
    comm_end = communicator.comm_bytes

    comm_bytes = comm_end - comm_start
    result_queue.put((rank, comm_bytes))


def run_test(test_func, *args):
    """runtwo-partytest"""
    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=test_func, args=(rank, 2, *args, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    results = {}
    while not result_queue.empty():
        rank, comm_bytes = result_queue.get()
        results[rank] = comm_bytes

    return results.get(0, 0)


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 60)
    print("textcommunicationtext (bytes)")
    print("=" * 60)

    # test crypten SPK
    for f in ["/tmp/crypten_spk_test"]:
        if os.path.exists(f):
            os.remove(f)

    spk_bytes = run_test(test_crypten_spk)
    print(f"\ncrypten SPK (64-bit): {spk_bytes} bytes")

    # test Dealer COT textbittext
    dealer_results = {}
    for bitwidth in [8, 16, 32, 64]:
        rendezvous = f"/tmp/crypten_dealer_{bitwidth}"
        if os.path.exists(rendezvous):
            os.remove(rendezvous)

        # generate Dealer text
        p0_material, p1_material = Dealer.generate_for_millionaire(
            bitwidth, radix_base=4, batch_size=1
        )
        dealer_materials = [p0_material, p1_material]

        dealer_bytes = run_test(test_dealer_cot, dealer_materials, bitwidth)
        dealer_results[bitwidth] = dealer_bytes
        print(f"Dealer COT ({bitwidth}-bit): {dealer_bytes} bytes")

    # comparisontext
    print("\n" + "=" * 60)
    print("communicationtextcomparison (textcomparison)")
    print("=" * 60)
    print(f"{'text':<20} {'communicationtext (bytes)':<15} {'vs crypten SPK':<15}")
    print("-" * 60)
    print(f"{'crypten SPK':<20} {spk_bytes:<15} {'baseline':<15}")

    for bw in [8, 16, 32, 64]:
        dealer_bytes = dealer_results[bw]
        if spk_bytes > 0:
            ratio = dealer_bytes / spk_bytes
            savings = (1 - ratio) * 100
            print(f"{'Dealer COT ' + str(bw) + '-bit':<20} {dealer_bytes:<15} {f'{ratio:.2f}x ({savings:+.1f}%)':<15}")
        else:
            print(f"{'Dealer COT ' + str(bw) + '-bit':<20} {dealer_bytes:<15} {'N/A':<15}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
