#!/usr/bin/env python3
"""
textfailedtexttesttext
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def test_edge_case(rank, world_size, dealer_materials, result_queue, use_packed):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_debug"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29521"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    if use_packed:
        from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
        Protocol = DealerOTProtocolPacked
    else:
        from crypten.mpc.primitives.millionaire.dealer_ot import DealerOTProtocol
        Protocol = DealerOTProtocol

    crypten.init()

    material = dealer_materials[rank]
    protocol = Protocol(material)
    register_ot_protocol(protocol)

    # test 0 vs 255
    protocol.reset_indices()

    x_val, y_val = 0, 255
    bitwidth = 8

    if rank == 0:
        x_share = torch.tensor([x_val], dtype=torch.long)
        y_share = torch.tensor([y_val], dtype=torch.long)
    else:
        x_share = torch.zeros(1, dtype=torch.long)
        y_share = torch.zeros(1, dtype=torch.long)

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # compute diff
    diff = x - y

    if rank == 0:
        print(f"\ntest: {x_val} vs {y_val}, bitwidth={bitwidth}")
        print(f"  x.share = {x.share.item()}")
        print(f"  y.share = {y.share.item()}")
        print(f"  diff.share = {diff.share.item()}")

    # textcomparison
    lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4)
    lt_all = comm.get().all_reduce(lt_result.share.clone())
    lt_final = (lt_all % 2).item()

    if rank == 0:
        print(f"  lt_result.share = {lt_result.share.item()}")
        print(f"  lt_all = {lt_all.item()}")
        print(f"  lt_final = {lt_final}")
        print(f"  expected: {x_val} < {y_val} = {int(x_val < y_val)}")

    result_queue.put((rank, lt_final))


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    print("=" * 60)
    print("text")
    print("=" * 60)

    p0_material, p1_material = Dealer.generate_for_millionaire(16, 4, 10)
    dealer_materials = [p0_material, p1_material]

    for use_packed in [False, True]:
        print(f"\n{'text' if use_packed else 'text'}:")

        rendezvous = "/tmp/crypten_debug"
        if os.path.exists(rendezvous):
            os.remove(rendezvous)

        result_queue = mp.Queue()
        processes = []
        for rank in range(2):
            p = Process(target=test_edge_case, args=(rank, 2, dealer_materials, result_queue, use_packed))
            processes.append(p)
            p.start()

        for p in processes:
            p.join(timeout=30)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
