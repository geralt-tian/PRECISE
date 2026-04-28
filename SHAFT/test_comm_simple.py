#!/usr/bin/env python3
"""
textcommunicationtest

text:
    torchrun --nproc_per_node=2 test_comm_simple.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import crypten
import crypten.communicator as comm


def main():
    print(f"starttext...")
    crypten.init()
    print(f"textcomplete")

    rank = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    print(f"[Party {rank}] World size: {world_size}")

    if world_size < 2:
        print("requires both parties")
        return

    # textcommunicationtest
    data = torch.tensor([rank * 10 + 1, rank * 10 + 2], dtype=torch.long)
    print(f"[Party {rank}] textdata: {data.tolist()}")

    # all_gather test
    print(f"[Party {rank}] text all_gather...")
    all_data = comm.get().all_gather(data)
    print(f"[Party {rank}] all_gather result: {[d.tolist() for d in all_data]}")

    # barrier test
    print(f"[Party {rank}] text barrier...")
    comm.get().barrier()
    print(f"[Party {rank}] barrier complete")

    if rank == 0:
        print("\ncommunicationtestpassed!")


if __name__ == '__main__':
    main()
