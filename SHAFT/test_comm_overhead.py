#!/usr/bin/env python3

"""
test Millionaire comparisonprotocoltextcommunicationtext

text Python multiprocessing texttwo-partytest,textcommunicationtext.
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


class CommCounter:
    """communicationtext"""
    def __init__(self):
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.num_rounds = 0

    def add_send(self, tensor):
        self.bytes_sent += tensor.numel() * tensor.element_size()

    def add_recv(self, tensor):
        self.bytes_recv += tensor.numel() * tensor.element_size()

    def add_round(self):
        self.num_rounds += 1

    def total_bytes(self):
        return self.bytes_sent + self.bytes_recv

    def reset(self):
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.num_rounds = 0


def run_party(rank, world_size, dealer_materials, result_queue, test_config):
    """runtext party texttest"""
    # text
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_comm"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29502"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.dealer_ot import DealerOTProtocol
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.millionaire_compare import (
        millionaire_msb,
        millionaire_lt,
    )

    # text crypten
    crypten.init()

    # text Dealer text
    material = dealer_materials[rank]

    # text Dealer OT protocol
    protocol = DealerOTProtocol(material)
    register_ot_protocol(protocol)

    bitwidth = test_config['bitwidth']
    radix_base = test_config['radix_base']
    batch_size = test_config['batch_size']

    # communicationtext
    comm_stats = {
        'ot_delta_bytes': 0,      # OT text
        'ot_masked_bytes': 0,     # OT text
        'and_de_bytes': 0,        # AND text d,e text
        'total_bytes': 0,
    }

    # ========== testcomparisontext ==========
    protocol.reset_indices()

    # createtestdata
    if rank == 0:
        x_share = torch.randint(0, 256, (batch_size,), dtype=torch.long)
        y_share = torch.randint(0, 256, (batch_size,), dtype=torch.long)
    else:
        x_share = torch.zeros(batch_size, dtype=torch.long)
        y_share = torch.zeros(batch_size, dtype=torch.long)

    x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

    # synchronizestart
    comm.get().barrier()

    # textcommunicationtext (text crypten textcommunicationtext)
    comm_obj = comm.get()

    # textcomparison
    result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=radix_base)

    # synchronizecomplete
    comm.get().barrier()

    # computetextcommunicationtext
    import math
    num_digits = math.ceil((bitwidth - 1) / radix_base)
    N = 1 << radix_base  # 2^radix_base

    # OT communication
    # P1 -> P0: delta (log(N) bits per OT) = num_digits * batch_size * radix_base bits
    ot_delta_bits = num_digits * batch_size * radix_base
    # P0 -> P1: masked messages (N * msg_bits per OT) = num_digits * batch_size * N * 2 bits
    ot_masked_bits = num_digits * batch_size * N * 2

    # AND communication (text)
    # text AND text
    num_and_ops = 2 * num_digits - 2  # textcomparisontext AND text
    # text AND: 2 * batch_size * 1 bit (d text e)
    and_bits = num_and_ops * batch_size * 2 * 1

    total_bits = ot_delta_bits + ot_masked_bits + and_bits
    total_bytes = total_bits / 8

    if rank == 0:
        print(f"\n{'='*60}")
        print(f"Millionaire comparisonprotocolcommunicationtextanalysis")
        print(f"{'='*60}")
        print(f"\nconfiguration:")
        print(f"  bittext: {bitwidth} bits")
        print(f"  Radix text: {radix_base}")
        print(f"  text: {batch_size}")
        print(f"  Radix digits: {num_digits}")
        print(f"  N (text): {N}")

        print(f"\ntextcommunicationtext (textcomparison):")
        print(f"  OT delta (P1→P0): {ot_delta_bits/batch_size:.1f} bits = {ot_delta_bits/batch_size/8:.2f} bytes")
        print(f"  OT masked (P0→P1): {ot_masked_bits/batch_size:.1f} bits = {ot_masked_bits/batch_size/8:.2f} bytes")
        print(f"  AND ops: {num_and_ops} text")
        print(f"  AND communication (text): {and_bits/batch_size:.1f} bits = {and_bits/batch_size/8:.2f} bytes")
        print(f"  ----------------------------------------")
        print(f"  total: {total_bits/batch_size:.1f} bits = {total_bytes/batch_size:.2f} bytes")

        print(f"\ntextcommunicationtext ({batch_size} textcomparison):")
        print(f"  OT delta: {ot_delta_bits} bits = {ot_delta_bits/8:.1f} bytes")
        print(f"  OT masked: {ot_masked_bits} bits = {ot_masked_bits/8:.1f} bytes")
        print(f"  AND communication: {and_bits} bits = {and_bits/8:.1f} bytes")
        print(f"  ----------------------------------------")
        print(f"  total: {total_bits} bits = {total_bytes:.1f} bytes")

        # comparisontext
        print(f"\ntextcomparison (text {bitwidth}-bit comparison):")
        print(f"  Dealer COT: {total_bits/batch_size:.0f} bits")

        # Ideal OT (text OT protocol)
        # text 1-of-N OT: text N*msg_bits + textcommunication
        ideal_ot_bits = num_digits * (N * 2 + radix_base + N * 2)  # text
        print(f"  Ideal OT (text): ~{ideal_ot_bits:.0f} bits")

        # crypten SPK text
        # 6 text * 64 bit * 2 = ~768 bits
        crypten_bits = 6 * 64 * 2
        print(f"  crypten SPK 64-bit: ~{crypten_bits} bits")

    # returnresult
    result_queue.put((rank, total_bytes / batch_size))


def main():
    print("=" * 60)
    print("Millionaire comparisonprotocolcommunicationtexttest")
    print("=" * 60)

    # text Dealer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    # testtextconfiguration
    test_configs = [
        {'bitwidth': 8, 'radix_base': 4, 'batch_size': 100},
        {'bitwidth': 16, 'radix_base': 4, 'batch_size': 100},
        {'bitwidth': 32, 'radix_base': 4, 'batch_size': 100},
        {'bitwidth': 64, 'radix_base': 4, 'batch_size': 100},
    ]

    results = {}

    for config in test_configs:
        bitwidth = config['bitwidth']
        radix_base = config['radix_base']
        batch_size = config['batch_size']

        # generate Dealer text
        p0_material, p1_material = Dealer.generate_for_millionaire(
            bitwidth, radix_base, batch_size
        )
        dealer_materials = [p0_material, p1_material]

        # cleanuptext rendezvous text
        rendezvous_file = "/tmp/crypten_rendezvous_comm"
        if os.path.exists(rendezvous_file):
            os.remove(rendezvous_file)

        # text
        world_size = 2
        result_queue = mp.Queue()

        processes = []
        for rank in range(world_size):
            p = Process(
                target=run_party,
                args=(rank, world_size, dealer_materials, result_queue, config)
            )
            processes.append(p)
            p.start()

        # textcomplete
        for p in processes:
            p.join()

        # textresult
        while not result_queue.empty():
            rank, bytes_per_cmp = result_queue.get()
            if rank == 0:
                results[bitwidth] = bytes_per_cmp

    # outputsummary table
    print("\n" + "=" * 60)
    print("communicationtextsummary table")
    print("=" * 60)
    print(f"\n{'bittext':<8} {'Radix':<8} {'Digits':<8} {'communicationtext(bits)':<15} {'communicationtext(bytes)':<15}")
    print("-" * 60)

    for config in test_configs:
        bw = config['bitwidth']
        rb = config['radix_base']
        import math
        nd = math.ceil((bw - 1) / rb)
        N = 1 << rb

        # textcompute
        ot_delta = nd * rb
        ot_masked = nd * N * 2
        num_and = 2 * nd - 2
        and_bits = num_and * 2
        total_bits = ot_delta + ot_masked + and_bits
        total_bytes = total_bits / 8

        print(f"{bw:<8} {rb:<8} {nd:<8} {total_bits:<15.0f} {total_bytes:<15.2f}")

    print("\n" + "=" * 60)
    print("textcomparison")
    print("=" * 60)
    print(f"\n{'text':<20} {'8-bit':<12} {'16-bit':<12} {'32-bit':<12} {'64-bit':<12}")
    print("-" * 68)

    # Dealer COT
    dealer_8 = 2 * 4 + 2 * 16 * 2 + 2 * 2  # 8-bit
    dealer_16 = 4 * 4 + 4 * 16 * 2 + 6 * 2  # 16-bit
    dealer_32 = 8 * 4 + 8 * 16 * 2 + 14 * 2  # 32-bit
    dealer_64 = 16 * 4 + 16 * 16 * 2 + 30 * 2  # 64-bit
    print(f"{'Dealer COT':<20} {dealer_8:<12} {dealer_16:<12} {dealer_32:<12} {dealer_64:<12}")

    # crypten SPK (text 64-bit)
    crypten_spk = 6 * 64 * 2  # text 768 bits
    print(f"{'crypten SPK':<20} {crypten_spk:<12} {crypten_spk:<12} {crypten_spk:<12} {crypten_spk:<12}")

    print(f"\ntextbit: bits")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
