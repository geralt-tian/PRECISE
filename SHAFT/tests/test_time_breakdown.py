#!/usr/bin/env python3
"""
ReLU textcomparison - texttotal timetextonline time
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc.primitives.millionaire import Dealer, relu_millionaire_dealer, setup_dealer_relu
from multiprocess_launcher import MultiProcessLauncher


def relu_original(x):
    return x * x.ge(0)


def run():
    party = comm.get().get_rank()
    batch_size = 10000
    bitwidth = 64
    radix_base = 4
    num_runs = 3

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    if party == 0:
        print("=" * 70)
        print(f"ReLU textcomparison (batch={batch_size}, {num_runs} text)")
        print("=" * 70)

    # ========== text ReLU ==========
    orig_times = []
    for _ in range(num_runs):
        x_enc = crypten.cryptensor(x_plain)
        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        _ = relu_original(x_enc)
        orig_times.append(time.time() - start)

        stats = crypten.get_communication_stats()

    avg_orig = sum(orig_times) / num_runs
    orig_comm_bytes = stats['bytes']  # savetextcommunicationtext

    if party == 0:
        print(f"\n[text CrypTen ReLU]")
        print(f"  total time: {avg_orig*1000:.2f} ms (textofflinestage)")
        print(f"  communicationtext: {stats['bytes']/1024:.2f} KB")
        print(f"  text: {stats['rounds']}")

    # ========== Millionaire ReLU - text1: text ==========
    offline_times = []
    online_times = []
    mat_bytes_list = []

    for _ in range(num_runs):
        # offlinestage (textgenerate)
        start = time.time()
        p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        offline_time = time.time() - start
        offline_times.append(offline_time)

        mat = p0 if party == 0 else p1
        mat_bytes = sum(
            v.numel() * v.element_size()
            for c in ['ot', 'triples', 'b2a', 'mul']
            for v in mat[c].values()
            if isinstance(v, torch.Tensor)
        )
        mat_bytes_list.append(mat_bytes)

        # textprotocol
        setup_dealer_relu(mat, bitwidth, radix_base)
        x_enc = crypten.cryptensor(x_plain)

        # onlinestage (ReLU compute)
        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)
        online_time = time.time() - start
        online_times.append(online_time)

        stats = crypten.get_communication_stats()

    avg_offline = sum(offline_times) / num_runs
    avg_online = sum(online_times) / num_runs
    avg_total = avg_offline + avg_online
    avg_mat_bytes = sum(mat_bytes_list) / num_runs
    mill_comm_bytes = stats['bytes']  # save Millionaire communicationtext

    if party == 0:
        print(f"\n[Millionaire ReLU (text)]")
        print(f"  offlinetext: {avg_offline*1000:.2f} ms (textgenerate)")
        print(f"  online time: {avg_online*1000:.2f} ms (ReLU compute)")
        print(f"  total time:   {avg_total*1000:.2f} ms (offline+online)")
        print(f"  offlinetext: {avg_mat_bytes/1024:.2f} KB/text")
        print(f"  onlinecommunication: {stats['bytes']/1024:.2f} KB")
        print(f"  onlinetext: {stats['rounds']}")

    # ========== Millionaire ReLU - text2: texttotal time ==========
    total_times = []

    for _ in range(num_runs):
        # text (includestextgenerate)
        start = time.time()

        # offline:generatetext
        p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        mat = p0 if party == 0 else p1
        setup_dealer_relu(mat, bitwidth, radix_base)

        # online:ReLU compute
        x_enc = crypten.cryptensor(x_plain)
        comm.get().barrier()
        _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)

        total_time = time.time() - start
        total_times.append(total_time)

    avg_total_direct = sum(total_times) / num_runs

    if party == 0:
        print(f"\n[verify] texttotal time: {avg_total_direct*1000:.2f} ms")

    # ========== comparisontext ==========
    if party == 0:
        print("\n" + "=" * 70)
        print("comparisontext")
        print("=" * 70)
        print(f"{'metric':<20} | {'text ReLU':>15} | {'Millionaire':>15}")
        print("-" * 55)
        print(f"{'offlinetext':<20} | {'N/A':>15} | {avg_offline*1000:>12.2f} ms")
        print(f"{'online time':<20} | {avg_orig*1000:>12.2f} ms | {avg_online*1000:>12.2f} ms")
        print(f"{'total time':<20} | {avg_orig*1000:>12.2f} ms | {avg_total*1000:>12.2f} ms")
        print("-" * 55)
        print(f"{'offlinetext':<20} | {'N/A':>15} | {avg_mat_bytes/1024:>12.2f} KB")
        print(f"{'onlinecommunication':<20} | {stats['bytes']/1024:>12.2f} KB | {stats['bytes']/1024:>12.2f} KB")

        # communicationtext
        orig_bytes = 45.3 * 1024  # texttestgottext
        mill_bytes = stats['bytes']
        comm_save = (1 - mill_bytes / orig_bytes) * 100

        print("-" * 55)
        print(f"onlinecommunicationtext: {comm_save:.1f}%")
        print("=" * 70)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
