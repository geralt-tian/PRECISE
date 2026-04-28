#!/usr/bin/env python3
"""
text 2PC texttest

text:
  text 1 (Party 0): python test_remote_2pc.py --rank 0 --master_ip <IP> --master_port 29500
  text 2 (Party 1): python test_remote_2pc.py --rank 1 --master_ip <IP> --master_port 29500

text 2PC test:
  python test_remote_2pc.py --local
"""

import sys
sys.path.insert(0, './SHAFT')

import argparse
import os
import torch
import time
import crypten
import crypten.communicator as comm


def run_benchmark():
    """run ReLU texttest"""
    from crypten.mpc.primitives.millionaire import Dealer, relu_millionaire_dealer, setup_dealer_relu

    party = comm.get().get_rank()
    world_size = comm.get().get_world_size()
    batch_size = 10000
    bitwidth = 64
    radix_base = 4
    num_runs = 3

    if party == 0:
        print(f"\n{'=' * 70}")
        print(f"2PC ReLU texttest")
        print(f"  World size: {world_size}")
        print(f"  Batch size: {batch_size}")
        print(f"  Runs: {num_runs}")
        print(f"{'=' * 70}")

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    # ========== text CrypTen ReLU ==========
    def relu_original(x):
        return x * x.ge(0)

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

    if party == 0:
        print(f"\n[text CrypTen ReLU]")
        print(f"  online time: {avg_orig*1000:.2f} ms")
        print(f"  communicationtext: {stats['bytes']/1024:.2f} KB")
        print(f"  text: {stats['rounds']}")

    # ========== Millionaire ReLU ==========
    offline_times = []
    online_times = []

    for _ in range(num_runs):
        # offlinestage
        start = time.time()
        p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        offline_time = time.time() - start
        offline_times.append(offline_time)

        mat = p0 if party == 0 else p1
        setup_dealer_relu(mat, bitwidth, radix_base)

        # onlinestage
        x_enc = crypten.cryptensor(x_plain)
        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)
        online_time = time.time() - start
        online_times.append(online_time)

        stats = crypten.get_communication_stats()

    avg_offline = sum(offline_times) / num_runs
    avg_online = sum(online_times) / num_runs

    if party == 0:
        print(f"\n[Millionaire ReLU (Dealer)]")
        print(f"  offlinetext: {avg_offline*1000:.2f} ms")
        print(f"  online time: {avg_online*1000:.2f} ms")
        print(f"  onlinecommunication: {stats['bytes']/1024:.2f} KB")
        print(f"  onlinetext: {stats['rounds']}")

        print(f"\n{'=' * 70}")
        print(f"comparisontext")
        print(f"{'=' * 70}")
        print(f"  text ReLU online time: {avg_orig*1000:.2f} ms")
        print(f"  Millionaire online time: {avg_online*1000:.2f} ms")
        print(f"  speedup: {avg_orig/avg_online:.2f}x")
        print(f"{'=' * 70}")


def main():
    parser = argparse.ArgumentParser(description="2PC ReLU Performance Test")
    parser.add_argument("--rank", type=int, default=0, help="Party rank (0 or 1)")
    parser.add_argument("--master_ip", type=str, default="127.0.0.1", help="Master IP address")
    parser.add_argument("--master_port", type=int, default=29500, help="Master port")
    parser.add_argument("--local", action="store_true", help="Run local 2PC test")
    args = parser.parse_args()

    if args.local:
        # text 2PC test
        from multiprocess_launcher import MultiProcessLauncher
        launcher = MultiProcessLauncher(2, run_benchmark)
        launcher.start()
        launcher.join()
    else:
        # text 2PC test
        os.environ["WORLD_SIZE"] = "2"
        os.environ["RANK"] = str(args.rank)
        os.environ["RENDEZVOUS"] = f"tcp://{args.master_ip}:{args.master_port}"

        print(f"Party {args.rank} connecting to {args.master_ip}:{args.master_port}...")
        crypten.init()
        run_benchmark()


if __name__ == "__main__":
    main()
