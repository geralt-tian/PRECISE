#!/usr/bin/env python3
"""text ReLU comparisontest"""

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
    batch_size = 100
    bitwidth = 64
    radix_base = 4

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    if party == 0:
        print("=" * 60)
        print(f"ReLU comparison (batch={batch_size})")
        print("=" * 60)

    # text ReLU
    x_enc = crypten.cryptensor(x_plain)
    comm.get().barrier()
    crypten.reset_communication_stats()
    start = time.time()
    _ = relu_original(x_enc)
    orig_time = time.time() - start
    orig_stats = crypten.get_communication_stats()

    if party == 0:
        print(f"text ReLU:")
        print(f"  text: {orig_time*1000:.1f} ms (textoffline)")
        print(f"  communication: {orig_stats['bytes']/1024:.1f} KB")
        print(f"  text: {orig_stats['rounds']}")

    # Millionaire ReLU
    start = time.time()
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    offline = time.time() - start
    mat = p0 if party == 0 else p1
    mat_bytes = sum(
        v.numel() * v.element_size()
        for c in ['ot', 'triples', 'b2a', 'mul']
        for v in mat[c].values()
        if isinstance(v, torch.Tensor)
    )

    setup_dealer_relu(mat, bitwidth, radix_base)
    x_enc = crypten.cryptensor(x_plain)
    comm.get().barrier()
    crypten.reset_communication_stats()
    start = time.time()
    _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)
    online = time.time() - start
    mill_stats = crypten.get_communication_stats()

    if party == 0:
        print(f"\nMillionaire ReLU:")
        print(f"  offlinetext: {offline*1000:.1f} ms")
        print(f"  offlinetext: {mat_bytes/1024:.1f} KB/text")
        print(f"  online time: {online*1000:.1f} ms")
        print(f"  onlinecommunication: {mill_stats['bytes']/1024:.1f} KB")
        print(f"  onlinetext: {mill_stats['rounds']}")
        print(f"  total time: {(offline+online)*1000:.1f} ms")

        print("\n" + "=" * 60)
        print("comparison:")
        print(f"  onlinecommunicationtext: {(1-mill_stats['bytes']/orig_stats['bytes'])*100:.1f}%")
        print(f"  text: {orig_stats['rounds'] - mill_stats['rounds']}")
        print("=" * 60)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
