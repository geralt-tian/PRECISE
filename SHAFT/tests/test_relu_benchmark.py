#!/usr/bin/env python3
"""
ReLU textcomparisontexttest

comparison:
1. text CrypTen ReLU
2. Millionaire ReLU (text)

textmetric:
- offlinetext(textgenerate)
- online time
- total time
- onlinecommunicationtext
- onlinecommunicationtext
- offlinetext
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc import MPCTensor

from crypten.mpc.primitives.millionaire import (
    Dealer,
    relu_millionaire_dealer,
    setup_dealer_relu,
)

from multiprocess_launcher import MultiProcessLauncher


def relu_original(x: MPCTensor) -> MPCTensor:
    """text CrypTen ReLU"""
    return x * x.ge(0)


def count_packed_bytes(material: dict) -> int:
    """computetext"""
    total = 0
    for cat in ['ot', 'triples', 'b2a', 'mul']:
        if cat in material:
            for val in material[cat].values():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
    return total


def run_benchmark():
    party = comm.get().get_rank()

    # parameters
    bitwidth = 64
    radix_base = 4
    batch_size = 1000
    num_warmup = 2
    num_runs = 5

    if party == 0:
        print("\n" + "=" * 70)
        print("ReLU textcomparisontexttest")
        print("=" * 70)
        print(f"parameters: batch_size={batch_size}, bitwidth={bitwidth}, radix_base={radix_base}")
        print(f"warmuptext: {num_warmup}, testtext: {num_runs}")
        print("=" * 70)

    # texttestdata
    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    # ========== 1. text CrypTen ReLU ==========
    if party == 0:
        print("\n[1] text CrypTen ReLU")
        print("-" * 50)

    # warmup
    for _ in range(num_warmup):
        x_enc = crypten.cryptensor(x_plain)
        _ = relu_original(x_enc)

    # text
    orig_times = []
    orig_comm_bytes = []
    orig_comm_rounds = []

    for run in range(num_runs):
        x_enc = crypten.cryptensor(x_plain)

        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        result = relu_original(x_enc)
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        comm.get().barrier()

        orig_times.append(elapsed)
        orig_comm_bytes.append(stats['bytes'])
        orig_comm_rounds.append(stats['rounds'])

    avg_orig_time = sum(orig_times) / num_runs
    avg_orig_bytes = sum(orig_comm_bytes) / num_runs
    avg_orig_rounds = sum(orig_comm_rounds) / num_runs

    if party == 0:
        print(f"  total time (textoffline): {avg_orig_time * 1000:.2f} ms")
        print(f"  communicationtext: {avg_orig_bytes / 1024:.2f} KB")
        print(f"  communicationtext: {avg_orig_rounds:.0f}")

    # ========== 2. Millionaire ReLU (text) - textoffline/online ==========
    if party == 0:
        print("\n[2] Millionaire ReLU (text)")
        print("-" * 50)

    # 2.1 textofflinestage
    offline_times = []
    offline_bytes_list = []

    for _ in range(num_runs):
        start = time.time()
        p0_mat, p1_mat = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        offline_time = time.time() - start
        offline_times.append(offline_time)

        mat = p0_mat if party == 0 else p1_mat
        offline_bytes_list.append(count_packed_bytes(mat))

    avg_offline_time = sum(offline_times) / num_runs
    avg_offline_bytes = sum(offline_bytes_list) / num_runs

    if party == 0:
        print(f"  offlinetext (textgenerate): {avg_offline_time * 1000:.2f} ms")
        print(f"  offlinetext: {avg_offline_bytes / 1024:.2f} KB (text)")

    # 2.2 warmuponlinestage
    for _ in range(num_warmup):
        p0_mat, p1_mat = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        mat = p0_mat if party == 0 else p1_mat
        setup_dealer_relu(mat, bitwidth, radix_base)
        x_enc = crypten.cryptensor(x_plain)
        _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)

    # 2.3 textonlinestage
    online_times = []
    online_comm_bytes = []
    online_comm_rounds = []

    for run in range(num_runs):
        # offline:generatetext(textonline time)
        p0_mat, p1_mat = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        mat = p0_mat if party == 0 else p1_mat
        setup_dealer_relu(mat, bitwidth, radix_base)

        x_enc = crypten.cryptensor(x_plain)

        # online:text ReLU compute
        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        result = relu_millionaire_dealer(x_enc, bitwidth, radix_base)
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        comm.get().barrier()

        online_times.append(elapsed)
        online_comm_bytes.append(stats['bytes'])
        online_comm_rounds.append(stats['rounds'])

    avg_online_time = sum(online_times) / num_runs
    avg_online_bytes = sum(online_comm_bytes) / num_runs
    avg_online_rounds = sum(online_comm_rounds) / num_runs
    avg_total_time = avg_offline_time + avg_online_time

    if party == 0:
        print(f"  online time: {avg_online_time * 1000:.2f} ms")
        print(f"  onlinecommunicationtext: {avg_online_bytes / 1024:.2f} KB")
        print(f"  onlinecommunicationtext: {avg_online_rounds:.0f}")
        print(f"  total time (offline+online): {avg_total_time * 1000:.2f} ms")

    # ========== 3. comparisontext ==========
    if party == 0:
        print("\n" + "=" * 70)
        print("comparisontext")
        print("=" * 70)

        print(f"\n{'metric':<25} | {'text ReLU':>15} | {'Millionaire':>15} | {'comparison':>15}")
        print("-" * 75)

        # textcomparison
        print(f"{'offlinetext':<25} | {'N/A':>15} | {avg_offline_time*1000:>12.2f} ms | {'-':>15}")
        print(f"{'online time':<25} | {avg_orig_time*1000:>12.2f} ms | {avg_online_time*1000:>12.2f} ms | ", end="")
        if avg_online_time < avg_orig_time:
            print(f"{avg_orig_time/avg_online_time:>12.2f}x text")
        else:
            print(f"{avg_online_time/avg_orig_time:>12.2f}x text")

        print(f"{'total time (textoffline)':<25} | {avg_orig_time*1000:>12.2f} ms | {avg_total_time*1000:>12.2f} ms | ", end="")
        if avg_total_time < avg_orig_time:
            print(f"{avg_orig_time/avg_total_time:>12.2f}x text")
        else:
            print(f"{avg_total_time/avg_orig_time:>12.2f}x text")

        print("-" * 75)

        # communicationtextcomparison
        print(f"{'offlinetext (text)':<25} | {'N/A':>15} | {avg_offline_bytes/1024:>12.2f} KB | {'-':>15}")
        print(f"{'onlinecommunicationtext':<25} | {avg_orig_bytes/1024:>12.2f} KB | {avg_online_bytes/1024:>12.2f} KB | ", end="")
        comm_ratio = avg_online_bytes / avg_orig_bytes
        if comm_ratio < 1:
            print(f"{(1-comm_ratio)*100:>11.1f}% text")
        else:
            print(f"{(comm_ratio-1)*100:>11.1f}% text")

        print("-" * 75)

        # textcomparison
        print(f"{'onlinecommunicationtext':<25} | {avg_orig_rounds:>15.0f} | {avg_online_rounds:>15.0f} | ", end="")
        if avg_online_rounds < avg_orig_rounds:
            print(f"{avg_orig_rounds - avg_online_rounds:>12.0f} text")
        else:
            print(f"{avg_online_rounds - avg_orig_rounds:>12.0f} text")

        print("=" * 70)

        # correcttextverify
        print("\ncorrecttextverify:")
        x_enc = crypten.cryptensor(x_plain)
        relu_true = torch.relu(x_plain)

        relu_orig_result = relu_original(x_enc).get_plain_text()

        p0_mat, p1_mat = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
        mat = p0_mat if party == 0 else p1_mat
        setup_dealer_relu(mat, bitwidth, radix_base)
        x_enc = crypten.cryptensor(x_plain)
        relu_mill_result = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text()

        orig_error = (relu_orig_result - relu_true).abs().max()
        mill_error = (relu_mill_result - relu_true).abs().max()
        orig_acc = ((relu_orig_result > 0) == (relu_true > 0)).float().mean() * 100
        mill_acc = ((relu_mill_result > 0) == (relu_true > 0)).float().mean() * 100

        print(f"  text ReLU   - text: {orig_error:.6f}, textcorrecttext: {orig_acc:.2f}%")
        print(f"  Millionaire - text: {mill_error:.6f}, textcorrecttext: {mill_acc:.2f}%")

        print("\n" + "=" * 70)
        print("testcomplete")
        print("=" * 70)


def main():
    launcher = MultiProcessLauncher(2, run_benchmark)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
