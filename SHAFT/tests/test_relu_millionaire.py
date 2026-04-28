#!/usr/bin/env python3
"""
ReLU textcomparisontest:text CrypTen vs Millionaire protocol (2PC text)

testtext:
1. correcttextverify
2. online/offlinecommunicationtext
3. onlinecommunicationtext
4. onlinecomputetext

runtext:
    cd ./SHAFT && python3 tests/test_relu_millionaire.py
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc import MPCTensor
from crypten.mpc.primitives import ArithmeticSharedTensor

# Millionaire protocol
from crypten.mpc.primitives.millionaire import (
    Dealer,
    MillionaireConfig,
    relu_millionaire_dealer,
    setup_dealer_relu,
)
from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked

from multiprocess_launcher import MultiProcessLauncher


def relu_original(x: MPCTensor) -> MPCTensor:
    """text CrypTen ReLU text"""
    return x * x.ge(0)


def measure_offline_phase(bitwidth: int, radix_base: int, batch_size: int):
    """textofflinestage(Dealer textcompute)- includestext"""
    start = time.time()

    # text generate_for_relu generatetext (text B2A text)
    p0_material, p1_material = Dealer.generate_for_relu(
        bitwidth, radix_base, batch_size
    )

    offline_time = time.time() - start

    def count_material_bytes(material):
        total = 0
        if 'ot' in material:
            for key, val in material['ot'].items():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        if 'triples' in material:
            for key, val in material['triples'].items():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        if 'b2a' in material:
            for key, val in material['b2a'].items():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        if 'mul' in material:
            for key, val in material['mul'].items():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        return total

    p0_bytes = count_material_bytes(p0_material)
    p1_bytes = count_material_bytes(p1_material)
    offline_bytes = p0_bytes + p1_bytes

    return offline_time, offline_bytes, p0_material, p1_material


def count_theoretical_rounds(bitwidth: int, radix_base: int):
    """computetextcommunicationtext"""
    config = MillionaireConfig(bitwidth=bitwidth, radix_base=radix_base)
    num_digits = config.num_digits

    ot_rounds = 2
    and_tree_layers = 0
    n = num_digits
    while n > 1:
        n = (n + 1) // 2
        and_tree_layers += 1

    and_rounds = and_tree_layers
    msb_rounds = ot_rounds + and_rounds
    b2a_rounds = 1
    mul_rounds = 1
    total_rounds = msb_rounds + b2a_rounds + mul_rounds

    return {
        'ot_rounds': ot_rounds,
        'and_tree_layers': and_tree_layers,
        'and_rounds': and_rounds,
        'msb_rounds': msb_rounds,
        'b2a_rounds': b2a_rounds,
        'mul_rounds': mul_rounds,
        'total_rounds': total_rounds,
        'num_digits': num_digits
    }


def run_test():
    """texttestfunction - textrun"""
    party = comm.get().get_rank()
    world_size = comm.get().get_world_size()

    # parameters
    bitwidth = 64
    radix_base = 4
    batch_size = 100
    num_runs = 5

    if party == 0:
        print(f"\nParty {party}/{world_size} initialized")
        print(f"Running in {'2PC mode' if world_size >= 2 else 'single-party mode'}")
        print(f"Parameters: bitwidth={bitwidth}, radix_base={radix_base}, batch_size={batch_size}")

    # ========== 1. offlinestage - Millionaire ReLU ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("1. offlinestage (Dealer textcompute) - Millionaire ReLU")
        print("=" * 80)

    offline_time, offline_bytes, p0_material, p1_material = measure_offline_phase(
        bitwidth, radix_base, batch_size
    )
    material = p0_material if party == 0 else p1_material

    if party == 0:
        print(f"offlinetext: {offline_time*1000:.2f} ms")
        print(f"offlinecommunicationtext: {offline_bytes / 1024:.2f} KB (Dealer -> text)")
        print(f"  - OT text: {material['ot']['messages'].shape if party == 0 else 'N/A'}")
        print(f"  - AND Triples: {material['triples']['a'].numel()}")
        print(f"  - B2A text: {material['b2a']['rA'].numel()}")
        print(f"  - text Triples: {material['mul']['a'].numel()}")

    # ========== 2. correcttextverify ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("2. correcttextverify")
        print("=" * 80)

    # generatetexttest
    _, _, p0_test, p1_test = measure_offline_phase(bitwidth, radix_base, 500)
    test_material = p0_test if party == 0 else p1_test

    test_values = [-10.0, -5.0, -1.0, -0.5, -0.01, 0.0, 0.01, 0.5, 1.0, 5.0, 10.0]

    all_correct = True
    max_error = 0.0

    if party == 0:
        print(f"{'x':>10} | {'text':>10} | {'text':>10} | {'Millionaire':>12} | {'text':>10} | {'text'}")
        print("-" * 80)

    for i, val in enumerate(test_values):
        torch.manual_seed(42)
        x_plain = torch.tensor([val], dtype=torch.float)
        x_enc = crypten.cryptensor(x_plain)

        relu_true = max(0.0, val)
        relu_orig = relu_original(x_enc).get_plain_text().item()

        # textgeneratetext(text)
        _, _, p0_single, p1_single = measure_offline_phase(bitwidth, radix_base, 10)
        single_material = p0_single if party == 0 else p1_single
        setup_dealer_relu(single_material, bitwidth, radix_base)
        relu_mill = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text().item()

        error_mill = abs(relu_mill - relu_true)
        max_error = max(max_error, error_mill)

        correct = error_mill < 0.01
        status = "✓" if correct else "✗"
        if not correct:
            all_correct = False

        if party == 0:
            print(f"{val:>10.4f} | {relu_true:>10.4f} | {relu_orig:>10.4f} | {relu_mill:>12.4f} | {error_mill:>10.6f} | {status}")

    if party == 0:
        print("-" * 80)
        print(f"text: {max_error:.6f}")
        print(f"correcttext: {'textpassed ✓' if all_correct else 'texterror ✗'}")

    # ========== 3. textcorrecttextverify ==========
    if party == 0:
        print("\n" + "=" * 80)
        print(f"3. textcorrecttextverify (batch_size={batch_size})")
        print("=" * 80)

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10
    relu_true = torch.relu(x_plain)

    x_enc = crypten.cryptensor(x_plain)
    relu_orig = relu_original(x_enc).get_plain_text()

    # text(text)
    _, _, p0_batch, p1_batch = measure_offline_phase(bitwidth, radix_base, batch_size)
    batch_material = p0_batch if party == 0 else p1_batch
    setup_dealer_relu(batch_material, bitwidth, radix_base)
    relu_mill = relu_millionaire_dealer(x_enc, bitwidth, radix_base).get_plain_text()

    error_orig = (relu_orig - relu_true).abs()
    error_mill = (relu_mill - relu_true).abs()

    if party == 0:
        print(f"text ReLU     - text: {error_orig.max():.6f}, text: {error_orig.mean():.6f}")
        print(f"Millionaire   - text: {error_mill.max():.6f}, text: {error_mill.mean():.6f}")

        sign_correct_orig = ((relu_orig > 0) == (relu_true > 0)).float().mean()
        sign_correct_mill = ((relu_mill > 0) == (relu_true > 0)).float().mean()

        print(f"text ReLU     - textcorrecttext: {sign_correct_orig*100:.2f}%")
        print(f"Millionaire   - textcorrecttext: {sign_correct_mill*100:.2f}%")

    # ========== 4. onlinestage - Millionaire ReLU ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("4. onlinestage - Millionaire ReLU (textonline time)")
        print("=" * 80)

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10
    x_enc = crypten.cryptensor(x_plain)

    # warmup
    _, _, p0_warm, p1_warm = measure_offline_phase(bitwidth, radix_base, batch_size)
    warm_material = p0_warm if party == 0 else p1_warm
    setup_dealer_relu(warm_material, bitwidth, radix_base)
    _ = relu_millionaire_dealer(x_enc, bitwidth, radix_base)

    # text
    online_times = []
    online_comm_stats = []

    for run in range(num_runs):
        # text
        _, _, p0_run, p1_run = measure_offline_phase(bitwidth, radix_base, batch_size)
        run_material = p0_run if party == 0 else p1_run

        setup_dealer_relu(run_material, bitwidth, radix_base)

        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        result = relu_millionaire_dealer(x_enc, bitwidth, radix_base)
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        comm.get().barrier()

        online_times.append(elapsed)
        online_comm_stats.append(stats)

    avg_online_time = sum(online_times) / num_runs
    avg_bytes = sum(s['bytes'] for s in online_comm_stats) / num_runs
    avg_rounds = sum(s['rounds'] for s in online_comm_stats) / num_runs

    if party == 0:
        print(f"online time: {avg_online_time*1000:.2f} ms (avg of {num_runs} runs)")
        print(f"onlinecommunicationtext: {avg_bytes/1024:.2f} KB")
        print(f"onlinetext: {avg_rounds:.0f}")

    # ========== 5. onlinestage - text ReLU ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("5. onlinestage - text ReLU")
        print("=" * 80)

    # warmup
    _ = relu_original(x_enc)

    orig_times = []
    orig_comm_stats = []

    for run in range(num_runs):
        comm.get().barrier()
        crypten.reset_communication_stats()

        start = time.time()
        _ = relu_original(x_enc)
        elapsed = time.time() - start

        stats = crypten.get_communication_stats()
        comm.get().barrier()

        orig_times.append(elapsed)
        orig_comm_stats.append(stats)

    avg_orig_time = sum(orig_times) / num_runs
    avg_orig_bytes = sum(s['bytes'] for s in orig_comm_stats) / num_runs
    avg_orig_rounds = sum(s['rounds'] for s in orig_comm_stats) / num_runs

    if party == 0:
        print(f"text ReLU text: {avg_orig_time*1000:.2f} ms (avg of {num_runs} runs)")
        print(f"text ReLU communicationtext: {avg_orig_bytes/1024:.2f} KB")
        print(f"text ReLU text: {avg_orig_rounds:.0f}")

    # ========== 6. textanalysis ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("6. textcommunicationtextanalysis (Millionaire ReLU)")
        print("=" * 80)
        rounds_info = count_theoretical_rounds(bitwidth, radix_base)
        print(f"Radix digits: {rounds_info['num_digits']}")
        print(f"OT text: {rounds_info['ot_rounds']}")
        print(f"AND text: {rounds_info['and_tree_layers']}")
        print(f"AND text: {rounds_info['and_rounds']}")
        print(f"MSB text: {rounds_info['msb_rounds']}")
        print(f"B2A text: {rounds_info['b2a_rounds']}")
        print(f"text: {rounds_info['mul_rounds']}")
        print(f"ReLU text (text): {rounds_info['total_rounds']}")

    # ========== 7. text ==========
    if party == 0:
        print("\n" + "=" * 80)
        print("7. text")
        print("=" * 80)
        print(f"\n{'metric':<20} | {'text ReLU':>15} | {'Millionaire':>15}")
        print("-" * 60)
        print(f"{'offlinetext':<20} | {'-':>15} | {offline_time*1000:>12.2f} ms")
        print(f"{'offlinecommunication (text)':<20} | {'-':>15} | {offline_bytes/1024:>12.2f} KB")
        print(f"{'online time':<20} | {avg_orig_time*1000:>12.2f} ms | {avg_online_time*1000:>12.2f} ms")
        print(f"{'onlinecommunication':<20} | {avg_orig_bytes/1024:>12.2f} KB | {avg_bytes/1024:>12.2f} KB")
        print(f"{'onlinetext':<20} | {avg_orig_rounds:>15.0f} | {avg_rounds:>15.0f}")
        print("-" * 60)

        if avg_online_time > 0:
            print(f"\nonline timespeedup: {avg_orig_time/avg_online_time:.2f}x")
        if avg_bytes > 0 and avg_orig_bytes > 0:
            comm_ratio = avg_bytes / avg_orig_bytes
            if comm_ratio < 1:
                print(f"onlinecommunicationtext: {(1 - comm_ratio)*100:.1f}%")
            else:
                print(f"onlinecommunicationtext: {(comm_ratio - 1)*100:.1f}%")

        print("\n" + "=" * 80)
        print("testcomplete")
        print("=" * 80)


def main():
    """text2PCtest"""
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
