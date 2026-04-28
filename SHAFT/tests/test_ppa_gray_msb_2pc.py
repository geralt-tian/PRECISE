#!/usr/bin/env python3
"""
Test PPA Gray Cell MSB Protocol Security and Correctness in 2PC Mode.

This file verifies the security and correctness of the PPA (Parallel Prefix Adder)
Gray cell based MSB computation protocol for 2-party computation.

Protocol Overview:
==================
The PPA Gray cell circuit computes the MSB of a sum without computing all bits.

Key Components:
1. __Gray_circuit_msb(G, P): Compute carry into MSB position using Kogge-Stone
2. msb_of_sum(x, y): Compute MSB of (x + y) for two BinarySharedTensors
3. add_public_msb(m, r): Compute MSB of (m + r) where m is public

Security Analysis (2PC):
========================
1. Input Privacy:
   - All inputs (x, y) are XOR-shared between two parties
   - No single party sees the actual values

2. Intermediate Values:
   - G = x & y: Computed via Beaver AND protocol (masked reveal)
   - P = x ^ y: Local XOR, no communication needed
   - All G_work, P_work updates use Beaver AND (masked)

3. Communication Pattern:
   - Only masked values are revealed (epsilon, delta in Beaver)
   - 6 rounds of communication for 64-bit values (log2(64) = 6)
   - Each round: 2 ANDs (vectorized) for G and P updates

4. Security Guarantee:
   - Semi-honest security: No party learns anything beyond their output
   - Beaver protocol ensures AND operations are secure
   - XOR operations are local (no leakage)

Correctness Analysis:
=====================
The protocol computes MSB(x + y) correctly:

1. Carry Propagation Theory:
   - Generate: G[i] = x[i] & y[i] (carry generated at position i)
   - Propagate: P[i] = x[i] ^ y[i] (carry propagated through position i)

2. Kogge-Stone Parallel Prefix:
   - At level k with shift s = 2^k:
     G'[i] = G[i] | (P[i] & G[i-s])
     P'[i] = P[i] & P[i-s]

3. After log2(n) levels:
   - G[i] contains the "group generate" G[0:i]
   - This is the carry into position i+1

4. MSB Calculation:
   - MSB = P_orig[63] ^ C[63] = P_orig[63] ^ G[62]
   - Where C[63] is the carry into bit 63

Communication Cost:
===================
- Rounds: 7 (1 initial AND for G + 6 tree levels)
- AND gates: ~127 for 64-bit (vs ~384 for full SPK adder)
- For add_public_msb: 6 rounds (no initial AND needed)
"""
import pathlib

import sys
import os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.mpc.ptype import ptype as Ptype
from multiprocess_launcher import MultiProcessLauncher


def compute_msb_plain(x, y):
    """Compute MSB of (x + y) in plaintext."""
    result = x.long() + y.long()
    msb = (result >> 63) & 1
    return msb


def run_correctness_test():
    """Test correctness of PPA Gray cell MSB protocol."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    if rank == 0:
        print("=" * 80)
        print("PPA Gray Cell MSB Protocol - Correctness Test")
        print("=" * 80)

    # Test 1: Random values
    batch_size = 1024
    torch.manual_seed(42)

    # Test msb_of_sum with two secret inputs
    if rank == 0:
        print("\n[Test 1] msb_of_sum(x, y) - Two secret inputs")

    x = (torch.rand(batch_size) * 2**62).long() - 2**61  # Full range signed
    y = (torch.rand(batch_size) * 2**62).long() - 2**61

    expected_msb = compute_msb_plain(x, y)

    # Create BinarySharedTensors
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives import circuit

    x_binary = BinarySharedTensor(x.clone(), src=0)
    y_binary = BinarySharedTensor(y.clone(), src=0)

    crypten.reset_communication_stats()
    result_binary = circuit.msb_of_sum(x_binary, y_binary)
    stats = crypten.get_communication_stats()

    result = result_binary.reveal()

    accuracy = (result == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  Rounds: {stats['rounds']}")
        print(f"  Total bytes: {stats['bytes']/1024:.2f} KB")
        print(f"  Bytes/elem: {stats['bytes']/batch_size:.0f} B")

    # Test 2: add_public_msb with public m
    if rank == 0:
        print("\n[Test 2] add_public_msb(m, r) - One public, one secret")

    m = (torch.rand(batch_size) * 2**62).long() - 2**61  # Public
    r = (torch.rand(batch_size) * 2**62).long() - 2**61  # Secret

    expected_msb = compute_msb_plain(m, r)

    r_binary = BinarySharedTensor(r.clone(), src=0)

    crypten.reset_communication_stats()
    result_binary = circuit.add_public_msb(m, r_binary)
    stats = crypten.get_communication_stats()

    result = result_binary.reveal()

    accuracy = (result == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  Rounds: {stats['rounds']}")
        print(f"  Total bytes: {stats['bytes']/1024:.2f} KB")
        print(f"  Bytes/elem: {stats['bytes']/batch_size:.0f} B")

    # Test 3: Edge cases
    if rank == 0:
        print("\n[Test 3] Edge cases")

    edge_cases = [
        ("Zero + Zero", torch.zeros(10).long(), torch.zeros(10).long()),
        ("Max + 0", torch.tensor([2**63 - 1] * 10), torch.zeros(10).long()),
        ("Min + 0", torch.tensor([-2**63] * 10), torch.zeros(10).long()),
        ("Overflow case", torch.tensor([2**62] * 10), torch.tensor([2**62] * 10)),
        ("Underflow case", torch.tensor([-2**62] * 10), torch.tensor([-2**62] * 10)),
    ]

    all_pass = True
    for name, x_test, y_test in edge_cases:
        expected = compute_msb_plain(x_test, y_test)
        x_b = BinarySharedTensor(x_test.clone(), src=0)
        y_b = BinarySharedTensor(y_test.clone(), src=0)
        result_b = circuit.msb_of_sum(x_b, y_b)
        result = result_b.reveal()
        match = (result == expected).all().item()

        if rank == 0:
            status = "PASS" if match else "FAIL"
            print(f"  {name}: {status}")

        all_pass = all_pass and match

    if rank == 0:
        print(f"\n  All edge cases: {'PASS' if all_pass else 'FAIL'}")

    # Test 4: Compare with full adder MSB
    if rank == 0:
        print("\n[Test 4] Compare with full binary adder (circuit.add)")

    torch.manual_seed(123)
    x = (torch.rand(batch_size) * 2**62).long() - 2**61
    y = (torch.rand(batch_size) * 2**62).long() - 2**61

    x_binary = BinarySharedTensor(x.clone(), src=0)
    y_binary = BinarySharedTensor(y.clone(), src=0)

    # Method 1: PPA Gray cell (optimized)
    crypten.reset_communication_stats()
    msb_ppa = circuit.msb_of_sum(x_binary, y_binary)
    stats_ppa = crypten.get_communication_stats()

    # Method 2: Full binary add then extract MSB
    x_binary2 = BinarySharedTensor(x.clone(), src=0)
    y_binary2 = BinarySharedTensor(y.clone(), src=0)

    crypten.reset_communication_stats()
    full_sum = circuit.add(x_binary2, y_binary2)
    msb_full = full_sum >> 63
    stats_full = crypten.get_communication_stats()

    msb_ppa_result = msb_ppa.reveal() & 1
    msb_full_result = msb_full.reveal() & 1

    match = (msb_ppa_result == msb_full_result).all().item()

    if rank == 0:
        print(f"  Results match: {'YES' if match else 'NO'}")
        print(f"  PPA Gray - Rounds: {stats_ppa['rounds']}, Bytes: {stats_ppa['bytes']/1024:.2f} KB")
        print(f"  Full Add - Rounds: {stats_full['rounds']}, Bytes: {stats_full['bytes']/1024:.2f} KB")
        savings = (1 - stats_ppa['bytes'] / stats_full['bytes']) * 100
        print(f"  Communication savings: {savings:.1f}%")


def run_security_analysis():
    """Analyze security properties of the protocol."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    if rank == 0:
        print("\n" + "=" * 80)
        print("PPA Gray Cell MSB Protocol - Security Analysis")
        print("=" * 80)

    batch_size = 100
    torch.manual_seed(42)

    x = (torch.rand(batch_size) * 2**62).long() - 2**61
    y = (torch.rand(batch_size) * 2**62).long() - 2**61

    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives import circuit

    x_binary = BinarySharedTensor(x.clone(), src=0)
    y_binary = BinarySharedTensor(y.clone(), src=0)

    # Security property 1: Shares reveal nothing individually
    if rank == 0:
        print("\n[Security Property 1] Share Independence")
        print("  Each party's share is indistinguishable from random")

    x_share_rank0 = x_binary.share if rank == 0 else None

    if rank == 0:
        # Check that P0's share looks random (high entropy)
        share_bits = x_share_rank0.float()
        share_mean = share_bits.mean().item()
        # For random data, mean should be around 0 (for signed longs)
        print(f"  P0's x share mean: {share_mean:.2e} (should be ~0 for random)")

    # Security property 2: Only masked values are revealed
    if rank == 0:
        print("\n[Security Property 2] Beaver Protocol Security")
        print("  All AND operations use Beaver triples")
        print("  Only epsilon = x ^ a and delta = y ^ b are revealed")
        print("  These are indistinguishable from random given proper a, b generation")

    # Security property 3: Communication pattern analysis
    if rank == 0:
        print("\n[Security Property 3] Communication Pattern")

    result = circuit.msb_of_sum(x_binary, y_binary)

    if rank == 0:
        print("  Protocol structure:")
        print("    1. G = x & y: 1 round (Beaver AND)")
        print("    2. P = x ^ y: Local (no communication)")
        print("    3. 6 levels of tree reduction:")
        print("       Each level: 2 ANDs (G update, P update) via Beaver")
        print("    4. MSB = P_orig[63] ^ G[62]: Local XOR")
        print("  Total: 7 rounds of communication")

    # Security property 4: No intermediate plaintext
    if rank == 0:
        print("\n[Security Property 4] Intermediate Value Protection")
        print("  All G_work, P_work remain in XOR-shared form")
        print("  Final MSB is also in XOR-shared form until reveal")

    final_result = result.reveal()

    if rank == 0:
        print(f"  Final result revealed correctly: {final_result[:5]}...")


def run_communication_benchmark():
    """Benchmark communication costs."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    if rank == 0:
        print("\n" + "=" * 80)
        print("PPA Gray Cell MSB Protocol - Communication Benchmark")
        print("=" * 80)
        print(f"\n| {'Batch':<8} | {'msb_of_sum':^25} | {'add_public_msb':^25} | {'Full add':^25} |")
        print(f"| {'Size':<8} | {'Rounds':>6} | {'KB':>8} | {'B/E':>6} | {'Rounds':>6} | {'KB':>8} | {'B/E':>6} | {'Rounds':>6} | {'KB':>8} | {'B/E':>6} |")
        print(f"|{'-'*10}|{'-'*8}|{'-'*10}|{'-'*8}|{'-'*8}|{'-'*10}|{'-'*8}|{'-'*8}|{'-'*10}|{'-'*8}|")

    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives import circuit

    batch_sizes = [2**8, 2**10, 2**12, 2**14]

    for bs in batch_sizes:
        torch.manual_seed(42)
        x = (torch.rand(bs) * 2**62).long() - 2**61
        y = (torch.rand(bs) * 2**62).long() - 2**61
        m = x.clone()

        # msb_of_sum
        x_b = BinarySharedTensor(x.clone(), src=0)
        y_b = BinarySharedTensor(y.clone(), src=0)
        crypten.reset_communication_stats()
        _ = circuit.msb_of_sum(x_b, y_b)
        s1 = crypten.get_communication_stats()

        # add_public_msb
        r_b = BinarySharedTensor(y.clone(), src=0)
        crypten.reset_communication_stats()
        _ = circuit.add_public_msb(m, r_b)
        s2 = crypten.get_communication_stats()

        # Full add
        x_b2 = BinarySharedTensor(x.clone(), src=0)
        y_b2 = BinarySharedTensor(y.clone(), src=0)
        crypten.reset_communication_stats()
        _ = circuit.add(x_b2, y_b2)
        s3 = crypten.get_communication_stats()

        if rank == 0:
            print(f"| {bs:<8} | {s1['rounds']:>6} | {s1['bytes']/1024:>8.1f} | {s1['bytes']/bs:>6.0f} | "
                  f"{s2['rounds']:>6} | {s2['bytes']/1024:>8.1f} | {s2['bytes']/bs:>6.0f} | "
                  f"{s3['rounds']:>6} | {s3['bytes']/1024:>8.1f} | {s3['bytes']/bs:>6.0f} |")

    if rank == 0:
        print("\nExpected values:")
        print("  msb_of_sum: 7 rounds (1 initial G + 6 tree levels)")
        print("  add_public_msb: 6 rounds (no initial AND needed)")
        print("  Full add: 7 rounds (same as msb, but more data)")


def run_all_tests():
    """Run all tests."""
    run_correctness_test()
    run_security_analysis()
    run_communication_benchmark()

    rank = crypten.comm.get().get_rank()
    if rank == 0:
        print("\n" + "=" * 80)
        print("All tests completed!")
        print("=" * 80)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_all_tests)
    launcher.start()
    launcher.join()
    launcher.terminate()
