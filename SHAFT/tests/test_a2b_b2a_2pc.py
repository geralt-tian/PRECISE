#!/usr/bin/env python3
"""
Test A2B (Arithmetic to Binary) and B2A (Binary to Arithmetic) conversion overhead in 2PC mode.
Records communication bytes and rounds for each conversion.
"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.mpc.ptype import ptype as Ptype
from multiprocess_launcher import MultiProcessLauncher


def run_test():
    """Run A2B and B2A conversion tests in 2PC mode."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    # Test with 2^10 = 1024 elements
    batch_size = 2 ** 10  # 1024

    if rank == 0:
        print("=" * 100)
        print(f"A2B and B2A Conversion Communication Measurement (2PC, n=2^10={batch_size})")
        print("=" * 100)

    torch.manual_seed(42)
    x = torch.rand(batch_size) * 10 - 5  # [-5, 5]

    # ========== A2B Conversion ==========
    if rank == 0:
        print(f"\n{'='*80}")
        print("Part 1: A2B (Arithmetic to Binary) Conversion")
        print(f"{'='*80}")
        print(f"| {'Operation':<20} | {'Rounds':>6} | {'Total':>12} | {'B/Elem':>8} | {'bits/Elem':>10} |")
        print(f"|{'-'*22}|{'-'*8}|{'-'*14}|{'-'*10}|{'-'*12}|")

    # Create arithmetic tensor
    x_enc = crypten.cryptensor(x)  # Default is arithmetic sharing

    # A2B conversion
    crypten.reset_communication_stats()
    x_binary = x_enc._to_ptype(Ptype.binary)
    stats = crypten.get_communication_stats()

    bytes_per_elem = stats['bytes'] / batch_size
    bits_per_elem = bytes_per_elem * 8

    if rank == 0:
        print(f"| {'A2B (full 64-bit)':<20} | {stats['rounds']:>6d} | "
              f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    # ========== B2A Conversion ==========
    if rank == 0:
        print(f"\n{'='*80}")
        print("Part 2: B2A (Binary to Arithmetic) Conversion")
        print(f"{'='*80}")
        print(f"| {'Operation':<20} | {'Rounds':>6} | {'Total':>12} | {'B/Elem':>8} | {'bits/Elem':>10} |")
        print(f"|{'-'*22}|{'-'*8}|{'-'*14}|{'-'*10}|{'-'*12}|")

    # B2A conversion (full precision)
    crypten.reset_communication_stats()
    x_arith = x_binary._to_ptype(Ptype.arithmetic)
    stats = crypten.get_communication_stats()

    bytes_per_elem = stats['bytes'] / batch_size
    bits_per_elem = bytes_per_elem * 8

    if rank == 0:
        print(f"| {'B2A (full 64-bit)':<20} | {stats['rounds']:>6d} | "
              f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    # B2A with 1-bit (as used in _ltz)
    x_enc = crypten.cryptensor(x)
    x_binary = x_enc._to_ptype(Ptype.binary)
    x_binary.share >>= 63  # Extract sign bit

    crypten.reset_communication_stats()
    x_arith_1bit = x_binary._to_ptype(Ptype.arithmetic, precision=0, bits=1)
    stats = crypten.get_communication_stats()

    bytes_per_elem = stats['bytes'] / batch_size
    bits_per_elem = bytes_per_elem * 8

    if rank == 0:
        print(f"| {'B2A (1-bit)':<20} | {stats['rounds']:>6d} | "
              f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    # ========== Combined A2B + B2A (as in _ltz) ==========
    if rank == 0:
        print(f"\n{'='*80}")
        print("Part 3: Complete _ltz Operation (A2B + shift + B2A)")
        print(f"{'='*80}")
        print(f"| {'Operation':<20} | {'Rounds':>6} | {'Total':>12} | {'B/Elem':>8} | {'bits/Elem':>10} |")
        print(f"|{'-'*22}|{'-'*8}|{'-'*14}|{'-'*10}|{'-'*12}|")

    x_enc = crypten.cryptensor(x)

    crypten.reset_communication_stats()
    result = x_enc._ltz()
    stats = crypten.get_communication_stats()

    bytes_per_elem = stats['bytes'] / batch_size
    bits_per_elem = bytes_per_elem * 8

    if rank == 0:
        print(f"| {'_ltz (complete)':<20} | {stats['rounds']:>6d} | "
              f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    # Verify correctness
    y_true = (x < 0).float()
    y_result = result.get_plain_text()
    accuracy = (y_result.round() == y_true).float().mean().item() * 100

    if rank == 0:
        print(f"\n_ltz accuracy: {accuracy:.2f}%")

    # ========== Batch Size Scaling ==========
    if rank == 0:
        print(f"\n{'='*100}")
        print("Part 4: Batch Size Scaling")
        print(f"{'='*100}")
        print(f"| {'Batch':<8} | {'A2B Rnd':>8} | {'A2B B/E':>10} | {'B2A-1 Rnd':>10} | {'B2A-1 B/E':>10} | {'_ltz Rnd':>9} | {'_ltz B/E':>10} |")
        print(f"|{'-'*10}|{'-'*10}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*11}|{'-'*12}|")

    batch_sizes = [2**8, 2**10, 2**12, 2**14]

    for bs in batch_sizes:
        torch.manual_seed(42)
        x = torch.rand(bs) * 10 - 5

        # A2B
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        x_binary = x_enc._to_ptype(Ptype.binary)
        a2b_stats = crypten.get_communication_stats()

        # B2A 1-bit
        x_binary.share >>= 63
        crypten.reset_communication_stats()
        x_arith = x_binary._to_ptype(Ptype.arithmetic, precision=0, bits=1)
        b2a_stats = crypten.get_communication_stats()

        # Complete _ltz
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        result = x_enc._ltz()
        ltz_stats = crypten.get_communication_stats()

        if rank == 0:
            print(f"| {bs:<8} | {a2b_stats['rounds']:>8d} | {a2b_stats['bytes']/bs:>8.0f} B | "
                  f"{b2a_stats['rounds']:>10d} | {b2a_stats['bytes']/bs:>8.0f} B | "
                  f"{ltz_stats['rounds']:>9d} | {ltz_stats['bytes']/bs:>8.0f} B |")

    if rank == 0:
        print("\n" + "=" * 100)
        print("Summary:")
        print("=" * 100)
        print("- A2B: Converts arithmetic share to binary share using binary addition with carry chain")
        print("- B2A (1-bit): Converts 1-bit binary share to arithmetic share using Beaver triple")
        print("- _ltz: A2B + right shift 63 bits + B2A (1-bit)")
        print("=" * 100)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
    launcher.terminate()
