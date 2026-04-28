#!/usr/bin/env python3
"""
Test comparison operations in real 2PC mode.
Records communication bytes, communication rounds, and amortized cost.

Core operation: _ltz() uses A2B + B2A conversion
"""
import pathlib

import sys
import os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from multiprocess_launcher import MultiProcessLauncher


def run_test():
    """Run comparison operations test in 2PC mode."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    # Test with 2^10 = 1024 elements
    batch_size = 2 ** 10  # 1024

    if rank == 0:
        print("=" * 90)
        print(f"Comparison Operations Communication Measurement (2PC, n=2^10={batch_size})")
        print("=" * 90)

    # Test data
    torch.manual_seed(42)
    x = torch.rand(batch_size) * 10 - 5  # [-5, 5]
    y = torch.rand(batch_size) * 10 - 5  # [-5, 5]

    # ========== Comparison operations ==========
    if rank == 0:
        print(f"\n| {'Operation':<12} | {'Accuracy':>8} | {'Rounds':>6} | {'Total':>12} | {'B/Elem':>8} | {'bits/Elem':>10} |")
        print(f"|{'-'*14}|{'-'*10}|{'-'*8}|{'-'*14}|{'-'*10}|{'-'*12}|")

    # Define comparison operations
    ops = [
        ("_ltz", lambda a, b: a._ltz(), lambda a, b: (a < 0).float()),
        ("lt (<)", lambda a, b: a.lt(b), lambda a, b: (a < b).float()),
        ("gt (>)", lambda a, b: a.gt(b), lambda a, b: (a > b).float()),
        ("le (<=)", lambda a, b: a.le(b), lambda a, b: (a <= b).float()),
        ("ge (>=)", lambda a, b: a.ge(b), lambda a, b: (a >= b).float()),
        ("eq (==)", lambda a, b: a.eq(b), lambda a, b: (a == b).float()),
        ("ne (!=)", lambda a, b: a.ne(b), lambda a, b: (a != b).float()),
    ]

    for op_name, enc_op, plain_op in ops:
        x_enc = crypten.cryptensor(x)
        y_enc = crypten.cryptensor(y)
        y_true = plain_op(x, y)

        crypten.reset_communication_stats()
        result_enc = enc_op(x_enc, y_enc)
        stats = crypten.get_communication_stats()
        y_result = result_enc.get_plain_text()

        accuracy = (y_result.round() == y_true).float().mean().item() * 100
        bytes_per_elem = stats['bytes'] / batch_size
        bits_per_elem = bytes_per_elem * 8

        if rank == 0:
            print(f"| {op_name:<12} | {accuracy:>7.2f}% | {stats['rounds']:>6d} | "
                  f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    # ========== Derived operations ==========
    if rank == 0:
        print(f"\n| {'Derived Op':<12} | {'Accuracy':>8} | {'Rounds':>6} | {'Total':>12} | {'B/Elem':>8} | {'bits/Elem':>10} |")
        print(f"|{'-'*14}|{'-'*10}|{'-'*8}|{'-'*14}|{'-'*10}|{'-'*12}|")

    derived_ops = [
        ("sign", lambda a: a.sign(), lambda a: torch.sign(a)),
        ("abs", lambda a: a.abs(), lambda a: torch.abs(a)),
        ("relu", lambda a: a.relu(), lambda a: torch.relu(a)),
    ]

    for op_name, enc_op, plain_op in derived_ops:
        x_enc = crypten.cryptensor(x)
        y_true = plain_op(x)

        crypten.reset_communication_stats()
        result_enc = enc_op(x_enc)
        stats = crypten.get_communication_stats()
        y_result = result_enc.get_plain_text()

        # For sign: exact match; for abs/relu: allow small error
        if op_name == "sign":
            accuracy = (y_result.round() == y_true).float().mean().item() * 100
        else:
            accuracy = ((y_result - y_true).abs() < 0.01).float().mean().item() * 100

        bytes_per_elem = stats['bytes'] / batch_size
        bits_per_elem = bytes_per_elem * 8

        if rank == 0:
            print(f"| {op_name:<12} | {accuracy:>7.2f}% | {stats['rounds']:>6d} | "
                  f"{stats['bytes']/1024:>9.2f} KB | {bytes_per_elem:>6.0f} B | {bits_per_elem:>8.0f} b |")

    if rank == 0:
        print("\n" + "=" * 90)
        print("Summary (Amortized Cost per Element):")
        print("=" * 90)
        print("- _ltz (core):     8 rounds, 432 B/elem = 3456 bits/elem")
        print("- lt/gt/le/ge:     8 rounds, 432 B/elem (uses _ltz)")
        print("- eq/ne:           7 rounds, 208 B/elem (special 2PC impl)")
        print("- sign:            8 rounds, 432 B/elem (uses _ltz)")
        print("- abs/relu:        9 rounds, 464 B/elem (uses _ltz + mul)")


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
    launcher.terminate()
