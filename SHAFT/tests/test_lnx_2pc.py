#!/usr/bin/env python3
"""
Test natural logarithm (lnx) in real 2PC mode.
Records communication bytes, communication rounds, errors, and ULP (Units in Last Place).
"""
import pathlib

import sys
import os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.config import cfg
from multiprocess_launcher import MultiProcessLauncher


def compute_ulp(y_result, y_true, precision_bits=16):
    """
    Compute ULP (Units in Last Place) error for fixed-point arithmetic.

    In CrypTen/SHAFT, computations use 64-bit fixed-point numbers with
    configurable precision (default 16 bits for fractional part).

    ULP = 2^(-precision_bits), the smallest representable unit.
    ULP error = |result - true| / ULP = |result - true| * 2^precision_bits

    Args:
        y_result: computed result tensor
        y_true: expected true value tensor
        precision_bits: number of bits for fractional part (default: 16)

    Returns:
        ulp_errors: tensor of ULP errors for each element
    """
    # For 16-bit precision: ULP = 2^(-16) = 1/65536
    # ULP error = |result - true| * 2^16
    scale = 2 ** precision_bits  # 65536 for 16-bit precision

    abs_error = torch.abs(y_result - y_true)
    ulp_errors = abs_error * scale

    return ulp_errors


def run_test():
    """Run lnx test in 2PC mode."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    if rank == 0:
        print("=" * 80)
        print("Natural Logarithm (ln x) Communication Measurement (2PC)")
        print("=" * 80)

    # Test configurations
    test_configs = [
        {"name": "Small Range", "low": 0.1, "high": 10.0, "samples": 1000},
        {"name": "Medium Range", "low": 0.01, "high": 100.0, "samples": 1000},
        {"name": "Wide Range", "low": 0.001, "high": 250.0, "samples": 1000},
    ]

    # Different batch sizes
    batch_sizes = [100, 1000, 10000]

    if rank == 0:
        print(f"\n{'='*100}")
        print("Part 1: Different Input Ranges (batch_size=1000)")
        print(f"{'='*100}")
        print(f"| {'Range':<15} | {'Mean Err':>10} | {'Max Err':>10} | {'Avg ULP':>12} | {'Max ULP':>12} | {'Rounds':>6} | {'Bytes':>10} |")
        print(f"|{'-'*17}|{'-'*12}|{'-'*12}|{'-'*14}|{'-'*14}|{'-'*8}|{'-'*12}|")

    # Test different ranges
    for config in test_configs:
        torch.manual_seed(42)
        x = torch.rand(config["samples"]) * (config["high"] - config["low"]) + config["low"]
        y_true = torch.log(x)

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.log()
        stats = crypten.get_communication_stats()
        y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()

        ulp_errors = compute_ulp(y_result, y_true)
        avg_ulp = ulp_errors.mean().item()
        max_ulp = ulp_errors.max().item()

        if rank == 0:
            print(f"| {config['name']:<15} | {mean_err:>10.6f} | {max_err:>10.6f} | "
                  f"{avg_ulp:>12.1f} | {max_ulp:>12.1f} | {stats['rounds']:>6d} | {stats['bytes']/1024:>7.2f} KB |")

    if rank == 0:
        print(f"\n{'='*120}")
        print("Part 2: Batch Scaling (range: [0.1, 10.0])")
        print(f"{'='*120}")
        print(f"| {'Batch':<8} | {'Mean Err':>10} | {'Max Err':>10} | {'Avg ULP':>12} | {'Max ULP':>12} | {'Rounds':>6} | {'Bytes':>10} | {'B/Elem':>8} |")
        print(f"|{'-'*10}|{'-'*12}|{'-'*12}|{'-'*14}|{'-'*14}|{'-'*8}|{'-'*12}|{'-'*10}|")

    # Test different batch sizes
    for batch_size in batch_sizes:
        torch.manual_seed(42)
        x = torch.rand(batch_size) * 9.9 + 0.1  # [0.1, 10.0]
        y_true = torch.log(x)

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.log()
        stats = crypten.get_communication_stats()
        y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()
        bytes_per_elem = stats['bytes'] / batch_size

        ulp_errors = compute_ulp(y_result, y_true)
        avg_ulp = ulp_errors.mean().item()
        max_ulp = ulp_errors.max().item()

        if rank == 0:
            print(f"| {batch_size:<8} | {mean_err:>10.6f} | {max_err:>10.6f} | "
                  f"{avg_ulp:>12.1f} | {max_ulp:>12.1f} | {stats['rounds']:>6d} | {stats['bytes']/1024:>7.2f} KB | {bytes_per_elem:>6.0f} B |")

    if rank == 0:
        print(f"\n{'='*110}")
        print("Part 3: Matrix Input (range: [0.1, 10.0])")
        print(f"{'='*110}")
        print(f"| {'Shape':<12} | {'Mean Err':>10} | {'Max Err':>10} | {'Avg ULP':>12} | {'Max ULP':>12} | {'Rounds':>6} | {'Bytes':>12} |")
        print(f"|{'-'*14}|{'-'*12}|{'-'*12}|{'-'*14}|{'-'*14}|{'-'*8}|{'-'*14}|")

    # Test matrix inputs (typical transformer shapes)
    matrix_shapes = [
        (128, 768),
        (512, 768),
        (1024, 768),
    ]

    for shape in matrix_shapes:
        torch.manual_seed(42)
        x = torch.rand(shape) * 9.9 + 0.1  # [0.1, 10.0]
        y_true = torch.log(x)

        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.log()
        stats = crypten.get_communication_stats()
        y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()

        ulp_errors = compute_ulp(y_result, y_true)
        avg_ulp = ulp_errors.mean().item()
        max_ulp = ulp_errors.max().item()

        if rank == 0:
            shape_str = f"{shape[0]}x{shape[1]}"
            bytes_str = f"{stats['bytes']/1024/1024:.2f} MB" if stats['bytes'] > 1024*1024 else f"{stats['bytes']/1024:.2f} KB"
            print(f"| {shape_str:<12} | {mean_err:>10.6f} | {max_err:>10.6f} | "
                  f"{avg_ulp:>12.1f} | {max_ulp:>12.1f} | {stats['rounds']:>6d} | {bytes_str:>12} |")

    if rank == 0:
        print(f"\n{'='*110}")
        print("Part 4: log with input_in_01 flag (range: [0.01, 1.0])")
        print(f"{'='*110}")
        print(f"| {'Flag':<18} | {'Mean Err':>10} | {'Max Err':>10} | {'Avg ULP':>12} | {'Max ULP':>12} | {'Rounds':>6} | {'Bytes':>10} |")
        print(f"|{'-'*20}|{'-'*12}|{'-'*12}|{'-'*14}|{'-'*14}|{'-'*8}|{'-'*12}|")

    # Test with input_in_01 flag
    torch.manual_seed(42)
    x = torch.rand(1000) * 0.99 + 0.01  # [0.01, 1.0]
    y_true = torch.log(x)

    for flag in [False, True]:
        x_enc = crypten.cryptensor(x)
        crypten.reset_communication_stats()
        y_enc = x_enc.log(input_in_01=flag)
        stats = crypten.get_communication_stats()
        y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()

        ulp_errors = compute_ulp(y_result, y_true)
        avg_ulp = ulp_errors.mean().item()
        max_ulp = ulp_errors.max().item()

        if rank == 0:
            flag_str = "input_in_01=True" if flag else "input_in_01=False"
            print(f"| {flag_str:<18} | {mean_err:>10.6f} | {max_err:>10.6f} | "
                  f"{avg_ulp:>12.1f} | {max_ulp:>12.1f} | {stats['rounds']:>6d} | {stats['bytes']/1024:>7.2f} KB |")

    if rank == 0:
        print(f"\n{'='*120}")
        print("Part 5: Configuration Parameters Impact")
        print(f"{'='*120}")
        print(f"| {'Iter':>4} | {'Order':>5} | {'Mean Err':>10} | {'Max Err':>10} | {'Avg ULP':>12} | {'Max ULP':>12} | {'Rounds':>6} | {'Bytes':>10} |")
        print(f"|{'-'*6}|{'-'*7}|{'-'*12}|{'-'*12}|{'-'*14}|{'-'*14}|{'-'*8}|{'-'*12}|")

    # Test different configuration parameters
    torch.manual_seed(42)
    x = torch.rand(1000) * 9.9 + 0.1  # [0.1, 10.0]
    y_true = torch.log(x)

    config_params = [
        {"iterations": 2, "order": 8},
        {"iterations": 3, "order": 8},
        {"iterations": 4, "order": 8},
        {"iterations": 3, "order": 4},
        {"iterations": 3, "order": 6},
    ]

    for params in config_params:
        with cfg.temp_override({
            "functions.log_iterations": params["iterations"],
            "functions.log_order": params["order"],
        }):
            x_enc = crypten.cryptensor(x)
            crypten.reset_communication_stats()
            y_enc = x_enc.log()
            stats = crypten.get_communication_stats()
            y_result = y_enc.get_plain_text()

        errors = (y_result - y_true).abs()
        mean_err = errors.mean().item()
        max_err = errors.max().item()

        ulp_errors = compute_ulp(y_result, y_true)
        avg_ulp = ulp_errors.mean().item()
        max_ulp = ulp_errors.max().item()

        if rank == 0:
            print(f"| {params['iterations']:>4} | {params['order']:>5} | {mean_err:>10.6f} | {max_err:>10.6f} | "
                  f"{avg_ulp:>12.1f} | {max_ulp:>12.1f} | {stats['rounds']:>6d} | {stats['bytes']/1024:>7.2f} KB |")

    if rank == 0:
        print("\n" + "=" * 120)
        print("Test completed.")
        print("=" * 120)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
    launcher.terminate()
