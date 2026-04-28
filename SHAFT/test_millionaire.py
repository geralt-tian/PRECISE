#!/usr/bin/env python3

"""
Test Millionaire Protocol Correctness with Ideal OT

This test uses the IdealOTProtocol (insecure but correct) to verify
that the Millionaire comparison protocol logic is correct.
"""

import torch
import crypten
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.millionaire.ideal_ot import register_ideal_ot
from crypten.mpc.primitives.millionaire.millionaire_compare import (
    millionaire_msb,
    millionaire_lt,
    millionaire_gt,
    millionaire_le,
    millionaire_ge,
    millionaire_eq,
)


def test_msb_single_party():
    """Test MSB extraction in single-party mode"""
    print("\n=== Test MSB (Single Party Mode) ===")

    # Register ideal OT
    register_ideal_ot()

    # Test cases: (value, expected_msb for 8-bit)
    # For 8-bit signed: MSB=1 means negative (value >= 128 in unsigned)
    test_cases = [
        (0, 0),      # 0b00000000 -> MSB=0
        (1, 0),      # 0b00000001 -> MSB=0
        (127, 0),    # 0b01111111 -> MSB=0
        (128, 1),    # 0b10000000 -> MSB=1 (negative in signed)
        (255, 1),    # 0b11111111 -> MSB=1
        (-1, 1),     # 0b11111111 -> MSB=1
        (-128, 1),   # 0b10000000 -> MSB=1
    ]

    passed = 0
    failed = 0

    for value, expected in test_cases:
        # Create ArithmeticSharedTensor (single party = share holds full value)
        share = torch.tensor([value], dtype=torch.long)
        x = ArithmeticSharedTensor.from_shares(share, precision=0)

        # Compute MSB
        result = millionaire_msb(x, bitwidth=8, radix_base=4)
        result_val = result.share.item()

        # In single-party mode, the result should be the actual MSB
        status = "PASS" if result_val == expected else "FAIL"
        if status == "PASS":
            passed += 1
        else:
            failed += 1
        print(f"  Value={value:4d} (0x{value & 0xFF:02x}), Expected MSB={expected}, Got={result_val} [{status}]")

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def test_comparison_single_party():
    """Test comparison operations in single-party mode"""
    print("\n=== Test Comparisons (Single Party Mode) ===")

    # Register ideal OT
    register_ideal_ot()

    # Test cases: (x, y, expected_lt, expected_gt, expected_eq)
    # The protocol computes MSB(x-y) where MSB=1 means x<y
    # This is UNSIGNED comparison (x-y mod 2^n, check if result >= 2^(n-1))
    test_cases = [
        (10, 20, 1, 0, 0),   # 10 < 20: (10-20) mod 256 = 246, MSB=1 -> lt=1
        (20, 10, 0, 1, 0),   # 20 > 10: (20-10) mod 256 = 10, MSB=0 -> lt=0
        (15, 15, 0, 0, 1),   # 15 == 15: (15-15) mod 256 = 0, MSB=0 -> lt=0
        (0, 0, 0, 0, 1),     # 0 == 0
        (127, 128, 1, 0, 0), # 127 < 128: (127-128) mod 256 = 255, MSB=1 -> lt=1
        (100, 200, 1, 0, 0), # 100 < 200: (100-200) mod 256 = 156, MSB=1 -> lt=1
        (200, 100, 0, 1, 0), # 200 > 100: (200-100) mod 256 = 100, MSB=0 -> lt=0
    ]

    passed = 0
    failed = 0

    for x_val, y_val, exp_lt, exp_gt, exp_eq in test_cases:
        x = ArithmeticSharedTensor.from_shares(
            torch.tensor([x_val], dtype=torch.long), precision=0
        )
        y = ArithmeticSharedTensor.from_shares(
            torch.tensor([y_val], dtype=torch.long), precision=0
        )

        lt_result = millionaire_lt(x, y, bitwidth=8, radix_base=4).share.item()
        gt_result = millionaire_gt(x, y, bitwidth=8, radix_base=4).share.item()

        lt_ok = lt_result == exp_lt
        gt_ok = gt_result == exp_gt

        status = "PASS" if lt_ok and gt_ok else "FAIL"
        if status == "PASS":
            passed += 1
        else:
            failed += 1

        print(f"  x={x_val:3d}, y={y_val:3d}: lt={lt_result}(exp={exp_lt}), gt={gt_result}(exp={exp_gt}) [{status}]")

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def test_batch_comparison():
    """Test batch comparison operations"""
    print("\n=== Test Batch Comparisons ===")

    register_ideal_ot()

    # Batch test (UNSIGNED comparison via MSB(x-y))
    # 127 vs 128: (127-128) mod 256 = 255, MSB=1, so lt=1
    x_vals = torch.tensor([10, 20, 15, 0, 127], dtype=torch.long)
    y_vals = torch.tensor([20, 10, 15, 0, 128], dtype=torch.long)
    expected_lt = torch.tensor([1, 0, 0, 0, 1], dtype=torch.long)  # 127 < 128
    expected_gt = torch.tensor([0, 1, 0, 0, 0], dtype=torch.long)  # 127 < 128

    x = ArithmeticSharedTensor.from_shares(x_vals, precision=0)
    y = ArithmeticSharedTensor.from_shares(y_vals, precision=0)

    lt_result = millionaire_lt(x, y, bitwidth=8, radix_base=4).share
    gt_result = millionaire_gt(x, y, bitwidth=8, radix_base=4).share

    lt_correct = torch.all(lt_result == expected_lt).item()
    gt_correct = torch.all(gt_result == expected_gt).item()

    print(f"  x values: {x_vals.tolist()}")
    print(f"  y values: {y_vals.tolist()}")
    print(f"  lt results: {lt_result.tolist()} (expected: {expected_lt.tolist()})")
    print(f"  gt results: {gt_result.tolist()} (expected: {expected_gt.tolist()})")
    print(f"  lt correct: {lt_correct}, gt correct: {gt_correct}")

    return lt_correct and gt_correct


def test_different_bitwidths():
    """Test with different bitwidths"""
    print("\n=== Test Different Bitwidths ===")

    register_ideal_ot()

    all_passed = True

    for bitwidth in [4, 8, 12, 16]:
        max_val = (1 << bitwidth) - 1
        mid_val = 1 << (bitwidth - 1)

        # Test: mid_val - 1 < mid_val (should be true)
        x = ArithmeticSharedTensor.from_shares(
            torch.tensor([mid_val - 1], dtype=torch.long), precision=0
        )
        y = ArithmeticSharedTensor.from_shares(
            torch.tensor([mid_val], dtype=torch.long), precision=0
        )

        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4).share.item()

        status = "PASS" if lt_result == 1 else "FAIL"
        if status == "FAIL":
            all_passed = False

        print(f"  bitwidth={bitwidth:2d}: {mid_val-1} < {mid_val} = {lt_result} [{status}]")

    return all_passed


def main():
    print("=" * 60)
    print("Millionaire Protocol Correctness Test")
    print("Using IdealOTProtocol (insecure, for testing only)")
    print("=" * 60)

    # Initialize crypten
    crypten.init()

    results = []

    # Run tests
    results.append(("MSB Single Party", test_msb_single_party()))
    results.append(("Comparison Single Party", test_comparison_single_party()))
    results.append(("Batch Comparison", test_batch_comparison()))
    results.append(("Different Bitwidths", test_different_bitwidths()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  {name}: {status}")

    print("\n" + ("All tests passed!" if all_passed else "Some tests failed!"))
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
