#!/usr/bin/env python3
"""
Test A2B MSB optimization: Compare different methods for extracting MSB.

Key insight: SPK can compute carries because S, P satisfy one-hot property.
When S=1, P=0 (both bits are 1 means exactly one bit is 1 is false).
So S ^ (P & S_lo) = S | (P & S_lo) in this case.

This allows using SPK (6 rounds) instead of PPA (12 rounds) for carry computation.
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
    """Compare different MSB extraction methods."""
    crypten.init()
    rank = crypten.comm.get().get_rank()

    batch_size = 1024
    torch.manual_seed(42)

    if rank == 0:
        print("=" * 90)
        print("A2B MSB Optimization Test (2PC)")
        print("=" * 90)

    # Test data: use floating point values that will be encoded
    # CrypTen uses fixed-point encoding, so we need to work with that
    x_float = torch.rand(batch_size) * 20 - 10  # Range [-10, 10]

    # Expected result: MSB = 1 if x < 0 (after encoding)
    expected_msb = (x_float < 0).long()

    # Import functions
    from crypten.mpc.primitives import circuit
    from crypten.mpc.primitives.converters import _A2B

    if rank == 0:
        print(f"\n| {'Method':<30} | {'Accuracy':>8} | {'Rounds':>6} | {'KB':>10} | {'B/Elem':>8} |")
        print(f"|{'-'*32}|{'-'*10}|{'-'*8}|{'-'*12}|{'-'*10}|")

    # Method 1: Full A2B + shift (baseline)
    x_arith = crypten.cryptensor(x_float, src=0)
    crypten.reset_communication_stats()
    x_binary = x_arith._to_ptype(Ptype.binary)
    msb_full = x_binary.share >> 63
    msb_full = msb_full & 1
    stats1 = crypten.get_communication_stats()

    result1 = crypten.comm.get().all_reduce(msb_full, op=torch.distributed.ReduceOp.BXOR)
    acc1 = (result1 == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"| {'Full A2B + shift':<30} | {acc1:>7.2f}% | {stats1['rounds']:>6} | {stats1['bytes']/1024:>10.2f} | {stats1['bytes']/batch_size:>8.0f} |")

    # Method 2: a2b_msb (SPK-based, optimized)
    x_arith = crypten.cryptensor(x_float, src=0)
    crypten.reset_communication_stats()
    msb_spk = circuit.a2b_msb(x_arith._tensor)
    stats2 = crypten.get_communication_stats()

    result2 = msb_spk.reveal() & 1
    acc2 = (result2 == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"| {'a2b_msb (SPK)':<30} | {acc2:>7.2f}% | {stats2['rounds']:>6} | {stats2['bytes']/1024:>10.2f} | {stats2['bytes']/batch_size:>8.0f} |")

    # Method 3: a2b_msb_fast (uses add_public)
    x_arith = crypten.cryptensor(x_float, src=0)
    crypten.reset_communication_stats()
    msb_fast = circuit.a2b_msb_fast(x_arith._tensor)
    stats3 = crypten.get_communication_stats()

    result3 = msb_fast.reveal() & 1
    acc3 = (result3 == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"| {'a2b_msb_fast (add_public)':<30} | {acc3:>7.2f}% | {stats3['rounds']:>6} | {stats3['bytes']/1024:>10.2f} | {stats3['bytes']/batch_size:>8.0f} |")

    # Method 4: PPA-based (for comparison)
    x_arith = crypten.cryptensor(x_float, src=0)
    crypten.reset_communication_stats()
    msb_ppa = circuit.a2b_bit_i(x_arith._tensor, 63)
    stats4 = crypten.get_communication_stats()

    result4 = msb_ppa.reveal() & 1
    acc4 = (result4 == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"| {'a2b_bit_i(63) (PPA)':<30} | {acc4:>7.2f}% | {stats4['rounds']:>6} | {stats4['bytes']/1024:>10.2f} | {stats4['bytes']/batch_size:>8.0f} |")

    # Method 5: Original _ltz (A2B + shift + B2A)
    x_arith = crypten.cryptensor(x_float, src=0)
    crypten.reset_communication_stats()
    ltz_result = x_arith._ltz()
    stats5 = crypten.get_communication_stats()

    result5 = ltz_result.get_plain_text().round().long()
    acc5 = (result5 == expected_msb).float().mean().item() * 100

    if rank == 0:
        print(f"| {'_ltz (A2B + shift + B2A)':<30} | {acc5:>7.2f}% | {stats5['rounds']:>6} | {stats5['bytes']/1024:>10.2f} | {stats5['bytes']/batch_size:>8.0f} |")

    # Summary
    if rank == 0:
        print("\n" + "=" * 90)
        print("Analysis:")
        print("=" * 90)
        print("""
Method Comparison:
------------------
1. Full A2B + shift: Standard approach, computes all 64 bits then shifts
   - Rounds: 7 (1 reveal + 6 SPK tree)
   - Uses SPK circuit which needs 1 AND per level

2. a2b_msb (SPK): Optimized version using SPK for carry computation
   - Rounds: 7 (same as full A2B)
   - Key insight: SPK works for carries due to one-hot property

3. a2b_msb_fast: Uses existing add_public() which is already SPK-based
   - Rounds: 7 (1 reveal + 6 SPK tree)
   - Most reliable as it reuses tested code

4. a2b_bit_i(63) (PPA): Uses Parallel Prefix Adder
   - Rounds: 13 (1 reveal + 12 PPA levels)
   - SLOWER because OR requires 2 ANDs: x|y = x^y^(x&y)

5. _ltz: Full pipeline for less-than-zero test
   - Rounds: 8 (7 A2B + 1 B2A)
   - Returns ArithmeticSharedTensor (useful for further arithmetic)

Conclusion:
-----------
For MSB-only extraction, use a2b_msb_fast() or the standard full A2B + shift.
The PPA approach (a2b_bit_i for bit 63) is SLOWER due to OR operations.

However, a2b_bit_i() IS useful for LOW bits (0-7) where fewer levels are needed:
  - bit 0: 1 round (no carry needed)
  - bit 1: 3 rounds
  - bit 7: 7 rounds
  - bit 8+: 9+ rounds (approaches full A2B)
""")


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
    launcher.terminate()
