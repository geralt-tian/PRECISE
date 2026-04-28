#!/usr/bin/env python3
"""
Analyze communication volume for MSNZB comparison.
"""

def analyze_msnzb_communication(num_buckets=24, bit_width=64):
    """
    Analyze communication for msnzb_comparison().

    Algorithm steps:
    1. Compute (x - 2^k) for k = 0..num_buckets (local)
    2. Stack into tensor (local)
    3. Batched A2B via edaBits (7 rounds)
    4. Extract sign bits (local)
    5. B2A for sign bits (1 round)
    6. Compute z_k = b_k - b_{k+1} (local)
    """

    n_values = num_buckets + 1  # Number of values to convert

    print("=" * 70)
    print(f"MSNZB Communication Analysis (num_buckets={num_buckets})")
    print("=" * 70)

    print(f"\nParameters:")
    print(f"  - num_buckets: {num_buckets}")
    print(f"  - bit_width: {bit_width}")
    print(f"  - values to process: {n_values} (num_buckets + 1)")

    # =========================================================================
    # Step 3: A2B via edaBits
    # =========================================================================
    print(f"\n{'='*50}")
    print("Step 3: A2B Conversion (edaBits)")
    print(f"{'='*50}")

    # Round 1: Reveal m = x - r
    # Each party sends their share of (x - r) for all n_values
    a2b_reveal_bits = n_values * bit_width
    a2b_reveal_bytes = a2b_reveal_bits // 8
    print(f"\nRound 1 - Reveal m = x - r:")
    print(f"  Each party sends: {n_values} × {bit_width} bits = {a2b_reveal_bits} bits = {a2b_reveal_bytes} bytes")
    print(f"  Total (both parties): {a2b_reveal_bytes * 2} bytes")

    # Rounds 2-7: SPK tree for binary addition (public + secret)
    # For add_public, the communication is for AND gates in carry computation
    # SPK tree has log2(64) = 6 levels
    # At each level, we need AND operations for carry propagation
    #
    # For 64-bit addition:
    # - Level 1: 32 ANDs (pairs)
    # - Level 2: 16 ANDs
    # - Level 3: 8 ANDs
    # - Level 4: 4 ANDs
    # - Level 5: 2 ANDs
    # - Level 6: 1 AND
    # Total ANDs per value: 63 (for full binary addition)
    # But SPK tree is more efficient: O(n) ANDs total

    # Each AND in 2PC requires communication (Beaver triple based)
    # For batched AND: each party sends 2 values per AND
    spk_rounds = 6
    # In practice, SPK tree processes all bits in parallel per round
    # Communication per round: n_values * bit_width * 2 bits (for P, G signals)
    spk_bits_per_round = n_values * bit_width * 2  # P and G signals
    spk_bytes_per_round = spk_bits_per_round // 8

    print(f"\nRounds 2-7 - SPK Binary Addition ({spk_rounds} rounds):")
    print(f"  Per round: {n_values} × {bit_width} × 2 bits = {spk_bits_per_round} bits = {spk_bytes_per_round} bytes")
    print(f"  Total (6 rounds, both parties): {spk_bytes_per_round * 2 * spk_rounds} bytes")

    a2b_total_bytes = (a2b_reveal_bytes * 2) + (spk_bytes_per_round * 2 * spk_rounds)
    print(f"\nA2B Total: {a2b_total_bytes} bytes")

    # =========================================================================
    # Step 5: B2A for sign bits
    # =========================================================================
    print(f"\n{'='*50}")
    print("Step 5: B2A Single Bit Conversion")
    print(f"{'='*50}")

    # B2A for single bit uses Beaver's protocol
    # Each party sends: masked bit value (but stored in 64-bit for arithmetic)
    # For n_values sign bits
    b2a_bits = n_values * bit_width  # 64-bit arithmetic shares
    b2a_bytes = b2a_bits // 8

    print(f"\nRound 8 - B2A for {n_values} sign bits:")
    print(f"  Each party sends: {n_values} × {bit_width} bits = {b2a_bits} bits = {b2a_bytes} bytes")
    print(f"  Total (both parties): {b2a_bytes * 2} bytes")

    b2a_total_bytes = b2a_bytes * 2

    # =========================================================================
    # Summary
    # =========================================================================
    print(f"\n{'='*50}")
    print("Communication Summary")
    print(f"{'='*50}")

    total_bytes = a2b_total_bytes + b2a_total_bytes

    print(f"\n| Step | Rounds | Communication |")
    print(f"|------|--------|---------------|")
    print(f"| A2B reveal | 1 | {a2b_reveal_bytes * 2} bytes |")
    print(f"| A2B SPK tree | 6 | {spk_bytes_per_round * 2 * spk_rounds} bytes |")
    print(f"| B2A sign bits | 1 | {b2a_total_bytes} bytes |")
    print(f"| **Total** | **8** | **{total_bytes} bytes** |")

    print(f"\n Per element communication:")
    print(f"  - Total: {total_bytes} bytes per MSNZB operation")
    print(f"  - Per bucket: {total_bytes / num_buckets:.1f} bytes")

    # Simplified estimate (main data flow)
    simple_estimate = n_values * bit_width * 2 * 2  # n_values * 64 bits * 2 (A2B+B2A) * 2 (bidirectional)
    print(f"\n Simplified estimate (ignoring SPK overhead):")
    print(f"  - Main data: {n_values} × 64 × 2 × 2 bits = {simple_estimate} bits = {simple_estimate//8} bytes")

    return {
        'num_buckets': num_buckets,
        'n_values': n_values,
        'a2b_bytes': a2b_total_bytes,
        'b2a_bytes': b2a_total_bytes,
        'total_bytes': total_bytes,
    }


def compare_bucket_counts():
    """Compare communication for different bucket counts."""
    print("\n" + "=" * 70)
    print("Bucket Count Comparison")
    print("=" * 70)

    bucket_counts = [8, 16, 24, 32, 48]

    print(f"\n| Buckets | Values | A2B (bytes) | B2A (bytes) | Total (bytes) | Total (KB) |")
    print(f"|---------|--------|-------------|-------------|---------------|------------|")

    for n in bucket_counts:
        result = analyze_msnzb_communication(n, 64)
        print(f"| {n:<7} | {result['n_values']:<6} | {result['a2b_bytes']:<11} | {result['b2a_bytes']:<11} | {result['total_bytes']:<13} | {result['total_bytes']/1024:.2f} |")
        print()  # Add spacing between detailed outputs


if __name__ == "__main__":
    # Detailed analysis for 24 buckets
    analyze_msnzb_communication(24)

    # Quick comparison table
    print("\n" + "=" * 70)
    print("Quick Comparison (Simplified)")
    print("=" * 70)

    print(f"\n| Buckets | communicationtext (text) | text24text |")
    print(f"|---------|--------------|-----------|")

    base_24 = 25 * 64 * 8 * 2 // 8  # Simplified: (n+1) * 64 bits * 8 rounds * 2 parties / 8

    for n in [8, 16, 24, 32, 48]:
        comm = (n + 1) * 64 * 8 * 2 // 8
        ratio = comm / base_24
        print(f"| {n:<7} | {comm} bytes | {ratio:.2f}x |")
