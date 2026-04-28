#!/usr/bin/env python3
"""
Test MSNZB communication volume by running actual 2PC.
"""
import pathlib

import torch
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import crypten
import crypten.communicator as comm
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.msnzb_comparison import msnzb_comparison


def test_msnzb_communication():
    """Run MSNZB and measure communication."""
    crypten.init()

    # Test different bucket counts
    bucket_counts = [8, 16, 24, 32, 48]
    batch_size = 1  # Single element for clear measurement

    print("=" * 70)
    print("MSNZB Communication Measurement")
    print("=" * 70)
    print(f"\nBatch size: {batch_size}")

    print(f"\n| Buckets | Comm Bytes | Comm Rounds | Bytes/Bucket |")
    print(f"|---------|------------|-------------|--------------|")

    results = []
    for num_buckets in bucket_counts:
        # Create test input
        x_real = torch.tensor([50.0])  # x = 50
        x_int = (x_real * 65536).long()  # Q48.16

        # Encrypt
        x_enc = ArithmeticSharedTensor.from_shares(x_int, precision=0)

        # Reset communication counter
        comm.get().reset_communication_stats()

        # Run MSNZB
        z = msnzb_comparison(x_enc, num_buckets=num_buckets)

        # Get communication stats
        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        bytes_per_bucket = bytes_sent / num_buckets if num_buckets > 0 else 0

        print(f"| {num_buckets:<7} | {bytes_sent:<10} | {rounds:<11} | {bytes_per_bucket:<12.1f} |")

        results.append({
            'buckets': num_buckets,
            'bytes': bytes_sent,
            'rounds': rounds
        })

    # Analyze scaling
    print(f"\n{'='*50}")
    print("Scaling Analysis")
    print(f"{'='*50}")

    base = results[2]  # 24 buckets as baseline
    print(f"\nBaseline: 24 buckets = {base['bytes']} bytes")

    for r in results:
        ratio = r['bytes'] / base['bytes'] if base['bytes'] > 0 else 0
        print(f"  {r['buckets']:2d} buckets: {r['bytes']:6d} bytes ({ratio:.2f}x)")

    # Test with different batch sizes
    print(f"\n{'='*50}")
    print("Batch Size Scaling (24 buckets)")
    print(f"{'='*50}")

    print(f"\n| Batch Size | Comm Bytes | Bytes/Element |")
    print(f"|------------|------------|---------------|")

    for batch_size in [1, 10, 100, 1000]:
        x_real = torch.rand(batch_size) * 100 + 1
        x_int = (x_real * 65536).long()
        x_enc = ArithmeticSharedTensor.from_shares(x_int, precision=0)

        comm.get().reset_communication_stats()
        z = msnzb_comparison(x_enc, num_buckets=24)

        bytes_sent = comm.get().comm_bytes
        bytes_per_elem = bytes_sent / batch_size

        print(f"| {batch_size:<10} | {bytes_sent:<10} | {bytes_per_elem:<13.1f} |")


if __name__ == "__main__":
    test_msnzb_communication()
