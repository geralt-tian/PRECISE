#!/usr/bin/env python3
"""Debug: Test Millionaire gt_public directly"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct

    # Initialize CrypTen
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/crypten_debug_test'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    from crypten.mpc.primitives.millionaire import (
        millionaire_gt_public,
        setup_dealer_relu_dynamic
    )
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    # Setup Millionaire
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # Test data: simple values
    torch.manual_seed(42)
    test_values = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, 0.5, 2.5], dtype=torch.float)
    threshold = 2.0

    # Get encoder scale from crypten
    from crypten.encoder import FixedPointEncoder
    encoder = FixedPointEncoder()
    scale = encoder.scale

    # Encode test values as fixed-point
    test_encoded = (test_values * scale).long()

    # Encrypt
    x_enc = ct.cryptensor(test_values)

    # Get ArithmeticSharedTensor
    x_ast = x_enc._tensor

    # Threshold as fixed-point
    threshold_encoded = int(threshold * scale)
    threshold_tensor = torch.full((len(test_values),), threshold_encoded, dtype=torch.long)

    # Run Millionaire comparison (returns XOR shares)
    result_xor = millionaire_gt_public(x_ast, threshold_tensor, bitwidth=64, radix_base=4, signed=True)

    # B2A conversion: XOR shares -> Arithmetic shares
    result_binary = BinarySharedTensor.from_shares(result_xor.share)
    result_arith = convert(result_binary, Ptype.arithmetic, bits=1)

    # Decrypt result
    result_plain = result_arith.get_plain_text()

    # Expected: x > threshold
    expected = (test_values > threshold).float()

    if rank == 0:
        result_queue.put({
            'test_values': test_values.tolist(),
            'threshold': threshold,
            'result': result_plain.tolist(),
            'expected': expected.tolist(),
            'scale': scale
        })

    ct.uninit()

def main():
    print("=" * 60)
    print("Debug: Millionaire gt_public Test")
    print("=" * 60)

    # Clean up
    if os.path.exists('/tmp/crypten_debug_test'):
        os.remove('/tmp/crypten_debug_test')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker_process, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    # Get results
    if not result_queue.empty():
        result = result_queue.get()
        print(f"\nTest values: {result['test_values']}")
        print(f"Threshold: {result['threshold']}")
        print(f"Scale: {result['scale']}")
        print(f"Result (decrypted): {result['result']}")
        print(f"Expected (x > threshold): {result['expected']}")

        # Check if results match
        import torch
        result_t = torch.tensor(result['result'])
        expected_t = torch.tensor(result['expected'])
        match = torch.allclose(result_t, expected_t, atol=0.1)
        print(f"\nResults match: {match}")
    else:
        print("No results received")

    print("=" * 60)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
