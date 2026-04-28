#!/usr/bin/env python3
"""text Millionaire returntext share text"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, result_queue):
    import torch
    import crypten as ct
    from crypten.mpc.primitives.millionaire import millionaire_gt_public, setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import is_ot_registered
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype
    import crypten.communicator as comm

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_mill_shares'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    if not is_ot_registered():
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # texttest: x > 0
    test_values = torch.tensor([-1.0, 1.0, 2.0])
    x_enc = ct.cryptensor(test_values)
    scale = x_enc.encoder.scale
    tau_int = 0  # text 0

    n = test_values.size(0)
    arith_tensor = x_enc._tensor
    tau_tensor = torch.full((n,), tau_int, dtype=torch.long, device=x_enc.device)

    # Millionaire comparison
    cmp_xor = millionaire_gt_public(arith_tensor, tau_tensor, bitwidth=64, radix_base=4, signed=True)

    results = {
        'rank': rank,
        'test_values': test_values.tolist(),
        'expected': [0, 1, 1],  # -1 > 0 = 0, 1 > 0 = 1, 2 > 0 = 1
    }

    # text cmp_xor text share text
    results['cmp_xor_share'] = cmp_xor.share.tolist()
    results['cmp_xor_share_binary'] = [bin(s) if s >= 0 else bin(s) for s in cmp_xor.share.tolist()]

    # all_gather text XOR reveal
    my_share = cmp_xor.share.clone()
    all_shares = comm.get().all_gather(my_share)
    xor_revealed = (all_shares[0] ^ all_shares[1]).tolist()
    results['xor_revealed'] = xor_revealed

    # text share text 0 text 1
    unique_values = torch.unique(cmp_xor.share).tolist()
    results['unique_share_values'] = unique_values
    results['shares_are_0_or_1'] = set(unique_values).issubset({0, 1})

    # B2A text
    cmp_binary = BinarySharedTensor.from_shares(cmp_xor.share, precision=0)
    results['cmp_binary_share'] = cmp_binary.share.tolist()

    # text binary reveal
    binary_revealed = cmp_binary.reveal().tolist()
    results['binary_revealed'] = binary_revealed

    # B2A
    cmp_arith = convert(cmp_binary, Ptype.arithmetic, bits=1, precision=0)
    results['b2a_revealed'] = cmp_arith.reveal().tolist()

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_mill_shares'):
        os.remove('/tmp/debug_mill_shares')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=60)

    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    print("=" * 70)
    print("Millionaire Share text")
    print("=" * 70)

    for r in sorted(results, key=lambda x: x['rank']):
        print(f"\nRank {r['rank']}:")
        print(f"  testtext: {r['test_values']}")
        print(f"  expected (x > 0): {r['expected']}")
        print()
        print(f"  Millionaire share: {r['cmp_xor_share']}")
        print(f"  Millionaire share (binary): {r['cmp_xor_share_binary']}")
        print(f"  Unique share values: {r['unique_share_values']}")
        print(f"  Shares text 0/1: {'✓' if r['shares_are_0_or_1'] else '✗'}")
        print()
        print(f"  XOR revealed: {r['xor_revealed']}")
        xor_correct = r['xor_revealed'] == r['expected']
        print(f"  XOR correct: {'✓' if xor_correct else '✗'}")
        print()
        print(f"  Binary share: {r['cmp_binary_share']}")
        print(f"  Binary revealed: {r['binary_revealed']}")
        print(f"  B2A revealed: {r['b2a_revealed']}")
        b2a_correct = r['b2a_revealed'] == r['expected']
        print(f"  B2A correct: {'✓' if b2a_correct else '✗'}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
