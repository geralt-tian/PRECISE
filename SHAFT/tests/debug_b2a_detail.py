#!/usr/bin/env python3
"""text B2A text"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, result_queue):
    import torch
    import crypten
    import crypten as ct
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.arithmetic import ArithmeticSharedTensor
    from crypten.mpc.primitives import beaver
    import crypten.communicator as comm

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_b2a_detail'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    results = {'rank': rank}

    # createtext XOR shares: text reveal textgot [0, 1, 0, 1, 1]
    # XOR share: party0 text party1 text share XOR textgottext
    if rank == 0:
        xor_share = torch.tensor([0, 1, 1, 0, 1], dtype=torch.long)
    else:
        xor_share = torch.tensor([0, 0, 1, 1, 0], dtype=torch.long)
    # reveal: [0^0, 1^0, 1^1, 0^1, 1^0] = [0, 1, 0, 1, 1]

    results['my_xor_share'] = xor_share.tolist()

    # create BinarySharedTensor
    binary_tensor = BinarySharedTensor.from_shares(xor_share, precision=0)

    # Reveal text
    revealed = binary_tensor.reveal().tolist()
    results['binary_revealed'] = revealed
    results['expected_revealed'] = [0, 1, 0, 1, 1]

    # text B2A text
    binary_bit = binary_tensor & 1
    results['binary_bit_share'] = binary_bit.share.tolist()

    # text B2A_single_bit text
    provider = crypten.mpc.get_default_provider()
    rA, rB = provider.B2A_rng(binary_bit.size(), device=binary_bit.device)

    results['rA_share'] = rA.share.tolist()
    results['rB_share'] = rB.share.tolist()

    # z = (xB ^ rB).reveal()
    xB_xor_rB = binary_bit ^ rB
    results['xB_xor_rB_share'] = xB_xor_rB.share.tolist()

    z = xB_xor_rB.reveal()
    results['z'] = z.tolist()

    # rA = rA * (1 - 2 * z) + z
    rA_result = rA.share * (1 - 2 * z) + z
    results['rA_result_share'] = rA_result.tolist()

    # text rA_result text
    all_rA_result = comm.get().all_gather(rA_result.clone())
    rA_revealed = (all_rA_result[0] + all_rA_result[1]).tolist()
    results['rA_revealed'] = rA_revealed

    # text B2A text
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    binary_fresh = BinarySharedTensor.from_shares(xor_share.clone(), precision=0)
    arith_tensor = convert(binary_fresh, Ptype.arithmetic, bits=1, precision=0)
    results['standard_b2a_revealed'] = arith_tensor.reveal().tolist()

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_b2a_detail'):
        os.remove('/tmp/debug_b2a_detail')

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
    print("B2A text")
    print("=" * 70)

    for r in sorted(results, key=lambda x: x['rank']):
        print(f"\nRank {r['rank']}:")
        print(f"  XOR share: {r['my_xor_share']}")
        print(f"  Binary revealed: {r['binary_revealed']}")
        print(f"  expected: {r['expected_revealed']}")
        correct = r['binary_revealed'] == r['expected_revealed']
        print(f"  Binary reveal correct: {'✓' if correct else '✗'}")
        print()
        print(f"  binary_bit share: {r['binary_bit_share']}")
        print(f"  rA share: {r['rA_share']}")
        print(f"  rB share: {r['rB_share']}")
        print(f"  xB^rB share: {r['xB_xor_rB_share']}")
        print(f"  z (xB^rB revealed): {r['z']}")
        print(f"  rA_result share: {r['rA_result_share']}")
        print(f"  rA revealed (sum): {r['rA_revealed']}")
        print()
        print(f"  text B2A revealed: {r['standard_b2a_revealed']}")
        print(f"  expected: {r['expected_revealed']}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
