#!/usr/bin/env python3
"""text GELU RK8 texttest"""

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
    from crypten.mpc.primitives import ArithmeticSharedTensor
    import crypten.communicator as comm

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_gelu_exact'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    if not is_ot_registered():
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # GELU RK8 texttestdata
    test_values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tau = 2.8

    x_enc = ct.cryptensor(test_values)
    scale = x_enc.encoder.scale
    tau_int = int(tau * scale)
    n = test_values.size(0)

    results = {
        'rank': rank,
        'test_values': test_values.tolist(),
        'tau': tau,
        'tau_int': tau_int,
        'scale': scale,
    }

    # ========== test1: text x > tau texttest ==========
    arith_tensor = x_enc._tensor
    tau_tensor = torch.full((n,), tau_int, dtype=torch.long, device=x_enc.device)

    cmp1 = millionaire_gt_public(arith_tensor, tau_tensor, bitwidth=64, radix_base=4, signed=True)
    results['test1_share'] = cmp1.share.tolist()
    results['test1_unique'] = torch.unique(cmp1.share).tolist()

    # XOR reveal
    all_shares_1 = comm.get().all_gather(cmp1.share.clone())
    results['test1_xor'] = (all_shares_1[0] ^ all_shares_1[1]).tolist()
    results['test1_expected'] = [0, 0, 0, 0, 1]

    # B2A
    binary1 = BinarySharedTensor.from_shares(cmp1.share, precision=0)
    results['test1_binary_reveal'] = binary1.reveal().tolist()
    arith1 = convert(binary1, Ptype.arithmetic, bits=1, precision=0)
    results['test1_b2a'] = arith1.reveal().tolist()

    # ========== test2: text x > -tau texttest ==========
    tau_neg_tensor = torch.full((n,), -tau_int, dtype=torch.long, device=x_enc.device)

    cmp2 = millionaire_gt_public(arith_tensor, tau_neg_tensor, bitwidth=64, radix_base=4, signed=True)
    results['test2_share'] = cmp2.share.tolist()
    results['test2_unique'] = torch.unique(cmp2.share).tolist()

    # XOR reveal
    all_shares_2 = comm.get().all_gather(cmp2.share.clone())
    results['test2_xor'] = (all_shares_2[0] ^ all_shares_2[1]).tolist()
    results['test2_expected'] = [0, 1, 1, 1, 1]

    # B2A
    binary2 = BinarySharedTensor.from_shares(cmp2.share, precision=0)
    results['test2_binary_reveal'] = binary2.reveal().tolist()
    arith2 = convert(binary2, Ptype.arithmetic, bits=1, precision=0)
    results['test2_b2a'] = arith2.reveal().tolist()

    # ========== test3: text GELU RK8 text repeat texttest ==========
    x_share = x_enc._tensor.share
    x_doubled_share = x_share.repeat(2)
    x_doubled = ArithmeticSharedTensor.from_shares(x_doubled_share, precision=0)
    x_doubled.encoder = x_enc._tensor.encoder

    tau_doubled = torch.empty(2 * n, dtype=torch.long, device=x_enc.device)
    tau_doubled[:n].fill_(tau_int)
    tau_doubled[n:].fill_(-tau_int)

    cmp3 = millionaire_gt_public(x_doubled, tau_doubled, bitwidth=64, radix_base=4, signed=True)
    results['test3_share'] = cmp3.share.tolist()
    results['test3_unique'] = torch.unique(cmp3.share).tolist()

    # XOR reveal
    all_shares_3 = comm.get().all_gather(cmp3.share.clone())
    results['test3_xor'] = (all_shares_3[0] ^ all_shares_3[1]).tolist()
    results['test3_expected'] = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]

    # B2A
    binary3 = BinarySharedTensor.from_shares(cmp3.share, precision=0)
    results['test3_binary_reveal'] = binary3.reveal().tolist()
    arith3 = convert(binary3, Ptype.arithmetic, bits=1, precision=0)
    results['test3_b2a'] = arith3.reveal().tolist()

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_gelu_exact'):
        os.remove('/tmp/debug_gelu_exact')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=120)

    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    print("=" * 70)
    print("GELU texttest")
    print("=" * 70)

    for r in sorted(results, key=lambda x: x['rank']):
        print(f"\nRank {r['rank']}:")
        print(f"  testtext: {r['test_values']}")
        print(f"  tau = {r['tau']}, tau_int = {r['tau_int']}, scale = {r['scale']}")

        for i in range(1, 4):
            prefix = f'test{i}'
            print(f"\n  === Test {i} ===")
            print(f"    Share unique: {r[f'{prefix}_unique']}")
            print(f"    XOR revealed: {r[f'{prefix}_xor']}")
            print(f"    expected: {r[f'{prefix}_expected']}")
            xor_ok = r[f'{prefix}_xor'] == r[f'{prefix}_expected']
            print(f"    XOR correct: {'✓' if xor_ok else '✗'}")
            print(f"    Binary reveal: {r[f'{prefix}_binary_reveal']}")
            print(f"    B2A revealed: {r[f'{prefix}_b2a']}")
            b2a_ok = r[f'{prefix}_b2a'] == r[f'{prefix}_expected']
            print(f"    B2A correct: {'✓' if b2a_ok else '✗'}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
