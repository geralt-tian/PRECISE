#!/usr/bin/env python3
"""text GELU RK8 text Millionaire comparison - comparisontext"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, result_queue):
    import torch
    import crypten as ct
    from crypten.config import cfg
    from crypten.mpc.primitives.millionaire import millionaire_gt_public, setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import is_ot_registered
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype
    from crypten.mpc import MPCTensor
    from crypten.mpc.primitives import ArithmeticSharedTensor
    import crypten.communicator as comm

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_gelu_rk8_v2'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text Millionaire
    if not is_ot_registered():
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # testdata
    test_values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tau = 2.8

    # text
    x_enc = ct.cryptensor(test_values)
    scale = x_enc.encoder.scale
    tau_int = int(tau * scale)
    n = test_values.size(0)

    results = {
        'rank': rank,
        'test_values': test_values.tolist(),
        'tau': tau,
        'scale': scale,
    }

    # =========== text1: text _tensor (text debug_millionaire.py text) ===========
    arith_tensor = x_enc._tensor
    tau_tensor = torch.full((n,), tau_int, dtype=torch.long, device=x_enc.device)

    cmp_xor_1 = millionaire_gt_public(arith_tensor, tau_tensor, bitwidth=64, radix_base=4, signed=True)

    # XOR reveal
    my_share_1 = cmp_xor_1.share.clone()
    all_shares_1 = comm.get().all_gather(my_share_1)
    xor_revealed_1 = (all_shares_1[0] ^ all_shares_1[1]).tolist()
    results['method1_xor_revealed'] = xor_revealed_1
    results['method1_expected'] = [0, 0, 0, 0, 1]

    # =========== text2: text repeat text (text GELU RK8 text) ===========
    x_share = x_enc._tensor.share
    x_doubled_share = x_share.repeat(2)
    x_doubled = ArithmeticSharedTensor.from_shares(x_doubled_share, precision=0)
    x_doubled.encoder = x_enc._tensor.encoder

    tau_doubled = torch.empty(2 * n, dtype=torch.long, device=x_enc.device)
    tau_doubled[:n].fill_(tau_int)
    tau_doubled[n:].fill_(-tau_int)

    # text tensor text
    results['x_doubled_share'] = x_doubled.share[:5].tolist()
    results['tau_doubled'] = tau_doubled.tolist()
    results['x_doubled_encoder_scale'] = x_doubled.encoder.scale

    cmp_xor_2 = millionaire_gt_public(x_doubled, tau_doubled, bitwidth=64, radix_base=4, signed=True)

    # XOR reveal
    my_share_2 = cmp_xor_2.share.clone()
    all_shares_2 = comm.get().all_gather(my_share_2)
    xor_revealed_2 = (all_shares_2[0] ^ all_shares_2[1]).tolist()
    results['method2_xor_revealed'] = xor_revealed_2
    results['method2_expected'] = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]

    # =========== B2A textcomparison ===========
    # text1
    cmp_binary_1 = BinarySharedTensor.from_shares(cmp_xor_1.share)
    cmp_arith_1 = convert(cmp_binary_1, Ptype.arithmetic, bits=1, precision=0)
    results['method1_b2a_revealed'] = cmp_arith_1.reveal().tolist()

    # text2
    cmp_binary_2 = BinarySharedTensor.from_shares(cmp_xor_2.share)
    cmp_arith_2 = convert(cmp_binary_2, Ptype.arithmetic, bits=1, precision=0)
    results['method2_b2a_revealed'] = cmp_arith_2.reveal().tolist()

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_gelu_rk8_v2'):
        os.remove('/tmp/debug_gelu_rk8_v2')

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
    print("GELU RK8 text - comparisontext")
    print("=" * 70)

    for r in results:
        print(f"\nRank {r['rank']}:")
        print(f"  testtext: {r['test_values']}")
        print(f"  tau = {r['tau']}, scale = {r['scale']}")
        print()
        print("  text1 (text _tensor):")
        print(f"    XOR revealed: {r['method1_xor_revealed']}")
        print(f"    expected: {r['method1_expected']}")
        m1_correct = r['method1_xor_revealed'] == r['method1_expected']
        print(f"    correct: {'✓' if m1_correct else '✗'}")
        print(f"    B2A revealed: {r['method1_b2a_revealed']}")
        print()
        print("  text2 (repeat text, text GELU RK8 text):")
        print(f"    x_doubled_share[:5]: {r['x_doubled_share']}")
        print(f"    tau_doubled: {r['tau_doubled']}")
        print(f"    encoder scale: {r['x_doubled_encoder_scale']}")
        print(f"    XOR revealed: {r['method2_xor_revealed']}")
        print(f"    expected: {r['method2_expected']}")
        m2_correct = r['method2_xor_revealed'] == r['method2_expected']
        print(f"    correct: {'✓' if m2_correct else '✗'}")
        print(f"    B2A revealed: {r['method2_b2a_revealed']}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
