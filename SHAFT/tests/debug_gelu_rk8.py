#!/usr/bin/env python3
"""text GELU RK8 text Millionaire comparisontext B2A text"""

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

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_gelu_rk8'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text Millionaire
    if not is_ot_registered():
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # testdata:includestext
    test_values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tau = 2.8  # GELU RK8 text

    # text
    x_enc = ct.cryptensor(test_values)
    scale = x_enc.encoder.scale

    # text
    tau_int = int(tau * scale)

    n = test_values.size(0)

    # textinputtextcomparison
    x_share = x_enc._tensor.share
    x_doubled_share = x_share.repeat(2)
    x_doubled = ArithmeticSharedTensor.from_shares(x_doubled_share, precision=0)
    x_doubled.encoder = x_enc._tensor.encoder

    tau_doubled = torch.empty(2 * n, dtype=torch.long, device=x_enc.device)
    tau_doubled[:n].fill_(tau_int)
    tau_doubled[n:].fill_(-tau_int)

    # Millionaire comparison
    cmp_xor = millionaire_gt_public(x_doubled, tau_doubled, bitwidth=64, radix_base=4, signed=True)

    # B2A text
    cmp_binary = BinarySharedTensor.from_shares(cmp_xor.share)
    cmp_arith = convert(cmp_binary, Ptype.arithmetic, bits=1, precision=0)

    # textresult
    results = {
        'rank': rank,
        'test_values': test_values.tolist(),
        'tau': tau,
        'scale': scale,
    }

    # B2A text share text
    results['cmp_arith_share'] = cmp_arith.share.tolist()
    results['cmp_arith_revealed'] = cmp_arith.reveal().tolist()

    # text
    cmp_scaled = cmp_arith.share * scale
    results['cmp_scaled'] = cmp_scaled.tolist()

    # text
    b1_scaled, b2_scaled = cmp_scaled[:n], cmp_scaled[n:]
    results['b1_scaled'] = b1_scaled.tolist()
    results['b2_scaled'] = b2_scaled.tolist()

    # text MPCTensor
    b1 = MPCTensor.from_shares(b1_scaled, precision=0)
    b2 = MPCTensor.from_shares(b2_scaled, precision=0)
    b1._tensor.encoder = x_enc._tensor.encoder
    b2._tensor.encoder = x_enc._tensor.encoder

    # text reveal text
    results['b1_revealed'] = b1.get_plain_text().tolist()
    results['b2_revealed'] = b2.get_plain_text().tolist()

    # expectedtext
    # b1 = x > tau   -> [-3>2.8, -1>2.8, 0>2.8, 1>2.8, 3>2.8] = [0, 0, 0, 0, 1]
    # b2 = x > -tau  -> [-3>-2.8, -1>-2.8, 0>-2.8, 1>-2.8, 3>-2.8] = [0, 1, 1, 1, 1]
    results['expected_b1'] = [0, 0, 0, 0, 1]
    results['expected_b2'] = [0, 1, 1, 1, 1]

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_gelu_rk8'):
        os.remove('/tmp/debug_gelu_rk8')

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
    print("GELU RK8 text")
    print("=" * 70)

    for r in results:
        print(f"\nRank {r['rank']}:")
        print(f"  testtext: {r['test_values']}")
        print(f"  tau = {r['tau']}, scale = {r['scale']}")
        print()
        print(f"  B2A text revealed: {r['cmp_arith_revealed']}")
        print(f"  expected [b1, b2]: {r['expected_b1'] + r['expected_b2']}")
        print()
        print(f"  b1 revealed: {r['b1_revealed']}")
        print(f"  expected b1: {r['expected_b1']}")
        b1_correct = all(abs(a - b) < 0.1 for a, b in zip(r['b1_revealed'], r['expected_b1']))
        print(f"  b1 correct: {'✓' if b1_correct else '✗'}")
        print()
        print(f"  b2 revealed: {r['b2_revealed']}")
        print(f"  expected b2: {r['expected_b2']}")
        b2_correct = all(abs(a - b) < 0.1 for a, b in zip(r['b2_revealed'], r['expected_b2']))
        print(f"  b2 correct: {'✓' if b2_correct else '✗'}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
