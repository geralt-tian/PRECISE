#!/usr/bin/env python3
"""text Millionaire comparison"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, result_queue):
    import torch
    import crypten as ct
    from crypten.mpc.primitives.millionaire import millionaire_gt_public, setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import is_ot_registered
    from crypten.mpc.primitives import ArithmeticSharedTensor

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_mill'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    if not is_ot_registered():
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # testdata
    test_values = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tau = 2.8

    # text
    x_enc = ct.cryptensor(test_values)
    scale = x_enc.encoder.scale
    tau_int = int(tau * scale)

    results = {'rank': rank, 'scale': scale}

    # test 1: text MPCTensor text gt text(text)
    gt_result_original = x_enc > tau
    results['original_gt'] = gt_result_original.get_plain_text().tolist()
    results['expected_gt'] = [0, 0, 0, 0, 1]  # 3 > 2.8

    # test 2: text Millionaire comparison
    arith_tensor = x_enc._tensor
    tau_tensor = torch.full((5,), tau_int, dtype=torch.long, device=x_enc.device)

    cmp_xor = millionaire_gt_public(arith_tensor, tau_tensor, bitwidth=64, radix_base=4, signed=True)

    # XOR shares text reveal
    results['millionaire_xor_share'] = cmp_xor.share.tolist()

    # text reveal XOR shares(text party text share XOR text)
    # text:text,text ArithmeticSharedTensor text reveal text
    # text Millionaire returntext XOR shares
    import crypten.communicator as comm

    # text all_gather text share
    my_share = cmp_xor.share.clone()
    all_shares = comm.get().all_gather(my_share)  # return list of tensors
    xor_revealed = (all_shares[0] ^ all_shares[1]).tolist()
    results['millionaire_xor_revealed'] = xor_revealed

    result_queue.put(results)
    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_mill'):
        os.remove('/tmp/debug_mill')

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
    print("Millionaire comparisontext")
    print("=" * 70)

    for r in results:
        print(f"\nRank {r['rank']}:")
        print(f"  scale = {r['scale']}")
        print()
        print(f"  text MPCTensor.gt result: {r['original_gt']}")
        print(f"  expected (x > 2.8): {r['expected_gt']}")
        original_correct = all(abs(a - b) < 0.1 for a, b in zip(r['original_gt'], r['expected_gt']))
        print(f"  textcorrect: {'✓' if original_correct else '✗'}")
        print()
        print(f"  Millionaire XOR revealed: {r['millionaire_xor_revealed']}")
        print(f"  expected: {r['expected_gt']}")
        mill_correct = all(a == b for a, b in zip(r['millionaire_xor_revealed'], r['expected_gt']))
        print(f"  Millionaire correct: {'✓' if mill_correct else '✗'}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
