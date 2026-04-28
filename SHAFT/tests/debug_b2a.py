#!/usr/bin/env python3
"""text B2A textoutputtext"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, result_queue):
    import torch
    import crypten as ct
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/debug_b2a'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # testtext:0 text 1
    test_values = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.long)

    # create BinarySharedTensor
    if rank == 0:
        binary_tensor = BinarySharedTensor(test_values, src=0)
    else:
        binary_tensor = BinarySharedTensor(size=test_values.size(), src=0)

    # testtext precision text B2A
    results = {}

    for precision in [None, 0, 16]:
        if precision is None:
            arith = convert(binary_tensor, Ptype.arithmetic, bits=1)
        else:
            arith = convert(binary_tensor, Ptype.arithmetic, bits=1, precision=precision)

        # text share text revealed text
        share = arith.share.clone()
        revealed = arith.reveal()

        results[f'precision_{precision}'] = {
            'share': share.tolist(),
            'revealed': revealed.tolist(),
            'encoder_scale': arith.encoder._scale
        }

    if rank == 0:
        result_queue.put(results)

    ct.uninit()

def main():
    if os.path.exists('/tmp/debug_b2a'):
        os.remove('/tmp/debug_b2a')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=30)

    if not result_queue.empty():
        results = result_queue.get()

        print("=" * 60)
        print("B2A text")
        print("=" * 60)
        print(f"text: [0, 1, 0, 1, 1, 0]")
        print()

        for key, data in results.items():
            print(f"\n{key}:")
            print(f"  encoder.scale = {data['encoder_scale']}")
            print(f"  share (rank 0) = {data['share']}")
            print(f"  revealed = {data['revealed']}")

            # text revealed textcorrect
            expected = [0, 1, 0, 1, 1, 0]
            correct = all(abs(r - e) < 0.01 for r, e in zip(data['revealed'], expected))
            print(f"  correcttext: {'✓' if correct else '✗'}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
