#!/usr/bin/env python3
"""verify Softmax RK2 (Millionaire) textcorrecttext"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker_process(rank, world_size, result_queue):
    """Worker process for 2PC"""
    import torch
    import crypten as ct
    from crypten.config import cfg

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = 'file:///tmp/crypten_softmax_verify'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text softmax text rk2
    cfg.functions.softmax_method = "rk2"
    cfg.functions.softmax_ode_clip = True
    cfg.functions.softmax_ode_ub = 12
    cfg.functions.softmax_ode_lb = -4

    # testtext
    torch.manual_seed(42)

    test_cases = [
        ("text", torch.tensor([[1.0, 2.0, 3.0]])),
        ("text", torch.tensor([[-1.0, -2.0, -3.0]])),
        ("text", torch.tensor([[1.0, -1.0, 0.0, 2.0, -2.0]])),
        ("text", torch.tensor([[5.0, 10.0, 3.0, 8.0]])),
        ("text 3x4", torch.randn(3, 4) * 3),
        ("text 10x5", torch.randn(10, 5) * 5),
    ]

    results = []

    for name, x in test_cases:
        # text
        y_true = torch.softmax(x, dim=-1)

        # textcompute
        x_enc = ct.cryptensor(x)
        y_enc = x_enc.softmax(dim=-1)
        y_result = y_enc.get_plain_text()

        # text
        abs_err = (y_result - y_true).abs()
        max_err = abs_err.max().item()
        mean_err = abs_err.mean().item()

        # softmax outputtext1
        sum_check = y_result.sum(dim=-1)
        sum_err = (sum_check - 1.0).abs().max().item()

        # text
        min_val = y_result.min().item()

        results.append({
            'name': name,
            'shape': list(x.shape),
            'max_err': max_err,
            'mean_err': mean_err,
            'sum_err': sum_err,
            'min_val': min_val,
            'y_true': y_true.tolist() if x.numel() <= 10 else None,
            'y_result': y_result.tolist() if x.numel() <= 10 else None,
        })

    if rank == 0:
        result_queue.put(results)

    ct.uninit()

def main():
    print("=" * 70)
    print("Softmax RK2 (Millionaire) correcttextverify")
    print("=" * 70)

    # cleanup
    if os.path.exists('/tmp/crypten_softmax_verify'):
        os.remove('/tmp/crypten_softmax_verify')

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker_process, args=(rank, 2, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=120)

    if not result_queue.empty():
        results = result_queue.get()

        print(f"\n{'testtext':<15} | {'Shape':<12} | {'Max Err':>10} | {'Mean Err':>10} | {'Sum Err':>10} | {'Min Val':>10} | {'Pass':>6}")
        print("-" * 90)

        all_passed = True
        for r in results:
            # text
            pass_err = r['max_err'] < 0.5  # textless-than 0.5
            pass_sum = r['sum_err'] < 0.1   # text 1
            pass_min = r['min_val'] > -0.1  # text(text)
            passed = pass_err and pass_sum and pass_min

            status = "✓" if passed else "✗"
            if not passed:
                all_passed = False

            print(f"{r['name']:<15} | {str(r['shape']):<12} | {r['max_err']:>10.6f} | {r['mean_err']:>10.6f} | {r['sum_err']:>10.6f} | {r['min_val']:>10.6f} | {status:>6}")

        # textresult(text)
        print("\n" + "=" * 70)
        print("textcomparison(text)")
        print("=" * 70)

        for r in results:
            if r['y_true'] is not None:
                print(f"\n{r['name']}:")
                print(f"  text:   {r['y_true']}")
                print(f"  computetext:   {r['y_result']}")

        print("\n" + "=" * 70)
        if all_passed:
            print("✓ texttestpassed")
        else:
            print("✗ texttestfailed")
        print("=" * 70)
    else:
        print("textresult")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
