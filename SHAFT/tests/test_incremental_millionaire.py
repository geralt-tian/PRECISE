#!/usr/bin/env python3
"""
texttest Millionaire protocol
configuration1: mill relu + bolt gelu + fourier softmax (baseline comparison)
configuration2: mill relu + rk8 gelu + fourier softmax
configuration3: mill relu + bolt gelu + rk2 softmax
configuration4: mill relu + rk8 gelu + rk2 softmax (full millionaire)
"""

import os
import sys
import multiprocessing as mp

sys.path.insert(0, './SHAFT')

def worker(rank, world_size, config, result_queue):
    import torch
    import crypten as ct
    from crypten.config import cfg

    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RENDEZVOUS'] = f'file:///tmp/test_incr_{config["name"]}'
    os.environ['DISTRIBUTED_BACKEND'] = 'gloo'

    ct.init()

    # text Millionaire text,text OT protocol
    if config['relu'] == 'millionaire' or config['gelu'] == 'rk8' or config['softmax'] == 'rk2':
        from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic
        from crypten.mpc.primitives.millionaire.ot_interface import is_ot_registered
        if not is_ot_registered():
            setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

    # text
    cfg.functions.relu_method = config['relu']
    cfg.functions.gelu_method = config['gelu']
    cfg.functions.softmax_method = config['softmax']

    # Softmax parameters
    cfg.functions.softmax_ode_clip = True
    cfg.functions.softmax_ode_ub = 12
    cfg.functions.softmax_ode_lb = -4

    torch.manual_seed(42)

    results = {
        'rank': rank,
        'config': config['name'],
    }

    # test ReLU
    x_relu = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    x_relu_enc = ct.cryptensor(x_relu)
    y_relu_enc = x_relu_enc.relu()
    y_relu = y_relu_enc.get_plain_text()
    y_relu_true = torch.relu(x_relu)
    results['relu_result'] = y_relu.tolist()
    results['relu_expected'] = y_relu_true.tolist()
    results['relu_error'] = (y_relu - y_relu_true).abs().max().item()

    # test GELU
    x_gelu = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    x_gelu_enc = ct.cryptensor(x_gelu)
    y_gelu_enc = x_gelu_enc.gelu()
    y_gelu = y_gelu_enc.get_plain_text()
    y_gelu_true = torch.nn.functional.gelu(x_gelu)
    results['gelu_result'] = y_gelu.tolist()
    results['gelu_expected'] = y_gelu_true.tolist()
    results['gelu_error'] = (y_gelu - y_gelu_true).abs().max().item()

    # test Softmax
    x_softmax = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    x_softmax_enc = ct.cryptensor(x_softmax)
    y_softmax_enc = x_softmax_enc.softmax(dim=-1)
    y_softmax = y_softmax_enc.get_plain_text()
    y_softmax_true = torch.softmax(x_softmax, dim=-1)
    results['softmax_result'] = y_softmax.tolist()
    results['softmax_expected'] = y_softmax_true.tolist()
    results['softmax_error'] = (y_softmax - y_softmax_true).abs().max().item()
    results['softmax_sum'] = y_softmax.sum().item()

    if rank == 0:
        result_queue.put(results)

    ct.uninit()

def run_config(config):
    rendezvous = f'/tmp/test_incr_{config["name"]}'
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = mp.Process(target=worker, args=(rank, 2, config, result_queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=120)

    if not result_queue.empty():
        return result_queue.get()
    return None

def main():
    configs = [
        {'name': 'config1_baseline', 'relu': 'millionaire', 'gelu': 'bolt', 'softmax': 'fourier'},
        {'name': 'config2_rk8gelu', 'relu': 'millionaire', 'gelu': 'rk8', 'softmax': 'fourier'},
        {'name': 'config3_rk2soft', 'relu': 'millionaire', 'gelu': 'bolt', 'softmax': 'rk2'},
        {'name': 'config4_full', 'relu': 'millionaire', 'gelu': 'rk8', 'softmax': 'rk2'},
    ]

    print("=" * 80)
    print("Millionaire protocoltexttest")
    print("=" * 80)

    all_results = []

    for config in configs:
        print(f"\ntestconfiguration: {config['name']}")
        print(f"  ReLU: {config['relu']}, GELU: {config['gelu']}, Softmax: {config['softmax']}")
        print("  runtext...", end=" ", flush=True)

        result = run_config(config)
        if result:
            all_results.append(result)
            print("complete")
        else:
            print("failed")

    # textresult
    print("\n" + "=" * 80)
    print("resulttext")
    print("=" * 80)

    print(f"\n{'configuration':<20} | {'ReLU Err':>10} | {'GELU Err':>10} | {'Softmax Err':>12} | {'Softmax Sum':>12}")
    print("-" * 80)

    for r in all_results:
        relu_ok = "✓" if r['relu_error'] < 0.01 else "✗"
        gelu_ok = "✓" if r['gelu_error'] < 0.02 else "✗"
        softmax_ok = "✓" if r['softmax_error'] < 0.1 and abs(r['softmax_sum'] - 1.0) < 0.1 else "✗"

        print(f"{r['config']:<20} | {r['relu_error']:>9.6f}{relu_ok} | {r['gelu_error']:>9.6f}{gelu_ok} | {r['softmax_error']:>11.6f}{softmax_ok} | {r['softmax_sum']:>12.6f}")

    # textresult
    print("\n" + "=" * 80)
    print("textresult")
    print("=" * 80)

    for r in all_results:
        print(f"\n{r['config']}:")
        print(f"  ReLU:")
        print(f"    result: {r['relu_result']}")
        print(f"    expected: {r['relu_expected']}")
        print(f"  GELU:")
        print(f"    result: {r['gelu_result']}")
        print(f"    expected: {r['gelu_expected']}")
        print(f"  Softmax:")
        print(f"    result: {r['softmax_result']}")
        print(f"    expected: {r['softmax_expected']}")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
