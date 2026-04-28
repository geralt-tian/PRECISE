#!/usr/bin/env python3
"""testRK2textprecisioncomparison"""

import torch
import numpy as np

def softmax_true(x):
    """textsoftmax"""
    x_shifted = x - x.max(dim=-1, keepdim=True)[0]
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)

def softmax_ode(x_input, iter_num=16):
    """ODEtext (RK1/Euler) - textSHAFTtext"""
    x_clipped = torch.clamp(x_input, min=-4, max=12)
    dim = -1

    # text:xtextiter_num,text
    x = x_clipped / iter_num
    g = torch.ones_like(x) / x.shape[dim]

    for _ in range(iter_num):
        inner_prod = (g * x).sum(dim=dim, keepdim=True)
        g = g + (x - inner_prod) * g

    return g

def softmax_rk2(x_input, iter_num=8):
    """RK2text (Heun) - textSHAFTtext"""
    x_clipped = torch.clamp(x_input, min=-4, max=12)
    dim = -1

    # text:xtextiter_num,text
    x = x_clipped / iter_num
    g = torch.ones_like(x) / x.shape[dim]

    for _ in range(iter_num):
        # k1
        inner_prod1 = (g * x).sum(dim=dim, keepdim=True)
        k1 = (x - inner_prod1) * g

        # k2
        g_temp = g + k1
        inner_prod2 = (g_temp * x).sum(dim=dim, keepdim=True)
        k2 = (x - inner_prod2) * g_temp

        # text
        g = g + (k1 + k2) * 0.5

    return g

def test_comparison():
    """comparisontest"""
    torch.manual_seed(42)
    np.random.seed(42)

    # generatetextdistributiontestdata
    num_samples = 1000
    seq_len = 128

    # textdistribution [-4, 12]
    x = torch.rand(num_samples, seq_len) * 16 - 4

    # computetextsoftmax
    y_true = softmax_true(x)

    # testtext
    methods = {
        'ODE(N=16)': lambda x: softmax_ode(x, iter_num=16),
        'RK2(N=6)': lambda x: softmax_rk2(x, iter_num=6),
        'RK2(N=7)': lambda x: softmax_rk2(x, iter_num=7),
        'RK2(N=8)': lambda x: softmax_rk2(x, iter_num=8),
    }

    print("=" * 70)
    print("RK2textcomparisontest (textdistribution [-4, 12])")
    print("=" * 70)
    print(f"text: {num_samples}, text: {seq_len}")
    print("=" * 70)
    print(f"{'text':<12} | {'communicationtext':<8} | {'text':<14} | {'text':<14}")
    print("-" * 70)

    results = {}
    for name, method in methods.items():
        y_approx = method(x)
        errors = torch.abs(y_approx - y_true)
        mean_err = errors.mean().item()
        max_err = errors.max().item()

        # computecommunicationtext
        if 'ODE' in name:
            rounds = 16
        else:
            n = int(name.split('=')[1].rstrip(')'))
            rounds = n * 2  # RK2text2textcommunication

        results[name] = {'mean': mean_err, 'max': max_err, 'rounds': rounds}

        print(f"{name:<12} | {rounds:<8} | {mean_err:<14.8f} | {max_err:<14.6f}")

    print("-" * 70)

    # computetextODEtext
    ode_mean = results['ODE(N=16)']['mean']
    ode_max = results['ODE(N=16)']['max']

    print("\ntextODE(N=16)text:")
    print("-" * 50)
    for name in ['RK2(N=6)', 'RK2(N=7)', 'RK2(N=8)']:
        mean_ratio = results[name]['mean'] / ode_mean
        max_ratio = results[name]['max'] / ode_max
        rounds = results[name]['rounds']
        print(f"{name}: text={mean_ratio:.4f}x, text={max_ratio:.4f}x, communication={rounds}text")

    print("\n" + "=" * 70)
    print("analysistext:")
    print("=" * 70)

    # analysistextconfiguration
    for name in ['RK2(N=6)', 'RK2(N=7)', 'RK2(N=8)']:
        rounds = results[name]['rounds']
        mean_ratio = results[name]['mean'] / ode_mean
        max_ratio = results[name]['max'] / ode_max

        saved_rounds = 16 - rounds
        mean_improve = (1 - mean_ratio) * 100
        max_improve = (1 - max_ratio) * 100

        if mean_ratio < 1:
            print(f"✓ {name} ({rounds}text): communicationtext{saved_rounds}text, "
                  f"text↓{mean_improve:.1f}%, text↓{max_improve:.1f}%")
        else:
            print(f"✗ {name} ({rounds}text): communicationtext{saved_rounds}text, "
                  f"text↑{-mean_improve:.1f}%, text↑{-max_improve:.1f}%")

if __name__ == "__main__":
    test_comparison()
